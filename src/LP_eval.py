"""Linear-probe and k-NN evaluation of a pretrained encoder.

Extracts frozen features for the train / val / test splits and standardizes them
with train statistics. Classification: a k-NN classifier (k in {1, 3, 5, 10, 20},
Euclidean on the raw or the L2-normalised features) and linear probes on the
pooled patch tokens; segmentation: a linear probe on every patch token, which
predicts the classes of its pixel block. One linear head per (lr, weight_decay)
pair of the grid is trained, all in parallel, with AdamW and a cosine schedule;
each head keeps its best epoch on val, and the reported configuration is the head
that is best on val.

    python src/LP_eval.py ckpt_path=<run>/checkpoints/last.ckpt dataset/geobench_dataset=m-eurosat
    torchrun --standalone --nproc_per_node=4 src/LP_eval.py ckpt_path=... dataset=Sen1floods11

Results go to <results_dir>/<run name>/<output_dir>/<dataset>_<run name>[_e<epoch>].json:
``best_LP[metric]`` is the linear probe chosen on val by that metric (the paper reports
``accuracy``, ``f1_micro`` for multi-label sets, and ``miou``), ``best_knn`` the k-NN
configuration chosen on val (accuracy, or f1_micro for multi-label sets).
"""

import gc
import itertools
import json
import math
import os
import random
import re
import warnings
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Optional

import hydra
import numpy as np
import pyrootutils
import torch
import torch.distributed as dist
import torch.nn.functional as F
from einops import rearrange
from omegaconf import DictConfig, OmegaConf, open_dict
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler

OmegaConf.register_new_resolver("eval", eval)
pyrootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from tqdm.auto import tqdm  # noqa: E402

from models.metrics.multilabel import multilabel_average_precision  # noqa: E402
from models.networks.encoder.ViT import pool_tokens  # noqa: E402

torch.set_float32_matmul_precision("high")
warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)

IGNORE_INDEX = -1
MAX_PROBE_BATCH = 50_000
GPU_MEMORY_FRACTION = 0.8           # share of free VRAM the features may occupy
SHM_RISKY_ROWS = 20_000_000         # above this, CPU-resident features skip dataloader workers


def safe_print(*args, **kwargs):
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(*args, flush=True, **kwargs)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- #
# Encoder loading and feature extraction
# --------------------------------------------------------------------------- #
class EncoderAdapter(nn.Module):
    """Feeds a batch dict to the ViT encoder.

    The image is the batch tensor whose channel count matches the encoder, so an
    S1 encoder picks ``s1`` from Sen1Floods11 batches that also carry ``s2``.
    A singleton time axis (B, 1, C, H, W) is squeezed.
    """

    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.n_registers = int(getattr(encoder, "n_registers", 0))
        self.in_channels = encoder.patch_embed.in_channels

    def _select_image(self, x):
        images = {}
        for k, v in x.items():
            if isinstance(v, torch.Tensor) and v.ndim == 5 and v.shape[1] == 1:
                v = v[:, 0]
            if isinstance(v, torch.Tensor) and v.ndim == 4:
                images[k] = v
        matching = [k for k, v in images.items() if v.shape[1] == self.in_channels]
        if not matching:
            raise ValueError(f"The encoder takes {self.in_channels} channels but the batch images are "
                             f"{ {k: tuple(v.shape) for k, v in images.items()} }.")
        for k in ("s2", "s1"):
            if k in matching:
                return images[k]
        return images[matching[0]]

    def forward(self, x):
        """Tokens (B, n_registers + N, D)."""
        return self.encoder(self._select_image(x))


def resolve_run_dir(ckpt_path: str) -> str:
    """The Hydra run directory of a checkpoint: the first parent holding .hydra/config.yaml."""
    path = Path(os.path.abspath(os.path.expanduser(str(ckpt_path))))
    for parent in path.parents:
        if (parent / ".hydra" / "config.yaml").is_file():
            return str(parent)
    return str(path.parent.parent)


def ckpt_epoch_tag(ckpt_path: str) -> str:
    """``e179`` for ``epoch_179.ckpt``; empty for ``last.ckpt``."""
    stem = Path(str(ckpt_path)).stem
    match = re.search(r"epoch[=_-]?(\d+)", stem)
    if match:
        return f"e{int(match.group(1))}"
    if stem and stem != "last":
        return re.sub(r"[^A-Za-z0-9]+", "-", stem).strip("-")
    return ""


def load_run_config(ckpt_path: str) -> DictConfig:
    """The Hydra config of the run that wrote a checkpoint."""
    return OmegaConf.load(os.path.join(resolve_run_dir(ckpt_path), ".hydra", "config.yaml"))


def default_pooling(run_cfg: DictConfig) -> list:
    """Classification features probed for a run: register 0 (the CLS token), the patch mean and
    both for DINOv2 / LeJEPA, which train an image descriptor; mean and max patch pooling otherwise."""
    target = str(OmegaConf.select(run_cfg, "model.network.instance._target_", default=""))
    if target.endswith(("DINOv2Network", "LeJEPANetwork")):
        return ["mean", "registers", "concat"]
    return ["mean", "max"]


def load_encoder(ckpt_path: str) -> EncoderAdapter:
    """The encoder of a train.py checkpoint (the EMA teacher for DINOv2)."""
    cfg = load_run_config(ckpt_path)
    encoder = hydra.utils.instantiate(cfg.model.network.encoder)
    state_dict = torch.load(ckpt_path, weights_only=False, map_location="cpu")["state_dict"]
    prefix = ("model.teacher_encoder." if any(k.startswith("model.teacher_encoder.") for k in state_dict)
              else "model.encoder.")
    weights = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}
    missing, unexpected = encoder.load_state_dict(weights, strict=False)
    if missing or unexpected:
        safe_print(f"load_state_dict: {len(missing)} missing, {len(unexpected)} unexpected keys "
                   f"(missing[:3]={list(missing)[:3]}, unexpected[:3]={list(unexpected)[:3]})")
    return EncoderAdapter(encoder)


class FeatureDataset(Dataset):
    """Extracted features and their labels."""

    def __init__(self, logits: torch.Tensor, labels: torch.Tensor):
        self.logits = logits
        self.labels = labels

    def to(self, device):
        self.logits = self.logits.to(device, non_blocking=True)
        self.labels = self.labels.to(device, non_blocking=True)
        return self

    def __len__(self):
        return int(self.logits.shape[0])

    def __getitem__(self, idx):
        return self.logits[idx], self.labels[idx]


def get_features(model, dataloader, *, task: str, device: str, patch_size: Optional[int] = None,
                 pooling: str = "mean") -> FeatureDataset:
    """Frozen features: one pooled vector per image (classification) or one row per
    patch token with its ``patch_size``² label pixels (segmentation).

    ``pooling``: "mean" / "max" over the patch tokens, "registers" (register 0) or
    "concat" (register 0 + patch mean)."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    device_type = "cuda" if "cuda" in device else "cpu"
    logits_store = labels_store = None
    write_idx = 0
    with torch.inference_mode():
        for batch in tqdm(dataloader, desc=f"Extracting features (rank {rank})", mininterval=10, disable=rank != 0):
            x = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
            with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
                tokens = model(x)
            patches = tokens[:, model.n_registers:, :]
            if task == "segmentation":
                labels = batch["label"]
                if labels.ndim == 4 and labels.shape[1] == 1:
                    labels = labels[:, 0]
                if labels.ndim == 3:
                    n_blocks = (labels.shape[-2] // patch_size) * (labels.shape[-1] // patch_size)
                    if patches.shape[1] != n_blocks:
                        raise ValueError(f"{patches.shape[1]} patch tokens per image but {n_blocks} label blocks of "
                                         f"{patch_size}px; out_patch_size must equal the encoder patch size")
                    labels = rearrange(labels, "b (hp p1) (wp p2) -> b (hp wp) (p1 p2)", p1=patch_size, p2=patch_size)
                logits = patches.reshape(-1, patches.shape[-1])
                labels = labels.reshape(-1, patch_size * patch_size)
            else:
                if pooling == "max":
                    logits = patches.max(dim=1).values
                else:
                    logits = pool_tokens(tokens, model.n_registers, "patch_mean" if pooling == "mean" else pooling)
                labels = batch["label"]
            logits = logits.float().cpu()
            labels = labels.to(torch.int8).cpu()

            if logits_store is None:
                rows = len(dataloader.dataset) * (logits.shape[0] // batch["label"].shape[0])
                logits_store = torch.empty((rows, logits.shape[-1]), dtype=torch.float32)
                labels_store = torch.empty((rows, *labels.shape[1:]), dtype=torch.int8)
            end = write_idx + logits.shape[0]
            logits_store[write_idx:end].copy_(logits)
            labels_store[write_idx:end].copy_(labels)
            write_idx = end
    if write_idx == 0:
        raise RuntimeError("No batch was processed.")
    return FeatureDataset(logits_store[:write_idx], labels_store[:write_idx])


def standardize(train_ds, val_ds, test_ds, *, mode: str, device, chunk: int = 1_000_000, eps: float = 1e-6) -> None:
    """Per-channel centring ("center") or z-scoring ("standard") fit on train, applied in place."""
    if mode not in ("center", "standard"):
        raise ValueError(f"standardization must be null, 'center' or 'standard', got {mode!r}")
    logits = train_ds.logits
    s1 = torch.zeros(logits.shape[1], dtype=torch.float64)
    s2 = torch.zeros_like(s1)
    for st in range(0, len(train_ds), chunk):
        x = logits[st:st + chunk].to(torch.float64)
        s1 += x.sum(0)
        s2 += (x * x).sum(0)
    stats = torch.cat([s1, s2, torch.tensor([float(len(train_ds))], dtype=torch.float64)])
    if dist.is_initialized():
        stats = stats.to(device)
        dist.all_reduce(stats)
        stats = stats.cpu()
    D = s1.numel()
    n = max(float(stats[-1]), 1.0)
    mu = stats[:D] / n
    sigma = torch.sqrt((stats[D:2 * D] / n - mu * mu).clamp(min=0.0) + eps)
    mu, inv = mu.float(), (1.0 / sigma.float()) if mode == "standard" else torch.ones(D)
    safe_print(f"Standardization ({mode}) fit on train: mean(mu)={mu.mean():.4g}, mean(sigma)={sigma.mean():.4g}")
    for ds in (train_ds, val_ds, test_ds):
        x = ds.logits
        # features come out of inference_mode and can only be modified inside it
        with torch.inference_mode() if x.is_inference() else nullcontext():
            for st in range(0, len(ds), chunk):
                x[st:st + chunk] = (x[st:st + chunk].float() - mu) * inv


# --------------------------------------------------------------------------- #
# k-NN
# --------------------------------------------------------------------------- #
def _knn_split_metrics(knn, X, y) -> dict:
    """Accuracy / F1, and for multi-label targets mAP from the per-class neighbour vote fraction."""
    preds = knn.predict(X)
    out = {"accuracy": float(accuracy_score(y, preds)),
           "f1_macro": float(f1_score(y, preds, average="macro")),
           "f1_micro": float(f1_score(y, preds, average="micro"))}
    if y.ndim == 2 and y.shape[1] > 1:
        try:
            proba = knn.predict_proba(X)
            proba = proba if isinstance(proba, list) else [proba]
            cols = []
            for k, pr in enumerate(proba):
                pr = np.asarray(pr)
                if pr.ndim == 2 and pr.shape[1] > 1:
                    cols.append(pr[:, 1])
                else:       # a class with a single value in train
                    seen = knn.classes_[k] if isinstance(knn.classes_, list) else knn.classes_
                    cols.append(np.full(pr.shape[0], float(np.ravel(seen)[0])))
            ap = multilabel_average_precision(y, np.column_stack(cols))
            if ap is not None:
                out["mAP"] = float(ap)
        except Exception as e:
            safe_print(f"  mAP skipped: {e}")
    return out


def evaluate_knn(train_ds, val_ds, test_ds, k_list) -> Optional[list]:
    """k-NN on the (standardized) features: for each k, Euclidean on the raw then on the
    L2-normalised features (cosine). Every configuration with its val and test metrics; None
    off rank 0."""
    data = []
    for ds in (train_ds, val_ds, test_ds):
        X, y = _gather_to_rank0(ds.logits), _gather_to_rank0(ds.labels)
        if X is None:
            return None
        X = X.float()
        ok = torch.isfinite(X).all(dim=1)
        if not bool(ok.all()):
            safe_print(f"k-NN: dropping {int((~ok).sum())} rows with non-finite features")
            X, y = X[ok], y[ok]
        data.append((X.cpu().numpy(), y.cpu().numpy().astype(int)))
    (Xtr, ytr), (Xva, yva), (Xte, yte) = data
    results = []
    for cosine in (False, True):
        if cosine:
            Xtr, Xva, Xte = (normalize(x, axis=1, norm="l2") for x in (Xtr, Xva, Xte))
        for k in k_list:
            knn = KNeighborsClassifier(n_neighbors=min(int(k), len(Xtr)), n_jobs=-1).fit(Xtr, ytr)
            r = {"k": int(k), "cosine": cosine, "val": _knn_split_metrics(knn, Xva, yva),
                 "test": _knn_split_metrics(knn, Xte, yte)}
            safe_print(f"  k-NN k={k}{' cosine' if cosine else ''}: val acc {r['val']['accuracy']:.4f}, "
                       f"test acc {r['test']['accuracy']:.4f}")
            results.append(r)
    return results


# --------------------------------------------------------------------------- #
# Parallel probe heads
# --------------------------------------------------------------------------- #
class ProbeHead(nn.Module):
    """LayerNorm (optional) + Linear."""

    def __init__(self, in_features: int, out_features: int, use_ln: bool = True):
        super().__init__()
        self.use_ln = use_ln
        self.ln = nn.LayerNorm(in_features) if use_ln else nn.Identity()
        self.linear = nn.Linear(in_features, out_features)
        nn.init.trunc_normal_(self.linear.weight, std=0.02)
        nn.init.zeros_(self.linear.bias)


class ProbeHeads(nn.Module):
    """H heads evaluated at once: (B, D) -> (H, B, C)."""

    def __init__(self, heads: list):
        super().__init__()
        self.heads = nn.ModuleList(heads)
        self.use_ln = heads[0].use_ln
        self.ln_eps = heads[0].ln.eps if self.use_ln else 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        W = torch.stack([h.linear.weight for h in self.heads])      # (H, C, D)
        b = torch.stack([h.linear.bias for h in self.heads])        # (H, C)
        if not self.use_ln:
            return torch.einsum("bd,hcd->hbc", x, W) + b[:, None, :]
        x_hat = (x - x.mean(-1, keepdim=True)) / torch.sqrt(x.var(-1, unbiased=False, keepdim=True) + self.ln_eps)
        gamma = torch.stack([h.ln.weight for h in self.heads])
        beta = torch.stack([h.ln.bias for h in self.heads])
        x_affine = x_hat.unsqueeze(0) * gamma[:, None, :] + beta[:, None, :]    # (H, B, D)
        return torch.bmm(x_affine, W.transpose(1, 2)) + b[:, None, :]


def _gather_to_rank0(tensor: torch.Tensor) -> Optional[torch.Tensor]:
    """Concatenate a variable-length tensor from every rank on rank 0 (None elsewhere)."""
    if not dist.is_initialized():
        return tensor
    device = torch.device(f"cuda:{torch.cuda.current_device()}")
    orig_dtype = tensor.dtype
    t = tensor.to(device)
    if orig_dtype not in (torch.float32, torch.float16, torch.bfloat16, torch.float64, torch.long, torch.int32,
                          torch.uint8):
        t = t.long()                                        # NCCL has no bool / int16
    t = t.contiguous()
    sizes = [torch.zeros(1, dtype=torch.long, device=device) for _ in range(dist.get_world_size())]
    dist.all_gather(sizes, torch.tensor([t.shape[0]], dtype=torch.long, device=device))
    max_size = int(max(s.item() for s in sizes))
    if t.shape[0] < max_size:
        t = torch.cat([t, torch.zeros((max_size - t.shape[0], *t.shape[1:]), dtype=t.dtype, device=device)])
    gathered = [torch.zeros_like(t) for _ in sizes]
    dist.all_gather(gathered, t)
    if dist.get_rank() != 0:
        return None
    return torch.cat([g[:int(s.item())] for g, s in zip(gathered, sizes)]).to(orig_dtype).cpu()


def _broadcast_metrics(metrics: dict, keys: list, heads: int, device) -> dict:
    """Per-head metric lists computed on rank 0, sent to every rank."""
    if not dist.is_initialized():
        return metrics
    out = {}
    for k in keys:
        t = (torch.tensor(metrics[k], dtype=torch.float32, device=device) if dist.get_rank() == 0
             else torch.zeros(heads, dtype=torch.float32, device=device))
        dist.broadcast(t, src=0)
        out[k] = [float(v) for v in t.cpu().tolist()]
    return out


@torch.no_grad()
def evaluate_cls(loader, probes, *, is_multilabel: bool, device, heads: int, num_classes: int) -> dict:
    """Accuracy, macro / micro F1 per head (and mAP for multi-label)."""
    probes.eval()
    device_type = "cuda" if "cuda" in str(device) else "cpu"
    preds, labels, scores = [], [], []
    for emb, y in loader:
        emb, y = emb.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
            logits = probes(emb)                                              # (H, B, C)
        # sample-major flattening, so gathered rows reshape back to (N, H, ...)
        if is_multilabel:
            probs = logits.float().sigmoid()
            preds.append((probs > 0.5).long().transpose(0, 1).reshape(-1, num_classes).cpu())
            scores.append(probs.transpose(0, 1).reshape(-1, num_classes).cpu())
            labels.append(y.long().unsqueeze(1).expand(-1, heads, -1).reshape(-1, num_classes).cpu())
        else:
            preds.append(logits.argmax(-1).transpose(0, 1).reshape(-1).long().cpu())
            labels.append(y.long().unsqueeze(1).expand(-1, heads).reshape(-1).cpu())

    preds, labels = _gather_to_rank0(torch.cat(preds)), _gather_to_rank0(torch.cat(labels))
    if is_multilabel:
        scores = _gather_to_rank0(torch.cat(scores))
    if preds is None:
        return {}
    n = preds.shape[0] // heads
    out = {"accuracy": [], "f1_macro": [], "f1_micro": []}
    if is_multilabel:
        out["mAP"] = []
        preds = preds.numpy().astype(bool).reshape(n, heads, num_classes)
        labels = labels.numpy().astype(int).reshape(n, heads, num_classes)
        scores = scores.numpy().reshape(n, heads, num_classes).astype(np.float64)
    else:
        preds, labels = preds.view(n, heads).numpy(), labels.view(n, heads).numpy()
    for h in range(heads):
        p, y = preds[:, h], labels[:, h]
        out["accuracy"].append(float(accuracy_score(y, p)))
        out["f1_macro"].append(float(f1_score(y, p, average="macro")))
        out["f1_micro"].append(float(f1_score(y, p, average="micro")))
        if is_multilabel:
            ap = multilabel_average_precision(y, scores[:, h])
            out["mAP"].append(float(ap) if ap is not None else 0.0)
    return out


@torch.no_grad()
def evaluate_seg(loader, probes, *, device, heads: int, num_classes: int, patch_size: int) -> dict:
    """mIoU and micro IoU per head, from a confusion matrix summed over ranks."""
    probes.eval()
    device_type = "cuda" if "cuda" in str(device) else "cpu"
    conf = torch.zeros((heads, num_classes, num_classes), dtype=torch.float64, device=device)
    for emb, y in loader:
        emb, y = emb.to(device, non_blocking=True), y.to(device, non_blocking=True).long().reshape(-1)
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
            logits = probes(emb).view(heads, emb.shape[0], num_classes, patch_size * patch_size)
        preds = logits.argmax(dim=2)
        valid = y != IGNORE_INDEX
        if not valid.any():
            continue
        for h in range(heads):
            p = preds[h].reshape(-1)[valid].clamp(0, num_classes - 1)
            conf[h] += torch.bincount(y[valid] * num_classes + p, minlength=num_classes ** 2).double().view(
                num_classes, num_classes)
    if dist.is_initialized():
        dist.all_reduce(conf)
    out = {"miou": [], "micro_iou": []}
    for cm in conf:
        inter = torch.diag(cm)
        union = cm.sum(1) + cm.sum(0) - inter
        valid = union > 0
        out["miou"].append(float((inter[valid] / (union[valid] + 1e-8)).mean()) if valid.any() else 0.0)
        out["micro_iou"].append(float(inter.sum() / (union.sum() + 1e-8)))
    return out


def train_probes(train_loader, val_loader, test_loader, *, task: str, lr_list, weight_decay_list, max_epochs: int,
                 in_features: int, num_classes: int, is_multilabel: bool = False, patch_size: Optional[int] = None,
                 use_ln: bool = True, device, rank: int, world_size: int) -> list:
    """Train one head per (lr, weight_decay) at once; each head keeps its best-on-val epoch."""
    specs = list(itertools.product(lr_list, weight_decay_list))
    heads = len(specs)
    out_dim = num_classes * patch_size ** 2 if task == "segmentation" else num_classes
    probe_list = [ProbeHead(in_features, out_dim, use_ln=use_ln) for _ in range(heads)]
    probes = ProbeHeads(probe_list).to(device)
    if world_size > 1:
        probes = DDP(probes, device_ids=[rank % torch.cuda.device_count()])
    base = probes.module if isinstance(probes, DDP) else probes

    # One param group per (lr, wd); biases take no weight decay.
    groups = defaultdict(list)
    for (lr, wd), head in zip(specs, probe_list):
        for name, p in head.named_parameters():
            groups[(float(lr), 0.0 if "bias" in name else float(wd))].append(p)
    param_groups = [{"params": ps, "lr": 0.0, "weight_decay": wd, "base_lr": lr} for (lr, wd), ps in groups.items()]
    try:
        optimizer = torch.optim.AdamW(param_groups, lr=0.0, weight_decay=0.0, betas=(0.9, 0.95), fused=True)
    except (TypeError, RuntimeError):
        optimizer = torch.optim.AdamW(param_groups, lr=0.0, weight_decay=0.0, betas=(0.9, 0.95))

    if task == "segmentation":
        ce = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)
        evaluate = lambda loader: _broadcast_metrics(  # noqa: E731
            evaluate_seg(loader, probes, device=device, heads=heads, num_classes=num_classes, patch_size=patch_size),
            ["miou", "micro_iou"], heads, device)
        select_metric = "miou"
    else:
        ml_loss = nn.MultiLabelSoftMarginLoss()
        keys = ["accuracy", "f1_macro", "f1_micro"] + (["mAP"] if is_multilabel else [])
        evaluate = lambda loader: _broadcast_metrics(  # noqa: E731
            evaluate_cls(loader, probes, is_multilabel=is_multilabel, device=device, heads=heads,
                         num_classes=num_classes), keys, heads, device)
        select_metric = "f1_macro" if is_multilabel else "accuracy"

    steps_per_epoch = max(len(train_loader), 1)
    total_steps = max_epochs * steps_per_epoch
    device_type = "cuda" if "cuda" in str(device) else "cpu"
    best_scores = torch.full((heads,), -float("inf"))
    best_params = [None] * heads
    step = 0
    data_iter = iter(train_loader)
    for epoch in range(1, max_epochs + 1):
        if epoch == 1 or epoch % 10 == 0 or epoch == max_epochs:
            safe_print(f"[probe] epoch {epoch}/{max_epochs}")
        probes.train()
        for _ in range(steps_per_epoch):
            try:
                emb, y = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                emb, y = next(data_iter)
            emb, y = emb.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
                logits = probes(emb)                                          # (H, B, out_dim)
                if task == "segmentation":
                    loss = torch.stack([ce(logits[h].view(emb.shape[0], num_classes, -1), y.long())
                                        for h in range(heads)]).mean()
                elif is_multilabel:
                    loss = torch.stack([ml_loss(logits[h], y.float()) for h in range(heads)]).mean()
                else:
                    loss = F.cross_entropy(logits.permute(1, 2, 0), y.long().unsqueeze(1).expand(-1, heads))
            loss.backward()
            rel_lr = 0.5 * (1.0 + math.cos(math.pi * step / max(1, total_steps)))       # cosine to 0
            for g in optimizer.param_groups:
                g["lr"] = g["base_lr"] * rel_lr
            optimizer.step()
            step += 1

        scores = torch.tensor(evaluate(val_loader)[select_metric], dtype=torch.float32)
        for h in torch.nonzero(scores > best_scores).flatten().tolist():
            best_scores[h] = scores[h]
            best_params[h] = {k: v.detach().cpu().clone() for k, v in base.heads[h].state_dict().items()}

    for h, params in enumerate(best_params):
        if params is not None:
            base.heads[h].load_state_dict(params)
    val_metrics, test_metrics = evaluate(val_loader), evaluate(test_loader)
    return [{"lr": float(lr), "weight_decay": float(wd),
             "val": {k: float(v[h]) for k, v in val_metrics.items()},
             "test": {k: float(v[h]) for k, v in test_metrics.items()}}
            for h, (lr, wd) in enumerate(specs)]


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def _probe_batch_size(n_rows: int, batch_size: int) -> int:
    """At least the configured size, at most ~500 and at least 16 steps per epoch."""
    batch_size = max(batch_size, 2 ** math.ceil(math.log2(max(1, math.ceil(n_rows / 500)))))
    batch_size = min(batch_size, 2 ** math.floor(math.log2(max(1, n_rows // 16))))
    return min(batch_size, MAX_PROBE_BATCH)


@hydra.main(version_base="1.3", config_path="../configs", config_name="LP_eval.yaml")
def main(cfg: DictConfig) -> None:
    if torch.cuda.is_available() and torch.cuda.device_count() > 1 and "RANK" in os.environ \
            and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(dist.get_rank() % torch.cuda.device_count())
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    task = cfg.dataset.task
    if task not in ("classification", "segmentation"):
        raise ValueError(f"Unsupported task {task!r}")
    param = cfg.param.classification if task == "classification" else cfg.param.segmentation
    run_cfg = load_run_config(cfg.ckpt_path)
    if task == "classification":
        pooling_list = list(param.pooling_list) if param.get("pooling_list") else default_pooling(run_cfg)
    else:
        pooling_list = ["mean"]
    seed_list = list(cfg.param.seed_list)
    standardization = cfg.param.standardization
    # A LayerNorm head, unless the features are already standardized.
    use_ln = standardization is None

    # GeoBench emits S2 in the encoder's band layout (S2-NAIP runs record theirs as dataset.s2_bands).
    s2_layout = OmegaConf.select(run_cfg, "dataset.s2_bands", default=None)
    if s2_layout is not None:
        with open_dict(cfg.dataset):
            cfg.dataset.encoder_s2_bands = list(s2_layout)
        safe_print(f"Encoder S2 band layout: {list(s2_layout)}")

    model = load_encoder(cfg.ckpt_path).to(cfg.device).eval()
    patch_size = None
    if task == "segmentation":
        # one patch token per label block of the encoder's patch size (16 for Major-TOM, 8 for S2-NAIP)
        patch_size = int(model.encoder.patch_embed.kernel_size[0])
        if cfg.dataset.get("out_patch_size") is not None and int(cfg.dataset.out_patch_size) != patch_size:
            safe_print(f"out_patch_size {cfg.dataset.out_patch_size} -> {patch_size} (the encoder's patch size)")
    all_results, all_knn = [], []
    for pooling in pooling_list:
        set_seed(seed_list[0])
        datamodule = hydra.utils.instantiate(cfg.datamodule)
        datamodule.setup("fit")
        loaders = {"train": datamodule.train_dataloader(), "val": datamodule.val_dataloader()}
        datamodule.setup("test")
        loaders["test"] = datamodule.test_dataloader()

        feats = {}
        for split, loader in loaders.items():
            if dist.is_initialized():
                loader = torch.utils.data.DataLoader(
                    loader.dataset, batch_size=loader.batch_size, num_workers=loader.num_workers,
                    sampler=DistributedSampler(loader.dataset, shuffle=False), pin_memory=loader.pin_memory)
            feats[split] = get_features(model, loader, task=task, device=cfg.device, patch_size=patch_size,
                                        pooling=pooling)
            safe_print(f"{split} features: {tuple(feats[split].logits.shape)}, labels: {tuple(feats[split].labels.shape)}")
        del loaders
        gc.collect()
        torch.cuda.empty_cache()

        if standardization is not None:
            standardize(feats["train"], feats["val"], feats["test"], mode=str(standardization), device=cfg.device)

        if task == "classification" and cfg.param.classification.get("knn_k_list"):
            knn = evaluate_knn(feats["train"], feats["val"], feats["test"], list(cfg.param.classification.knn_k_list))
            if knn is not None:
                all_knn.append({"pooling": pooling, "all_k": knn})

        on_cpu = True
        if torch.cuda.is_available():
            need = sum(f.logits.numel() * f.logits.element_size() + f.labels.numel() * f.labels.element_size()
                       for f in feats.values())
            free, _ = torch.cuda.mem_get_info(device=cfg.device)
            if need <= free * GPU_MEMORY_FRACTION:
                for f in feats.values():
                    f.to(cfg.device)
                on_cpu = False
            else:
                safe_print(f"Features stay on CPU ({need / 1024**3:.1f} GB > "
                           f"{GPU_MEMORY_FRACTION:.0%} of {free / 1024**3:.1f} GB free).")

        for seed in seed_list:
            set_seed(seed)
            gen = torch.Generator()
            gen.manual_seed(seed)
            n_train = len(feats["train"])
            batch_size = _probe_batch_size(n_train, int(param.batch_size))
            workers = 8 if on_cpu and n_train < SHM_RISKY_ROWS else 0
            if on_cpu and workers:
                torch.multiprocessing.set_sharing_strategy("file_system")
            kw = dict(batch_size=batch_size, num_workers=workers, pin_memory=on_cpu, persistent_workers=workers > 0,
                      prefetch_factor=2 if workers else None)
            train_loader = torch.utils.data.DataLoader(feats["train"], shuffle=True, drop_last=not on_cpu,
                                                       generator=gen, **kw)
            val_loader = torch.utils.data.DataLoader(feats["val"], shuffle=False, **kw)
            test_loader = torch.utils.data.DataLoader(feats["test"], shuffle=False, **kw)
            safe_print(f"Probe: {len(param.lr_list)} lr x {len(param.weight_decay_list)} weight decays, "
                       f"batch size {batch_size}, {n_train:,} train rows")

            sweep = train_probes(
                train_loader, val_loader, test_loader, task=task, lr_list=list(param.lr_list),
                weight_decay_list=list(param.weight_decay_list), max_epochs=int(param.max_epochs),
                in_features=int(feats["train"].logits.shape[-1]), num_classes=int(cfg.dataset.num_classes),
                is_multilabel=bool(cfg.dataset.get("is_multilabel", False)), patch_size=patch_size,
                use_ln=use_ln, device=cfg.device, rank=rank, world_size=world_size)
            for r in sweep:
                all_results.append({**r, "out_patch_size": patch_size, "pooling": pooling, "seed": seed})
            del train_loader, val_loader, test_loader
        del feats
        gc.collect()
        torch.cuda.empty_cache()

    if rank == 0 and all_results:
        best = {}
        for metric in sorted({m for r in all_results for m in r["val"]}):
            r = max((r for r in all_results if metric in r["val"]), key=lambda r: r["val"][metric])
            best[metric] = {"config": {k: r[k] for k in ("lr", "weight_decay", "out_patch_size", "pooling", "seed")},
                            "val": r["val"], "test": r["test"]}
        output = {"best_LP": best, "LP_results": all_results}
        if all_knn:
            # over pooling x k x distance, the best val score (first on ties)
            metric = "f1_micro" if cfg.dataset.get("is_multilabel", False) else "accuracy"
            cands = [{"pooling": e["pooling"], **r} for e in all_knn for r in e["all_k"]]
            output["best_knn"] = {"metric": metric, **max(cands, key=lambda c: c["val"][metric])}
            output["knn_results"] = all_knn
        run_name = os.path.basename(resolve_run_dir(cfg.ckpt_path))
        output_dir = os.path.join(cfg.results_dir, run_name, cfg.output_dir)
        os.makedirs(output_dir, exist_ok=True)
        tag = ckpt_epoch_tag(cfg.ckpt_path)
        output_path = os.path.join(output_dir, f"{cfg.dataset.name}_{run_name}{'_' + tag if tag else ''}.json")
        with open(output_path, "w") as f:
            json.dump(output, f, indent=4)
        safe_print(f"Results saved to {output_path}")

    if dist.is_initialized():
        dist.barrier()


if __name__ == "__main__":
    main()
