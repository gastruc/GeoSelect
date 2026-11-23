"""Cheap downstream probes run during pretraining (every ``eval_LP_every`` epochs).

* classification: KNN (Euclidean and cosine, several k) on standardized frozen
  features; the best configuration on val is logged.
* segmentation: a dense linear probe as in ``src/LP_eval.py`` (each patch token
  predicts the classes of its pixel block), a small (lr, wd) sweep, best val mIoU.

These are progress monitors, not the paper's numbers (``src/LP_eval.py``).
``fraction`` in a geobench_dataset config runs only that share of the batches.
"""

import itertools
import math
import os
import sys
from pathlib import Path
import time
import traceback
from collections import defaultdict
from typing import Any, Optional

import hydra
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from data.datamodule import DataModule
from data.transforms.transform import Identity, SelectModality
from models.metrics.multilabel import multilabel_average_precision
from models.networks.encoder.ViT import pool_tokens
from src import utils

log = utils.get_pylogger(__name__)

# Per-channel standardization fit on train; the probe head has a LayerNorm only without it.
LP_STANDARDIZATION: Optional[str] = "standard"
KNN_K_LIST = (1, 5, 10, 20)
LP_LR_LIST = (1e-3, 1e-2, 1e-1)
LP_WD_LIST = (0.0, 1e-4)
LP_MAX_EPOCHS = 50
LP_MAX_BATCH_SIZE = 4096
SEG_MAX_TRAIN_TOKENS = 500_000
SEG_IGNORE_INDEX = -1
SEG_PATCH_SIZE = 16             # default encoder patch size (S2-NAIP encoders use 8)
REPO_ROOT = Path(__file__).resolve().parents[3]

# ---------------------------------------------------------------------------
# Evaluation datasets
# ---------------------------------------------------------------------------
EVAL_DATASETS = {
    "m-brick-kiln": {
        "config": "GeoBench",
        "geobench_dataset": "m-brick-kiln",
        "train_augmentation": Identity(),
        "test_augmentation": Identity(),
        "modalities": ["s2"],
        "task_type": "classif",
        "num_workers": 4,
        "batch_size": 64,
        "max_iter_train": 1000,
        "max_iter_test": 1000,
    },
    "m-bigearthnet": {
        "config": "GeoBench",
        "geobench_dataset": "m-bigearthnet",
        "train_augmentation": Identity(),
        "test_augmentation": Identity(),
        "modalities": ["s2"],
        "task_type": "classif",
        "is_multilabel": True,
        "num_workers": 4,
        "batch_size": 64,
        "max_iter_train": 1000,
        "max_iter_test": 1000,
    },
    # "label" loads the dense mask
    "m-cashew-plant": {
        "config": "GeoBench",
        "geobench_dataset": "m-cashew-plant",
        "train_augmentation": Identity(),
        "test_augmentation": Identity(),
        "modalities": ["s2", "label"],
        "task_type": "semseg",
        "num_workers": 4,
        "batch_size": 16,
        "max_iter_train": 1000,
        "max_iter_test": 1000,
    },
}


# Sentinel-1 suite for encoders taking the 3-channel (vv, vh, ratio) dB stack.
# Capped at LP_S1_MAX_IMAGES images: BigEarthNet-S1 through max_samples (evenly
# spaced over the dataset), both through max_iter_*. SelectModality("s1") drops
# the other sensor and the time axis these loaders emit.
LP_S1_MAX_IMAGES = 2000

EVAL_DATASETS_S1 = {
    "sen1floods11": {
        "config": "Sen1floods11",
        "train_augmentation": SelectModality("s1"),
        "test_augmentation": SelectModality("s1"),
        "modalities": ["s1"],
        "task_type": "semseg",
        "num_workers": 4,
        "batch_size": 8,
        "max_iter_train": max(1, LP_S1_MAX_IMAGES // 8),
        "max_iter_test": max(1, LP_S1_MAX_IMAGES // 8),
    },
    "bigearthnet-s1": {
        "config": "BigEarthNetS1",
        "train_augmentation": SelectModality("s1"),
        "test_augmentation": SelectModality("s1"),
        "modalities": ["s1"],
        "task_type": "classif",
        "is_multilabel": True,
        "num_workers": 4,
        "batch_size": 64,
        "max_iter_train": max(1, LP_S1_MAX_IMAGES // 64),
        "max_iter_test": max(1, LP_S1_MAX_IMAGES // 64),
        "overrides": {
            "max_samples": LP_S1_MAX_IMAGES,
            "train_dataset.max_samples": LP_S1_MAX_IMAGES,
            "val_dataset.max_samples": LP_S1_MAX_IMAGES,
            "test_dataset.max_samples": LP_S1_MAX_IMAGES,
        },
    },
}

EVAL_DATASETS_BY_SENSOR = {
    "s2": EVAL_DATASETS,
    "s1": EVAL_DATASETS_S1,
}


# ---------------------------------------------------------------------------
# Probe heads (batched LayerNorm + Linear)
# ---------------------------------------------------------------------------

def _use_ln(standardization: Optional[str] = LP_STANDARDIZATION) -> bool:
    return standardization is None


class LayerNormLinearClassifier(nn.Module):
    """LayerNorm (optional) + Linear."""

    def __init__(self, in_features: int, out_features: int, *, use_ln: bool = True):
        super().__init__()
        self.use_ln = use_ln
        self.ln = nn.LayerNorm(in_features) if use_ln else nn.Identity()
        self.linear = nn.Linear(in_features, out_features)
        nn.init.trunc_normal_(self.linear.weight, std=0.02)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(self.ln(x))


class BatchedLayerNormLinearProbes(nn.Module):
    """H heads evaluated at once: (B, D) -> (H, B, C)."""

    def __init__(self, heads: list[nn.Module]):
        super().__init__()
        self.heads = nn.ModuleList(heads)
        self.use_ln = isinstance(getattr(self.heads[0], "ln", None), nn.LayerNorm)
        self.ln_eps = self.heads[0].ln.eps if self.use_ln else 0.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_fp32 = x.float()
        W = torch.stack([h.linear.weight for h in self.heads], dim=0)  # [H, C, D]
        b = torch.stack([h.linear.bias for h in self.heads], dim=0)  # [H, C]

        if not self.use_ln:
            # Shared input across heads (no per-head LayerNorm).
            return torch.einsum("bd,hcd->hbc", x_fp32, W) + b[:, None, :]

        mean = x_fp32.mean(dim=-1, keepdim=True)
        var = x_fp32.var(dim=-1, unbiased=False, keepdim=True)
        x_hat = (x_fp32 - mean) / torch.sqrt(var + self.ln_eps)
        ln_weight = torch.stack([h.ln.weight for h in self.heads], dim=0)  # [H, D]
        ln_bias = torch.stack([h.ln.bias for h in self.heads], dim=0)  # [H, D]
        x_affine = x_hat.unsqueeze(0) * ln_weight[:, None, :] + ln_bias[:, None, :]  # [H, B, D]
        return torch.bmm(x_affine, W.transpose(1, 2)) + b[:, None, :]  # [H, B, C]


def _make_fused_adamw(param_groups: list[dict[str, Any]]):
    """AdamW with ``fused=True`` when supported (falls back otherwise)."""
    try:
        return torch.optim.AdamW(
            param_groups, lr=0.0, weight_decay=0.0, betas=(0.9, 0.95), fused=True
        )
    except (TypeError, RuntimeError):
        return torch.optim.AdamW(
            param_groups, lr=0.0, weight_decay=0.0, betas=(0.9, 0.95)
        )


def _set_cosine_lr(optimizer: torch.optim.Optimizer, step: int, total_steps: int) -> float:
    """Cosine schedule (no warmup, anneals to 0), applied per group via ``base_lr``."""
    rel_lr = 0.5 * (1.0 + math.cos(math.pi * step / max(1, total_steps)))
    for group in optimizer.param_groups:
        group["lr"] = group.get("base_lr", group.get("lr", 0.0)) * rel_lr
    return rel_lr


def _minibatch_indices(n: int, batch_size: int, shuffle: bool, generator, device):
    """Yield index tensors (on ``device``) over ``range(n)`` in batches."""
    idx = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for start in range(0, n, batch_size):
        yield idx[start : start + batch_size].to(device)


# ---------------------------------------------------------------------------
# Feature standardization
# ---------------------------------------------------------------------------

def _standardize_features(
    features_train: np.ndarray,
    features_val: np.ndarray,
    *,
    mode: Optional[str],
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a per-channel standardizer on TRAIN and apply it to both splits."""
    if mode is None:
        return features_train, features_val
    mu = features_train.mean(axis=0, keepdims=True)
    if mode == "standard":
        sigma = features_train.std(axis=0, keepdims=True) + eps
    elif mode == "center":
        sigma = 1.0
    else:
        raise ValueError(f"standardization must be None, 'standard' or 'center', got {mode!r}")
    return (features_train - mu) / sigma, (features_val - mu) / sigma


# ---------------------------------------------------------------------------
# Linear probe (batched (lr, wd) sweep)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _seg_confusion(
    container: nn.Module,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    *,
    heads: int,
    num_classes: int,
    patch_area: int,
    device: torch.device,
    batch_size: int,
    ignore_index: int,
) -> torch.Tensor:
    """Per-head pixel confusion matrix over val, shape ``[H, C, C]`` (rows=true)."""
    container.eval()
    device_type = "cuda" if "cuda" in str(device) else "cpu"
    conf = torch.zeros(heads, num_classes, num_classes, dtype=torch.float64, device=device)
    for idxb in _minibatch_indices(X_val.shape[0], batch_size, False, None, device):
        xb = X_val[idxb]
        yb = y_val[idxb].long()  # [B, patch_area]
        with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
            logits = container(xb).view(heads, xb.shape[0], num_classes, patch_area)
        preds = logits.argmax(dim=2)  # [H, B, patch_area]
        lab = yb.reshape(-1)  # [B*patch_area]
        valid = lab != ignore_index
        if not valid.any():
            continue
        lab_v = lab[valid].clamp(0, num_classes - 1)
        for h in range(heads):
            p = preds[h].reshape(-1)[valid].clamp(0, num_classes - 1)
            bins = torch.bincount(
                lab_v * num_classes + p, minlength=num_classes * num_classes
            ).to(torch.float64)
            conf[h] += bins.view(num_classes, num_classes)
    return conf


def run_seg_probe_sweep(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    *,
    num_classes: int,
    patch_area: int,
    device: torch.device,
    lr_list=LP_LR_LIST,
    wd_list=LP_WD_LIST,
    max_epochs: int = LP_MAX_EPOCHS,
    batch_size: int = LP_MAX_BATCH_SIZE,
    generator: Optional[torch.Generator] = None,
    ignore_index: int = SEG_IGNORE_INDEX,
) -> tuple[float, float, tuple[float, float]]:
    """One head per (lr, wd) on (rows, D) token features and (rows, patch_area) pixel labels.

    Returns the best final val mIoU, its micro IoU and its (lr, wd).
    """
    in_features = int(X_train.shape[1])
    out_dim = int(num_classes) * int(patch_area)
    specs = list(itertools.product(lr_list, wd_list))
    heads = len(specs)

    use_ln = _use_ln()
    probes = [LayerNormLinearClassifier(in_features, out_dim, use_ln=use_ln) for _ in specs]
    container = BatchedLayerNormLinearProbes(probes).to(device)

    # One optimizer, per-head base_lr / weight_decay (biases excluded from wd).
    groups: dict[tuple[float, float], dict[str, Any]] = defaultdict(
        lambda: {"params": [], "base_lr": 0.0}
    )
    for (lr, wd), head in zip(specs, probes):
        for name, p in head.named_parameters():
            if not p.requires_grad:
                continue
            group_wd = 0.0 if "bias" in name else float(wd)
            key = (float(lr), group_wd)
            groups[key]["params"].append(p)
            groups[key]["base_lr"] = float(lr)
    optim_groups = [
        {"params": g["params"], "lr": 0.0, "weight_decay": wd_bias, "base_lr": g["base_lr"]}
        for (lr, wd_bias), g in groups.items()
    ]
    optimizer = _make_fused_adamw(optim_groups)

    n = int(X_train.shape[0])
    steps_per_epoch = max(1, math.ceil(n / batch_size))
    total_steps = max_epochs * steps_per_epoch
    global_step = 0
    ce = nn.CrossEntropyLoss(ignore_index=ignore_index)
    device_type = "cuda" if "cuda" in str(device) else "cpu"

    container.train()
    for _epoch in range(max_epochs):
        for idxb in _minibatch_indices(n, batch_size, True, generator, device):
            xb = X_train[idxb]
            yb = y_train[idxb].long()  # [B, patch_area]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
                logits = container(xb).view(heads, xb.shape[0], num_classes, patch_area)
                # CE per head: input [B, C, patch_area], target [B, patch_area].
                loss = torch.stack([ce(logits[h], yb) for h in range(heads)]).mean()
            loss.backward()
            _set_cosine_lr(optimizer, global_step, total_steps)
            optimizer.step()
            global_step += 1

    # Endpoint selection: pixel confusion matrix per head, pick best mIoU.
    conf = _seg_confusion(
        container, X_val, y_val, heads=heads, num_classes=num_classes,
        patch_area=patch_area, device=device, batch_size=batch_size,
        ignore_index=ignore_index,
    )
    best_miou, best_micro, best_h = -1.0, 0.0, 0
    for h in range(heads):
        cm = conf[h]
        inter = torch.diag(cm)
        union = cm.sum(dim=1) + cm.sum(dim=0) - inter
        valid = union > 0
        miou = (inter[valid] / (union[valid] + 1e-8)).mean().item() if valid.any() else 0.0
        micro = (inter.sum() / (union.sum() + 1e-8)).item()
        if miou > best_miou:
            best_miou, best_micro, best_h = float(miou), float(micro), h
    return best_miou, best_micro, specs[best_h]


# ---------------------------------------------------------------------------
# KNN probe (Euclidean + cosine)
# ---------------------------------------------------------------------------

def _probe_n_threads() -> int:
    """OpenMP threads for sklearn's KNN: one rank's share of the node, at most 8.

    sklearn sizes its KNN kernel from the OpenMP core count (ignoring n_jobs) and
    calls BLAS inside every thread; on large nodes OpenBLAS then aborts with
    "too many memory regions".
    """
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    world_size = max(1, int(os.environ.get("WORLD_SIZE", "1") or 1))
    return max(1, min(8, cpus // world_size))


def _knn_multilabel_map(knn, X_val, y_val) -> Optional[float]:
    """Multi-label mAP scored by the per-class neighbour vote fraction."""
    try:
        proba = knn.predict_proba(X_val)
    except Exception:
        return None
    if not isinstance(proba, list):
        proba = [proba]

    cols = []
    for k, p in enumerate(proba):
        p = np.asarray(p)
        if p.ndim == 2 and p.shape[1] > 1:
            cols.append(p[:, 1])            # P(label k present)
        else:
            # constant label in train: a single column
            seen = knn.classes_[k] if isinstance(knn.classes_, list) else knn.classes_
            val = float(np.ravel(seen)[0])
            cols.append(np.full(p.shape[0], val, dtype=np.float64))
    return multilabel_average_precision(y_val, np.column_stack(cols))


def run_knn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    k_list=KNN_K_LIST,
    is_multilabel: bool = False,
) -> Optional[dict]:
    """KNN over ``k_list`` in Euclidean and cosine spaces; return best-val config."""
    best: Optional[dict] = None
    n_threads = _probe_n_threads()
    with threadpool_limits(limits={"blas": 1, "openmp": n_threads}):
        for cosine in (False, True):
            Xt = normalize(X_train, axis=1, norm="l2") if cosine else X_train
            Xv = normalize(X_val, axis=1, norm="l2") if cosine else X_val
            for k in k_list:
                kk = min(int(k), len(Xt))
                if kk < 1:
                    continue
                knn = KNeighborsClassifier(n_neighbors=kk, n_jobs=n_threads)
                knn.fit(Xt, y_train)
                pred = knn.predict(Xv)
                acc = float(accuracy_score(y_val, pred))
                f1m = float(f1_score(y_val, pred, average="macro", zero_division=0))
                f1u = float(f1_score(y_val, pred, average="micro", zero_division=0))
                entry = {"accuracy": acc, "f1_macro": f1m, "f1_micro": f1u,
                         "k": kk, "cosine": cosine}
                if is_multilabel:
                    entry["mAP"] = _knn_multilabel_map(knn, Xv, y_val)
                sel = f1m if is_multilabel else acc
                if best is None or sel > best["_sel"]:
                    entry["_sel"] = sel
                    best = entry
    if best is not None:
        best.pop("_sel", None)
    return best


# ---------------------------------------------------------------------------
# Segmentation: dense per-pixel token labelling (no label down-sampling)
# ---------------------------------------------------------------------------

def _infer_token_grid(num_tokens: int) -> int:
    """Side length of the (assumed square) ViT token grid."""
    grid = int(round(math.isqrt(int(num_tokens))))
    if grid * grid != int(num_tokens):
        raise ValueError(
            f"Cannot map {num_tokens} patch tokens to a square grid; "
            "segmentation token labelling assumes a square token layout."
        )
    return grid


def _tokenize_segmentation_dense(
    features: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    input_hw: tuple[int, int],
    ignore_index: int = SEG_IGNORE_INDEX,
    expected_patch: Optional[int] = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """(N, T, D) tokens and (N, H, W) masks -> (N*T, D) rows and their (N*T, patch_area) pixel labels.

    The mask is nearest-resized to the encoder input so it tiles the token grid;
    pixels outside [0, num_classes) become ``ignore_index``.
    """
    feats = np.asarray(features)
    if feats.ndim != 3:
        raise ValueError(f"segmentation features must be (N, T, D), got {feats.shape}")
    N, T, D = feats.shape
    grid = _infer_token_grid(T)

    Hin = (int(input_hw[0]) // grid) * grid
    Win = (int(input_hw[1]) // grid) * grid
    if Hin <= 0 or Win <= 0:
        raise ValueError(f"encoder input {tuple(input_hw)} too small for a {grid}x{grid} token grid")
    Ph, Pw = Hin // grid, Win // grid
    exp_p = int(expected_patch) if expected_patch else SEG_PATCH_SIZE
    if Ph != exp_p or Pw != exp_p:
        log.warning(
            f"segmentation patch size {Ph}x{Pw} != expected {exp_p} "
            f"(encoder input {tuple(input_hw)} with a {grid}x{grid} token grid); "
            "check the encoder patch size and the GeoBench resize."
        )

    lab = torch.from_numpy(np.asarray(labels))
    if lab.ndim == 4 and lab.shape[1] == 1:
        lab = lab[:, 0]
    if lab.ndim != 3:
        raise ValueError(f"segmentation labels must be (N, H, W), got {tuple(lab.shape)}")

    lab = F.interpolate(lab.float().unsqueeze(1), size=(Hin, Win), mode="nearest").squeeze(1).long()
    lab = torch.where((lab >= 0) & (lab < num_classes), lab, torch.full_like(lab, ignore_index))

    # (N, Hin, Win) -> (N, grid, grid, Ph*Pw) -> per-token pixel blocks.
    lab = lab.reshape(N, grid, Ph, grid, Pw).permute(0, 1, 3, 2, 4).reshape(N, grid * grid, Ph * Pw)

    feat_rows = feats.reshape(N * T, D)
    label_rows = lab.reshape(N * T, Ph * Pw).numpy().astype(np.int64)
    return feat_rows, label_rows, int(Ph * Pw)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def detect_and_fix_NAN(x: np.ndarray, name: str) -> np.ndarray:
    """Replace NaN / Inf values with 0, emitting a warning when found."""
    if np.isnan(x).any():
        log.warning(f"NaN detected in {name}; replacing with 0.")
        x[np.isnan(x)] = 0
    if np.isinf(x).any():
        log.warning(f"Inf detected in {name}; replacing with 0.")
        x[np.isinf(x)] = 0
    return x


# ---------------------------------------------------------------------------
# Probing
# ---------------------------------------------------------------------------

def _resolve_max_batches(dataloader, max_iter: Optional[int], fraction: float) -> int:
    """Number of batches to run: ``fraction`` of the loader, capped by ``max_iter``."""
    n = len(dataloader)
    if fraction is not None and 0.0 < float(fraction) < 1.0:
        n = max(1, int(math.ceil(float(fraction) * n)))
    if max_iter:
        n = min(int(max_iter), n)
    return max(1, n)


def train_LP(
    dataloader_train,
    dataloader_val,
    dataset_name: str,
    type: str,
    model: nn.Module,
    device: torch.device,
    max_iter_train: int,
    max_iter_test: int,
    is_multilabel: bool = False,
    fraction: float = 1.0,
    num_classes: Optional[int] = None,
    verbose: bool = False,
    pooling: str = "patch_mean",
) -> dict:
    """Probe the frozen encoder on one dataset.

    ``type`` is "classif" (KNN; returns knn_accuracy / knn_f1_macro / knn_f1_micro
    [/ knn_mAP]) or "semseg" (dense linear probe; returns miou / micro_iou).
    The encoder takes (B, C, H, W) and returns (B, n_registers + T, D) tokens;
    ``pooling`` builds the classification feature (see ``pool_tokens``).
    """
    model.eval()
    device = torch.device(device)
    input_hw = None
    # Eval datasets already yield images in the encoder's band layout (GeoBench
    # reorders S2 to it, see build_probe_datasets' s2_bands), so only the channel count is checked.
    expected_c = getattr(getattr(model, "patch_embed", None), "in_channels", None)

    @torch.no_grad()
    def extract_features(dataloader, max_batches, split):
        nonlocal input_hw
        feat_list, label_list = [], []
        if verbose:
            print(f"  [{split}] extracting features (<= {max_batches} batches)")
        for i, batch in enumerate(dataloader):
            label = batch.pop("label")
            batch = {k: v.to(device) for k, v in batch.items() if hasattr(v, "to")}
            img_keys = [k for k in batch if k != "name"]
            assert img_keys, f"No image tensor in batch (keys: {list(batch.keys())})."
            x = batch[img_keys[0]]
            input_hw = (int(x.shape[-2]), int(x.shape[-1]))
            if expected_c is not None and x.shape[1] != expected_c:
                raise ValueError(f"{dataset_name}: the encoder takes {expected_c} channels, the batch has {x.shape[1]}.")

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                tokens = model(x)
            if type == "classif":
                out = pool_tokens(tokens, model.n_registers, pooling)
            else:
                out = tokens[:, model.n_registers:, :]
            feat_list.append(out.cpu().float())
            label_list.append(label.cpu())
            if i + 1 >= max_batches:
                break
        return torch.cat(feat_list).numpy(), torch.cat(label_list).numpy()

    if verbose:
        print(f"\n=== {dataset_name} (fraction={fraction}) ===")
    t0 = time.time()
    features_train, labels_train = extract_features(
        dataloader_train, _resolve_max_batches(dataloader_train, max_iter_train, fraction), "train")
    features_val, labels_val = extract_features(
        dataloader_val, _resolve_max_batches(dataloader_val, max_iter_test, fraction), "val")
    t_sample = time.time() - t0

    if type == "classif":
        features_train = detect_and_fix_NAN(features_train, f"features_train_{dataset_name}")
        features_val = detect_and_fix_NAN(features_val, f"features_val_{dataset_name}")
        if is_multilabel:
            labels_train = labels_train.reshape(labels_train.shape[0], -1).astype(np.int64)
            labels_val = labels_val.reshape(labels_val.shape[0], -1).astype(np.int64)
        else:
            while labels_train.ndim > 1:
                labels_train = np.argmax(labels_train, axis=1)
                labels_val = np.argmax(labels_val, axis=1)
        features_train, features_val = _standardize_features(features_train, features_val, mode=LP_STANDARDIZATION)
        features_train = np.ascontiguousarray(features_train, dtype=np.float32)
        features_val = np.ascontiguousarray(features_val, dtype=np.float32)

        knn_best = run_knn(features_train, labels_train, features_val, labels_val, is_multilabel=is_multilabel)
        if verbose:
            print(f"  done (sample={t_sample:.1f}s, KNN best={knn_best})")
        if knn_best is None:
            return {}
        out = {"knn_accuracy": float(knn_best["accuracy"]), "knn_f1_macro": float(knn_best["f1_macro"]),
               "knn_f1_micro": float(knn_best["f1_micro"])}
        if knn_best.get("mAP") is not None:
            out["knn_mAP"] = float(knn_best["mAP"])
        return out

    if type != "semseg":
        raise ValueError(f"Unknown task type={type!r}; expected 'classif' or 'semseg'.")
    if input_hw is None:
        raise RuntimeError(f"{dataset_name}: no batch was extracted.")
    seg_ncls = int(num_classes) if num_classes else int(max(labels_train.max(), labels_val.max())) + 1
    enc_patch = getattr(getattr(model, "patch_embed", None), "kernel_size", None)
    enc_patch = int(enc_patch[0]) if enc_patch is not None else None
    X_tr, y_tr, patch_area = _tokenize_segmentation_dense(features_train, labels_train, seg_ncls, input_hw,
                                                          expected_patch=enc_patch)
    X_va, y_va, _ = _tokenize_segmentation_dense(features_val, labels_val, seg_ncls, input_hw,
                                                 expected_patch=enc_patch)
    X_tr = detect_and_fix_NAN(X_tr, f"tokens_train_{dataset_name}")
    X_va = detect_and_fix_NAN(X_va, f"tokens_val_{dataset_name}")
    if X_tr.shape[0] > SEG_MAX_TRAIN_TOKENS:
        idx = np.random.default_rng(0).choice(X_tr.shape[0], SEG_MAX_TRAIN_TOKENS, replace=False)
        X_tr, y_tr = X_tr[idx], y_tr[idx]
    X_tr, X_va = _standardize_features(X_tr, X_va, mode=LP_STANDARDIZATION)

    X_train = torch.from_numpy(np.ascontiguousarray(X_tr, dtype=np.float32)).to(device)
    X_val = torch.from_numpy(np.ascontiguousarray(X_va, dtype=np.float32)).to(device)
    gen = torch.Generator()
    gen.manual_seed(0)
    t1 = time.time()
    miou, micro_iou, best_spec = run_seg_probe_sweep(
        X_train, torch.from_numpy(y_tr).to(device), X_val, torch.from_numpy(y_va).to(device),
        num_classes=seg_ncls, patch_area=patch_area, device=device,
        batch_size=int(min(LP_MAX_BATCH_SIZE, max(1, X_train.shape[0]))), generator=gen)
    if verbose:
        print(f"  done (sample={t_sample:.1f}s, LP={time.time() - t1:.1f}s, miou={miou:.4f}, "
              f"best lr={best_spec[0]:g} wd={best_spec[1]:g})")
    return {"miou": float(miou), "micro_iou": float(micro_iou)}


def evaluate_probes(datasets_config, model, device: torch.device, verbose: bool = False,
                    pooling: str = "patch_mean") -> dict:
    """Run the probes on every dataset; returns ``{"<dataset>_<metric>": value}``.

    A dataset that fails logs its traceback and reports ``<dataset>_ft_failed``,
    so it does not discard the others.
    """
    metrics = {}
    for dataset in datasets_config:
        name = dataset["out_name"]
        try:
            result = train_LP(
                dataloader_train=dataset["train_dataloader"], dataloader_val=dataset["val_dataloader"],
                dataset_name=dataset["name"], type=dataset["task_type"], model=model, device=device,
                max_iter_train=dataset["max_iter_train"], max_iter_test=dataset["max_iter_test"],
                is_multilabel=dataset.get("is_multilabel", False),
                fraction=float(dataset.get("fraction", 1.0) or 1.0), num_classes=dataset.get("num_classes"),
                verbose=verbose, pooling=pooling)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                print(f"[probe] {name} failed:\n{traceback.format_exc()}", file=sys.stderr, flush=True)
                result = {"ft_failed": 1.0}
            else:
                print(f"CUDA OOM on {name}: {e}")
                result = {}
        except Exception:
            # stderr, not the logger: the logger only prints on rank 0
            print(f"[probe] {name} failed:\n{traceback.format_exc()}", file=sys.stderr, flush=True)
            result = {"ft_failed": 1.0}
        metrics.update({f"{name}_{k}": v for k, v in result.items()})
    return metrics


def build_probe_datasets(data_dir: str, verbose: bool = False, sensor: str = "s2",
                         s2_bands: Optional[list] = None) -> list:
    """Dataloaders and settings of the ``sensor`` ("s2" or "s1") probe suite. ``s2_bands``: band
    layout of the encoder (None = the 12 Major-TOM bands), for an S2-NAIP encoder."""
    if sensor not in EVAL_DATASETS_BY_SENSOR:
        raise ValueError(f"Unknown probe sensor {sensor!r}; expected one of {sorted(EVAL_DATASETS_BY_SENSOR)}.")

    list_dataconfig = []
    for dataset_name, dataset_config in EVAL_DATASETS_BY_SENSOR[sensor].items():
        dataconfig = OmegaConf.load(REPO_ROOT / "configs" / "dataset" / f"{dataset_config['config']}.yaml")
        if "geobench_dataset" in dataset_config:
            dataconfig["geobench_dataset"] = OmegaConf.load(
                REPO_ROOT / "configs" / "dataset" / "geobench_dataset" / f"{dataset_config['geobench_dataset']}.yaml")
        dataconfig["modalities"] = dataset_config["modalities"]
        if s2_bands is not None and sensor == "s2":
            dataconfig["encoder_s2_bands"] = list(s2_bands)
        dataconfig["data_dir"] = f"{data_dir}/${{dataset.name}}/"
        dataconfig["paths"] = {"data_dir": f"{data_dir}/", "root_dir": str(REPO_ROOT)}
        dataconfig["out_name"] = dataset_name
        for key in ("num_workers", "batch_size", "max_iter_train", "max_iter_test"):
            dataconfig[key] = dataset_config.get(key)
        for dotted_key, val in dataset_config.get("overrides", {}).items():
            *parents, leaf = dotted_key.split(".")
            target = dataconfig
            for k in parents:
                target = target[k]
            target[leaf] = val

        # transforms are Python objects: set them after resolving the config
        for split in ("train_dataset", "val_dataset", "test_dataset"):
            dataconfig[split]["transform"] = None
        dataconfig["dataset"] = dataconfig
        dataconfig = OmegaConf.to_container(dataconfig, resolve=True)
        dataconfig["task_type"] = dataset_config["task_type"]
        dataconfig.setdefault("num_classes", dataconfig.get("num_classes"))
        dataconfig["is_multilabel"] = dataset_config.get("is_multilabel", False)
        dataconfig["train_dataset"]["transform"] = dataset_config["train_augmentation"]
        dataconfig["val_dataset"]["transform"] = dataset_config["test_augmentation"]
        dataconfig["test_dataset"]["transform"] = dataset_config["test_augmentation"]

        datamodule = DataModule(
            train_dataset=hydra.utils.instantiate(dataconfig["train_dataset"]),
            val_dataset=hydra.utils.instantiate(dataconfig["val_dataset"]),
            test_dataset=hydra.utils.instantiate(dataconfig["test_dataset"]),
            global_batch_size=dataconfig["batch_size"], num_nodes=1, num_devices=1,
            num_workers=dataconfig["num_workers"], verbose=verbose)
        datamodule.setup()
        dataconfig["train_dataloader"] = datamodule.train_dataloader()
        dataconfig["val_dataloader"] = datamodule.val_dataloader()
        list_dataconfig.append(dataconfig)
    return list_dataconfig
