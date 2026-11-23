"""UniverSat embedding of every pool image of S2-NAIP: one row per (tile, date), each date on its own.

    python -m s2naip.embed --root $S2NAIP --out-dir $EMB                 # token mean   (embedding)
    python -m s2naip.embed --root $S2NAIP --out-dir $EMB_STD --emit std  # token std    (emb_std)

Paper settings (the defaults): input at 20 m (the 10 m bands are 2x2-averaged, the 20 m bands are
native, 32 x 32 px), 160 m patches, i.e. 4 x 4 output tokens; images with ready_row >= 0,
cloud_frac <= 0.05 and no missing pixel. ``embedding`` is the mean of the output tokens, ``emb_std``
their per-feature (population) standard deviation, the input of the local diversity L_i. Both passes
use the same forward and the same row order. The paper also ran --compile max-nocg --compile-qkv
--fast-small-attn (faster, cosine >= 0.99999 to the eager forward).

Input: the quality tables and GPU-ready records of s2naip.clean. Output: one parquet per tar,
<out-dir>/sentinel2_<zone>/<tar>.parquet with projection, col, row, index and the 768-d float16 vector,
sorted by (col, row, index), written once every image of the tar is embedded, so the step resumes.
Ranks take tars[rank::world] (--rank / --world-size, or the RANK / WORLD_SIZE or SLURM_PROCID /
SLURM_NTASKS variables).
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from .common import HI_LEN, REC_LEN, kept_mask, list_tars

REC_BYTES = 2 * REC_LEN
NORM = os.path.join(os.path.dirname(os.path.abspath(__file__)), "universat_norm.json")
UNIVERSAT = "gastruc/UniverSat"

# Channel order of a ready record, and the physical band fed to each of UniverSat's "s2" wavelength slots.
RAW_BANDS = ["B02", "B03", "B04", "B08", "B05", "B06", "B07", "B8A", "B11", "B12"]
SLOT_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
PERM = [RAW_BANDS.index(b) for b in SLOT_BANDS]


# ---------------------------------------------------------------------------
# UniverSat
# ---------------------------------------------------------------------------
def load_model(universat_dir: Optional[str], device: str, compile_mode: str, compile_qkv: bool, small_attn: bool):
    if universat_dir:
        if universat_dir not in sys.path:
            sys.path.insert(0, universat_dir)
        model = torch.hub.load(universat_dir, "universat", source="local", pretrained=True)
    else:
        model = torch.hub.load(UNIVERSAT, "universat", pretrained=True)
    model = model.eval().to(device)
    set_compilation(model, compile_mode, compile_qkv, small_attn)
    return model


def _install_small_attention(utils_ViT) -> None:
    """Attention of 1 query to ~10 channel tokens (UniverSat's spectral block) as two matmuls with an fp32
    softmax: same maths, far faster than the fused kernels at that size."""
    orig = utils_ViT.fused_sdpa
    orig_fn = getattr(orig, "__wrapped__", orig)

    def fused_sdpa(q, k, v, attn_mask=None):
        if attn_mask is None and q.shape[-2] <= 4 and k.shape[-2] <= 512:
            out_dtype = (torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda")
                         else torch.promote_types(q.dtype, v.dtype))
            s = torch.matmul(q.float(), k.float().transpose(-1, -2)) * (q.shape[-1] ** -0.5)
            return torch.matmul(s.softmax(-1), v.float()).to(out_dtype)
        return orig_fn(q, k, v, attn_mask=attn_mask)

    utils_ViT.fused_sdpa = fused_sdpa


def set_compilation(hub, mode: str, compile_qkv: bool = False, small_attn: bool = False) -> None:
    """Compile UniverSat's patch encoder (UPE) and trunk; every batch has the same shape."""
    import torch._dynamo
    from types import MethodType
    inner = getattr(hub, "model", hub)
    if small_attn or (compile_qkv and mode != "eager"):
        try:
            from models.networks.encoder.utils import utils_ViT      # UniverSat's source tree
        except ImportError:
            print("UniverSat source not importable (pass --universat): --compile-qkv / --fast-small-attn ignored",
                  flush=True)
        else:
            if small_attn:
                _install_small_attention(utils_ViT)
            if compile_qkv and mode != "eager":                       # get_qkv is marked compiler-disabled
                for name in dir(utils_ViT):
                    cls_ = getattr(utils_ViT, name)
                    fn = getattr(cls_, "get_qkv", None) if isinstance(cls_, type) else None
                    if fn is not None and hasattr(fn, "__wrapped__") and "get_qkv" in vars(cls_):
                        cls_.get_qkv = fn.__wrapped__
    cls = type(inner)
    if not (hasattr(cls, "UPE_forward") and hasattr(cls, "ViT_forward")):
        return
    upe = MethodType(getattr(cls.UPE_forward, "__wrapped__", cls.UPE_forward), inner)
    trunk = MethodType(getattr(cls.ViT_forward, "__wrapped__", cls.ViT_forward), inner)
    if mode == "eager":
        torch._dynamo.config.disable = True
    else:
        torch._dynamo.config.disable = False
        upe = torch.compile(upe, mode={"max": "max-autotune", "max-nocg": "max-autotune-no-cudagraphs",
                                       "fast": "default"}[mode])
        trunk = torch.compile(trunk, dynamic=False)
    object.__setattr__(inner, "UPE_forward", upe)
    object.__setattr__(inner, "ViT_forward", trunk)


def forward_tokens(model, x: torch.Tensor, patch_size: float, use_amp: bool, input_res: float) -> torch.Tensor:
    kw = {} if input_res == 10.0 else {"input_res": {"s2": float(input_res)}}
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
        tokens, _ = model.encode({"s2": x}, patch_size=patch_size, **kw)
    return tokens


def load_norm(path: str, device) -> Tuple[torch.Tensor, torch.Tensor]:
    """UniverSat's S2-NAIP pretraining statistics, per physical band, in slot order."""
    with open(path) as f:
        d = json.load(f)
    by_band = {b: (m, s) for b, m, s in zip(d["bands"], d["mean"], d["std"])}
    mean = torch.tensor([by_band[b][0] for b in SLOT_BANDS], dtype=torch.float32, device=device)
    std = torch.tensor([by_band[b][1] for b in SLOT_BANDS], dtype=torch.float32, device=device)
    return mean.view(1, -1, 1, 1), std.clamp_min(1e-6).view(1, -1, 1, 1)


def preprocess(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, input_res: float) -> torch.Tensor:
    """(B, 22528) uint16 bits (as int16) -> z-scored float32 (B, 10, S, S) in slot order.

    10 m: the 20 m bands bilinearly upsampled; 20 m: the 10 m bands 2x2-averaged; 40 m: 4x4 and 2x2 averages."""
    B = x.shape[0]
    h = (x[:, :HI_LEN].to(torch.int32) & 0xFFFF).to(torch.float32).view(B, 4, 64, 64)
    lo = (x[:, HI_LEN:].to(torch.int32) & 0xFFFF).to(torch.float32).view(B, 6, 32, 32)
    if input_res == 10:
        lo = F.interpolate(lo, size=(64, 64), mode="bilinear", align_corners=False)
    elif input_res == 20:
        h = F.avg_pool2d(h, 2)
    elif input_res == 40:
        h = F.avg_pool2d(h, 4)
        lo = F.avg_pool2d(lo, 2)
    else:
        raise ValueError(f"input_res {input_res} not in (10, 20, 40)")
    return torch.cat([h, lo], 1)[:, PERM].sub_(mean).div_(std)


def embed(model, x, patch_size, input_res, use_amp, emit):
    tok = forward_tokens(model, x, patch_size, use_amp, input_res).float()
    if emit == "mean":
        return tok.mean(1)
    return (tok - tok.mean(1, keepdim=True)).square().mean(1).sqrt()


# ---------------------------------------------------------------------------
# Reader: pread the kept records of each tar into pinned batch buffers
# ---------------------------------------------------------------------------
class Task:
    __slots__ = ("zone", "stem", "ready", "rows", "keys", "n_quality", "n_ready")

    def __init__(self, root: Path, zone: str, stem: str, max_cloud: float, max_nodata: float):
        self.zone, self.stem = zone, stem
        self.ready = root / "ready" / zone / f"{stem}.u16"
        t = pq.read_table(root / "quality" / zone / f"{stem}.parquet",
                          columns=["projection", "col", "row", "index", "cloud_frac", "nodata_frac", "ready_row"])
        rr = t["ready_row"].to_numpy()
        self.n_quality = len(rr)
        self.n_ready = int((rr >= 0).sum())
        size = self.ready.stat().st_size if self.n_ready else 0
        if size != self.n_ready * REC_BYTES:
            raise ValueError(f"{self.ready}: {size} bytes for {self.n_ready} ready rows")
        keep = kept_mask(t, max_cloud, max_nodata)
        o = np.argsort(rr[keep], kind="stable")                 # file order
        self.rows = rr[keep][o].astype(np.int64)
        self.keys = np.stack([t[c].to_numpy()[keep][o] for c in ("projection", "col", "row", "index")],
                             1).astype(np.int32)


def _runs(rows: np.ndarray):
    """Contiguous runs [(first row, position in rows, length)] of sorted record numbers."""
    if not len(rows):
        return []
    cut = np.flatnonzero(np.diff(rows) != 1) + 1
    starts, ends = np.r_[0, cut], np.r_[cut, len(rows)]
    return [(int(rows[s]), int(s), int(e - s)) for s, e in zip(starts, ends)]


class Batch:
    __slots__ = ("buf", "n", "keys", "tar", "done")

    def __init__(self, buf: int, B: int):
        self.buf, self.n = buf, 0
        self.keys = np.zeros((B, 4), np.int32)
        self.tar = np.full(B, -1, np.int32)
        self.done: List[Tuple[int, int]] = []


class ReadyReader:
    """Threads own whole tars (tasks[tid::n]); a batch may hold the end of one tar and the start of the next.
    A (tar, n kept) record rides on the batch holding a tar's last image, so the consumer knows when it is
    complete."""

    def __init__(self, tasks: List[Task], B: int, n_threads: int, n_buffers: int, pin: bool, stop: threading.Event):
        self.tasks, self.B = tasks, B
        self.bufs = [torch.empty((B, REC_LEN), dtype=torch.int16, pin_memory=pin) for _ in range(n_buffers)]
        self.views = [b.numpy() for b in self.bufs]
        self.free: "queue.Queue[int]" = queue.Queue()
        for i in range(n_buffers):
            self.free.put(i)
        self.out: "queue.Queue" = queue.Queue()
        self.stop = stop
        self.n_threads = max(1, min(n_threads, len(tasks)))
        self.threads = [threading.Thread(target=self._run, args=(i,), daemon=True) for i in range(self.n_threads)]
        for th in self.threads:
            th.start()

    def _get_buf(self) -> Optional[int]:
        while not self.stop.is_set():
            try:
                return self.free.get(timeout=0.2)
            except queue.Empty:
                pass
        return None

    def _run(self, tid: int):
        try:
            cur: Optional[Batch] = None
            for ti in range(tid, len(self.tasks), self.n_threads):
                if self.stop.is_set():
                    break
                t = self.tasks[ti]
                fd = os.open(t.ready, os.O_RDONLY) if len(t.rows) else None
                try:
                    for first, pos, length in _runs(t.rows):
                        while length:
                            if cur is None:
                                b = self._get_buf()
                                if b is None:
                                    return
                                cur = Batch(b, self.B)
                            k = min(length, self.B - cur.n)
                            mv = memoryview(self.views[cur.buf][cur.n:cur.n + k]).cast("B")
                            off, got = first * REC_BYTES, 0
                            while got < k * REC_BYTES:
                                r = os.preadv(fd, [mv[got:]], off + got)
                                if r <= 0:
                                    raise IOError(f"{t.ready}: short read at byte {off + got}")
                                got += r
                            cur.keys[cur.n:cur.n + k] = t.keys[pos:pos + k]
                            cur.tar[cur.n:cur.n + k] = ti
                            cur.n += k
                            first, pos, length = first + k, pos + k, length - k
                            if cur.n == self.B:
                                self.out.put(cur)
                                cur = None
                finally:
                    if fd is not None:
                        os.close(fd)
                if cur is None:
                    b = self._get_buf()
                    if b is None:
                        return
                    cur = Batch(b, self.B)
                cur.done.append((ti, len(t.rows)))
            if cur is not None and (cur.n or cur.done):
                self.out.put(cur)
        except BaseException as ex:  # noqa: BLE001
            self.out.put(ex)
        finally:
            self.out.put(None)


def write_tar(path: Path, keys: np.ndarray, emb: np.ndarray, meta: Dict, column: str) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    values = pa.array(np.ascontiguousarray(emb, dtype=np.float16).reshape(-1), type=pa.float16())
    table = pa.table({
        "projection": pa.array(keys[:, 0].astype(np.int32)),
        "col": pa.array(keys[:, 1].astype(np.int32)),
        "row": pa.array(keys[:, 2].astype(np.int32)),
        "index": pa.array(keys[:, 3].astype(np.int16)),
        column: pa.FixedSizeListArray.from_arrays(values, 768),
    })
    table = table.replace_schema_metadata({b"s2naip_embed": json.dumps(meta).encode()})
    pq.write_table(table, tmp, compression="zstd", compression_level=1, row_group_size=1 << 16)
    os.replace(tmp, path)
    return len(keys)


class _Done:
    def synchronize(self):
        pass

    def query(self):
        return True


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def run(args) -> int:
    rank = args.rank if args.rank >= 0 else int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", 0)))
    world = args.world_size if args.world_size > 0 else int(os.environ.get("WORLD_SIZE",
                                                                           os.environ.get("SLURM_NTASKS", 1)))
    if args.device:
        device = args.device
    elif torch.cuda.is_available():
        local = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", 0)))
        device = f"cuda:{local % torch.cuda.device_count()}"
    else:
        device = "cpu"
    cuda = device.startswith("cuda")
    use_amp = cuda and not args.fp32
    if cuda:
        torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    root, out_dir = Path(args.root), Path(args.out_dir)
    tars = list_tars(root)
    if args.limit_tars:
        tars = tars[: args.limit_tars]
    mine = tars[rank::world]
    out_of = lambda z, s: out_dir / z / f"{s}.parquet"  # noqa: E731
    todo = [(z, s) for z, s in mine if args.overwrite or not out_of(z, s).exists()]
    tasks = []
    for z, s in todo:
        if (root / "quality" / z / f"{s}.parquet").exists():
            try:
                tasks.append(Task(root, z, s, args.max_cloud, args.max_nodata))
            except Exception as ex:  # noqa: BLE001
                print(f"[rank {rank}] SKIP {z}/{s}: {ex!r}", flush=True)
    n_total = sum(len(t_.rows) for t_ in tasks)
    print(f"[rank {rank}/{world}] {device}: {len(mine)} tars, {len(tasks)} to do, {n_total:,} images", flush=True)
    if not tasks:
        return 0

    mean, std = load_norm(args.norm, device)
    model = load_model(args.universat, device, args.compile, args.compile_qkv, args.fast_small_attn)
    meta = {"input_res": args.input_res, "patch_size": args.patch_size, "slot_bands": SLOT_BANDS,
            "max_cloud": args.max_cloud, "max_nodata": args.max_nodata, "emit": args.emit, "amp_bf16": use_amp}
    column = "emb_std" if args.emit == "std" else "embedding"

    B = args.batch_size
    stop = threading.Event()
    reader = ReadyReader(tasks, B, args.read_threads, args.buffers, cuda, stop)
    copy_stream = torch.cuda.Stream() if cuda else None
    inflight: deque = deque()                      # (event, buffer) of host-to-device copies in flight
    writer = ThreadPoolExecutor(max_workers=2)
    futures: List[Future] = []
    expected: Dict[int, int] = {}
    parts: Dict[int, List[Tuple[np.ndarray, np.ndarray]]] = {}
    count: Dict[int, int] = {}

    def release(block: bool = False):
        while inflight and (inflight[0][0].query() or block):
            ev, b = inflight.popleft()
            ev.synchronize()
            reader.free.put(b)
            block = False

    def finish(ti: int):
        chunks = parts.pop(ti, [])
        keys = np.concatenate([c[0] for c in chunks]) if chunks else np.zeros((0, 4), np.int32)
        emb = np.concatenate([c[1] for c in chunks]) if chunks else np.zeros((0, 768), np.float16)
        o = np.lexsort((keys[:, 3], keys[:, 2], keys[:, 1]))
        task = tasks[ti]
        futures.append(writer.submit(write_tar, out_of(task.zone, task.stem), keys[o], emb[o],
                                     dict(meta, tar=f"{task.stem}.tar"), column))

    def drain(entry):
        ev, e_cpu, bt = entry
        ev.synchronize()
        n = bt.n
        if n:
            e = e_cpu.numpy()[:n]
            for ti in np.unique(bt.tar[:n]):
                msk = bt.tar[:n] == ti
                parts.setdefault(int(ti), []).append((bt.keys[:n][msk], e[msk]))
                count[int(ti)] = count.get(int(ti), 0) + int(msk.sum())
        for ti, n_exp in bt.done:
            expected[ti] = n_exp
        for ti in [k for k, v in expected.items() if count.get(k, 0) == v]:
            del expected[ti]
            count.pop(ti, None)
            finish(ti)

    t0 = time.time()
    n_img, bi, finished_threads = 0, 0, 0
    pending: List[tuple] = []
    with torch.inference_mode():
        while finished_threads < reader.n_threads:
            while True:
                release()
                try:
                    bt = reader.out.get(timeout=0.05)
                    break
                except queue.Empty:
                    if inflight and len(inflight) == len(reader.bufs):
                        release(block=True)
            if bt is None:
                finished_threads += 1
                continue
            if isinstance(bt, BaseException):
                stop.set()
                raise bt
            if bt.n:
                if cuda:
                    with torch.cuda.stream(copy_stream):
                        xg = reader.bufs[bt.buf].to(device, non_blocking=True)
                        cev = torch.cuda.Event()
                        cev.record(copy_stream)
                    torch.cuda.current_stream().wait_event(cev)
                    xg.record_stream(torch.cuda.current_stream())
                    inflight.append((cev, bt.buf))
                else:
                    xg = reader.bufs[bt.buf].clone()
                    reader.free.put(bt.buf)
                x = preprocess(xg, mean, std, args.input_res)
                e = embed(model, x, args.patch_size, args.input_res, use_amp, args.emit)
                e_cpu = e.half().to("cpu", non_blocking=True)
                ev = torch.cuda.Event() if cuda else _Done()
                if cuda:
                    ev.record()
            else:
                reader.free.put(bt.buf)
                e_cpu, ev = torch.zeros(0, 768, dtype=torch.float16), _Done()
            pending.append((ev, e_cpu, bt))
            if len(pending) > 1:
                drain(pending.pop(0))
            n_img += bt.n
            bi += 1
            if bi % args.log_every == 0:
                el = time.time() - t0
                print(f"[rank {rank}] {n_img:,}/{n_total:,} images, {n_img / el:,.0f} img/s", flush=True)
        while pending:
            drain(pending.pop(0))
    stop.set()
    n_rows = sum(f.result() for f in futures)
    writer.shutdown()
    print(f"[rank {rank}] done: {n_rows:,} rows in {(time.time() - t0) / 60:.1f} min", flush=True)
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="S2-NAIP root with quality/ and ready/ (s2naip.clean)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--emit", choices=["mean", "std"], default="mean",
                   help="mean: token mean (embedding); std: per-feature token std (emb_std)")
    p.add_argument("--max-cloud", type=float, default=0.05)
    p.add_argument("--max-nodata", type=float, default=0.0)
    p.add_argument("--input-res", type=float, default=20.0, choices=[10.0, 20.0, 40.0], help="metres")
    p.add_argument("--patch-size", type=float, default=160.0, help="metres")
    p.add_argument("--norm", default=NORM, help="UniverSat input statistics")
    p.add_argument("--universat", default=None, help=f"local UniverSat clone (default: torch hub {UNIVERSAT})")
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--read-threads", type=int, default=2)
    p.add_argument("--buffers", type=int, default=6, help="pinned batch buffers")
    p.add_argument("--compile", choices=["max", "max-nocg", "fast", "eager"], default="fast")
    p.add_argument("--compile-qkv", action="store_true")
    p.add_argument("--fast-small-attn", action="store_true")
    p.add_argument("--fp32", action="store_true", help="no bf16 autocast")
    p.add_argument("--limit-tars", type=int, default=0, help="first N tars only (tests)")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--rank", type=int, default=-1)
    p.add_argument("--world-size", type=int, default=0)
    p.add_argument("--device", default=None)
    return p.parse_args(argv)


if __name__ == "__main__":
    sys.exit(run(parse_args()))
