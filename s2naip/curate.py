"""SemDeDup and GeoSelect at S2-NAIP scale (302M images), out of core, in steps that each fit one node.

Recipe (the Major-TOM one):
    pool      every embedded image whose tile is not a validation tile of the training index, in a fixed
              order (tars as s2naip.embed lists them, rows in parquet order); gid = position in it
    k-means   s2naip.kmeans: spherical Lloyd on all pool images, 20 iterations, seed 42,
              K = number of pool tiles / 200 = 96,367 (Major-TOM's N / 200, counted in locations)
    assign    label = argmax cosine to the centroids, dcent = 1 - max cosine
    m_i       max cosine to a more atypical member of the cluster (priority: decreasing dcent)
    G_i       1 - max cosine to a member with a higher L_i
    L_i       1/2 sum_d log(1 + s_d^2 / eps_d^2), s = emb_std, eps_d = exact pool median of s_d
    SemDeDup  the B images with the lowest m_i
    GeoSelect each cluster keeps as many images as SemDeDup keeps there (B_c), the B_c with the highest
              S_i = z(log G_i) + z(L_i), z = robust z-score over the pool (median, IQR / 1.349)
B = round(--frac x N).

Steps (all state in --work; GPU steps use one GPU; --task i --tasks n split the array steps):
    scan       (CPU, array)  keys and pool mask per tar
    merge      (CPU)         inventory (gid offsets), keys_*.npy, meta.json
    (s2naip.kmeans, multi-GPU: centroids.npy)
    assign     (GPU, array)  labels / dcent; cluster-sorted embeddings
    std_hist   (CPU, array)  per-feature histograms of emb_std
    std_eps    (CPU)         eps.npy
    std_score  (CPU, array)  L_i
    pairwise   (GPU, array)  m_i and the max cosine behind G_i, per cluster range
    select     (CPU)         <work>/lists/{semdedup,geoselect}_<tag>.parquet

    python -m s2naip.curate scan --work $W --root $S2NAIP --emb-dir $EMB --std-dir $EMB_STD \\
        --full-index $S2NAIP/train_index/cloud0.05_nodata0 --task 0 --tasks 24
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .common import KEYS, is_val_tile, kept_mask, list_tars, log, read_fsl, save, write_keep_list

D = 768
MAX_FULL_MATRIX = 16_000


# ---------------------------------------------------------------------------------------------
# in-cluster scores (the Major-TOM implementation)
# ---------------------------------------------------------------------------------------------
def cluster_max_prev(x):
    """For each row of a priority-ordered unit fp32 matrix, the max cosine to an earlier row (-inf first)."""
    import torch
    C = x.shape[0]
    if C <= 1:
        return torch.full((C,), float("-inf"), device=x.device)
    idx_j = torch.arange(C, device=x.device).unsqueeze(0)
    if C <= MAX_FULL_MATRIX:
        sim = x @ x.t()
        idx_i = torch.arange(C, device=x.device).unsqueeze(1)
        return sim.masked_fill(idx_i >= idx_j, float("-inf")).max(dim=0).values
    out = torch.full((C,), float("-inf"), device=x.device)
    for start in range(0, C, MAX_FULL_MATRIX):
        end = min(start + MAX_FULL_MATRIX, C)
        sim = x[start:end] @ x.t()
        idx_i = torch.arange(start, end, device=x.device).unsqueeze(1)
        out = torch.maximum(out, sim.masked_fill(idx_i >= idx_j, float("-inf")).max(dim=0).values)
    return out


def max_prev(x, tile: int = 16_384):
    """cluster_max_prev for any cluster size (2-D tiles past what one 16k-row slab allows)."""
    import torch
    C = x.shape[0]
    if C <= 300_000:
        return cluster_max_prev(x)
    out = torch.full((C,), float("-inf"), device=x.device)
    for j0 in range(0, C, tile):
        j1 = min(j0 + tile, C)
        idx_j = torch.arange(j0, j1, device=x.device).unsqueeze(0)
        for i0 in range(0, j1, tile):
            i1 = min(i0 + tile, C)
            sim = x[i0:i1] @ x[j0:j1].t()
            idx_i = torch.arange(i0, i1, device=x.device).unsqueeze(1)
            sim = sim.masked_fill(idx_i >= idx_j, float("-inf"))
            out[j0:j1] = torch.maximum(out[j0:j1], sim.max(0).values)
    return out


def robust_z(x):
    q1, q2, q3 = np.quantile(x, [0.25, 0.5, 0.75])
    return (x - q2) / ((q3 - q1) / 1.349)


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def task_range(n_parts: int, t: int, n: int):
    b = np.linspace(0, n_parts, n + 1).round().astype(int)
    return int(b[t]), int(b[t + 1])


def load_meta(W: Path):
    return json.loads((W / "meta.json").read_text())


def read_part(meta, i: int, column: str = "embedding"):
    base = meta["emb_dir"] if column == "embedding" else meta["std_dir"]
    t = pq.read_table(Path(base) / f"{meta['parts'][i]}.parquet", columns=KEYS + [column])
    proj, col, row = (t[c].to_numpy() for c in ("projection", "col", "row"))
    pool = ~is_val_tile(proj, col, row, meta["val_mod"])
    return read_fsl(t, column)[pool], np.stack([proj[pool], col[pool], row[pool],
                                                t["index"].to_numpy()[pool].astype(np.int32)], 1)


def part_ranges(W: Path, n: int):
    inv = pq.read_table(W / "inventory.parquet").to_pandas()
    return inv, [task_range(len(inv), t, n) for t in range(n)]


def iter_task_parts(meta, W, t, n, column="embedding", threads=8):
    """Yields (g0, values f16, keys) of the parts of task t, in gid order."""
    inv, rng = part_ranges(W, n)
    p0, p1 = rng[t]
    g0s = inv["g0"].to_numpy()
    todo = [i for i in range(p0, p1) if int(inv["n_pool"].iloc[i]) > 0]
    with ThreadPoolExecutor(threads) as ex:
        for i, (e, k) in zip(todo, ex.map(lambda i: read_part(meta, i, column), todo)):
            assert len(e) == int(inv["n_pool"].iloc[i]), (meta["parts"][i], len(e))
            yield int(g0s[i]), e, k


# ---------------------------------------------------------------------------------------------
# scan / merge
# ---------------------------------------------------------------------------------------------
def _scan_tar(job):
    name, root, emb_dir, val_mod, max_cloud, max_nodata = job
    p = Path(emb_dir) / f"{name}.parquet"
    q = Path(root) / "quality" / f"{name}.parquet"
    r = {"name": name, "n_rows": 0, "n_pool": 0, "n_expected": -1, "missing": False}
    if q.exists():
        qt = pq.read_table(q, columns=["ready_row", "cloud_frac", "nodata_frac"])
        r["n_expected"] = int(kept_mask(qt, max_cloud, max_nodata).sum())
    if not p.exists():
        r["missing"] = r["n_expected"] > 0
        return r, None
    t = pq.read_table(p, columns=KEYS)
    proj, col, row, idx = (t[c].to_numpy() for c in KEYS)
    pool = ~is_val_tile(proj, col, row, val_mod)
    r["n_rows"], r["n_pool"] = int(len(t)), int(pool.sum())
    return r, np.stack([proj[pool], col[pool], row[pool], idx[pool].astype(np.int32)], 1).astype(np.int32)


def cmd_scan(args):
    W = Path(args.work)
    (W / "scan").mkdir(parents=True, exist_ok=True)
    t, n = args.task, args.tasks
    tars = [f"{z}/{s}" for z, s in list_tars(args.root)]
    p0, p1 = task_range(len(tars), t, n)
    jobs = [(tars[i], args.root, args.emb_dir, args.val_mod, args.max_cloud, args.max_nodata) for i in range(p0, p1)]
    log(f"scan task {t}/{n}: tars [{p0},{p1}) of {len(tars)}")
    rows, keys = [], []
    with ThreadPoolExecutor(args.threads) as ex:
        for r, kk in ex.map(_scan_tar, jobs):
            rows.append(r)
            if kk is not None:
                keys.append(kk)
    out = W / "scan" / f"part_{t:03d}"
    pq.write_table(pa.Table.from_pylist(rows), f"{out}_inv.parquet")
    save(f"{out}_keys.npy", np.concatenate(keys) if keys else np.zeros((0, 4), np.int32))
    log(f"done: {sum(r['n_pool'] for r in rows):,} pool rows; {sum(r['missing'] for r in rows)} tars not embedded")


def cmd_merge(args):
    W = Path(args.work)
    parts = sorted((W / "scan").glob("part_*_inv.parquet"))
    n = len(parts)
    inv = pa.concat_tables([pq.read_table(p) for p in parts]).to_pandas()
    tars = [f"{z}/{s}" for z, s in list_tars(args.root)]
    assert list(inv["name"]) == tars, "scan parts do not cover the tar list in order"
    miss = inv[inv["missing"]]
    bad = inv[(inv["n_expected"] >= 0) & (inv["n_rows"] != inv["n_expected"]) & ~inv["missing"]]
    log(f"{len(inv)} tars: {int(inv['n_rows'].sum()):,} images, pool {int(inv['n_pool'].sum()):,}; "
        f"not embedded {len(miss)}, row-count mismatches {len(bad)}")
    if (len(miss) or len(bad)) and not args.allow_missing:
        sys.exit("incomplete extraction: rerun s2naip.embed, or pass --allow-missing")
    inv["g0"] = np.concatenate([[0], np.cumsum(inv["n_pool"].to_numpy())[:-1]]).astype(np.int64)
    N = int(inv["n_pool"].sum())
    pq.write_table(pa.Table.from_pandas(inv, preserve_index=False), W / "inventory.parquet")
    keys = np.concatenate([np.load(W / "scan" / f"part_{t:03d}_keys.npy") for t in range(n)])
    assert len(keys) == N
    for j, c in enumerate(KEYS):
        save(W / f"keys_{c}.npy", keys[:, j].astype(np.int16 if c == "index" else np.int32))
    tiles = np.unique(((keys[:, 0].astype(np.int64) - 32600) << 44) | ((keys[:, 1].astype(np.int64) & 0x3FFFFF) << 22)
                      | (keys[:, 2].astype(np.int64) & 0x3FFFFF)).size
    meta = {"N": N, "tiles": int(tiles), "emb_dir": args.emb_dir, "std_dir": args.std_dir, "parts": tars,
            "val_mod": args.val_mod, "max_cloud": args.max_cloud, "max_nodata": args.max_nodata}
    (W / "meta.json").write_text(json.dumps(meta))
    log(f"pool N = {N:,} images on {tiles:,} tiles (training index: {args.pool_size:,})")


# ---------------------------------------------------------------------------------------------
# assign (GPU)
# ---------------------------------------------------------------------------------------------
def cmd_assign(args):
    import torch
    import torch.nn.functional as F
    W = Path(args.work)
    meta = load_meta(W)
    t, n = args.task, args.tasks
    (W / "assign").mkdir(exist_ok=True)
    cent = torch.from_numpy(np.load(W / "centroids.npy")).cuda().float()
    K = cent.shape[0]
    labels, dcent, embs, g_first = [], [], [], None
    t0 = time.time()
    for g0, e, _ in iter_task_parts(meta, W, t, n, threads=args.threads):
        if g_first is None:
            g_first = g0
        for s in range(0, len(e), 100_000):
            x = F.normalize(torch.from_numpy(np.ascontiguousarray(e[s:s + 100_000])).cuda().float(), dim=1)
            v, i = (x @ cent.t()).max(1)
            labels.append(i.int().cpu().numpy())
            dcent.append((1 - v).cpu().numpy())
        embs.append(np.asarray(e))
    lab = np.concatenate(labels)
    dc = np.concatenate(dcent).astype(np.float32)
    emb = np.concatenate(embs) if len(embs) > 1 else embs[0]
    gid = np.arange(g_first, g_first + len(lab), dtype=np.int64)
    o = np.argsort(lab, kind="stable")                 # by cluster, gid ascending inside
    off = np.searchsorted(lab[o], np.arange(K + 1)).astype(np.int64)
    out = W / "assign" / f"task_{t:03d}"
    save(f"{out}_labels.npy", lab)
    save(f"{out}_dcent.npy", dc)
    save(f"{out}_gid0.npy", np.array([g_first, len(lab)], np.int64))
    save(f"{out}_sgid.npy", gid[o].astype(np.int64))
    save(f"{out}_off.npy", off)
    tmp = Path(f"{out}_semb.tmp.npy")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(len(o), D))
    for s in range(0, len(o), 1_000_000):
        mm[s:s + 1_000_000] = emb[o[s:s + 1_000_000]]
    mm.flush()
    del mm
    os.replace(tmp, Path(f"{out}_semb.npy"))
    log(f"assign task {t}/{n}: {len(lab):,} images in {time.time() - t0:.0f}s")


# ---------------------------------------------------------------------------------------------
# local diversity L_i (CPU)
# ---------------------------------------------------------------------------------------------
def cmd_std_hist(args):
    W = Path(args.work)
    meta = load_meta(W)
    t, n = args.task, args.tasks
    (W / "std").mkdir(exist_ok=True)
    hist = np.zeros(D * 65536, np.int64)
    offs = (np.arange(D, dtype=np.int64) * 65536)[None]
    keys_all = {c: np.load(W / f"keys_{c}.npy", mmap_mode="r") for c in KEYS}
    nrow, t0 = 0, time.time()
    for g0, s, k in iter_task_parts(meta, W, t, n, column="emb_std", threads=args.threads):
        for j, c in enumerate(KEYS):           # same images, same order as the embeddings
            if not np.array_equal(k[:, j], np.asarray(keys_all[c][g0:g0 + len(s)]).astype(np.int32)):
                sys.exit(f"emb_std rows differ from the embedding rows at gid {g0} ({c})")
        codes = s.view(np.uint16).astype(np.int64)
        assert (codes < 0x7C00).all(), "negative / non-finite emb_std"
        hist += np.bincount((codes + offs).ravel(), minlength=D * 65536)
        nrow += len(s)
    save(W / "std" / f"hist_{t:03d}.npy", hist.reshape(D, 65536))
    log(f"std_hist task {t}/{n}: {nrow:,} rows in {time.time() - t0:.0f}s")


def cmd_std_eps(args):
    """eps_d = exact pool median of emb_std (as np.median computes it), from the float16 histograms."""
    W = Path(args.work)
    meta = load_meta(W)
    H = sum(np.load(h) for h in sorted((W / "std").glob("hist_*.npy")))
    N = int(H[0].sum())
    assert N == meta["N"], (N, meta["N"])
    c = np.cumsum(H, axis=1)
    lo = np.argmax(c > (N - 1) // 2, axis=1).astype(np.uint16)
    hi = np.argmax(c > N // 2, axis=1).astype(np.uint16)
    a, b = lo.view(np.float16).astype(np.float32), hi.view(np.float16).astype(np.float32)
    save(W / "std" / "eps.npy", ((a + b) / np.float32(2)).astype(np.float32))


def cmd_std_score(args):
    W = Path(args.work)
    meta = load_meta(W)
    t, n = args.task, args.tasks
    eps = np.load(W / "std" / "eps.npy")
    out, g_first = [], None
    for g0, s, _ in iter_task_parts(meta, W, t, n, column="emb_std", threads=args.threads):
        g_first = g0 if g_first is None else g_first
        for a in range(0, len(s), 200_000):
            x = s[a:a + 200_000].astype(np.float32)
            out.append(0.5 * np.log1p((x / eps[None]) ** 2).sum(1))
    save(W / "std" / f"std_cr_{t:03d}.npy", np.concatenate(out).astype(np.float32))
    save(W / "std" / f"std_cr_{t:03d}_g0.npy", np.array([g_first], np.int64))


def global_local_diversity(W: Path, meta):
    fs = sorted((W / "std").glob("std_cr_[0-9][0-9][0-9].npy"))
    parts = sorted([(int(np.load(str(f)[:-4] + "_g0.npy")[0]), np.load(f)) for f in fs], key=lambda x: x[0])
    r = np.concatenate([p[1] for p in parts])
    assert len(r) == meta["N"] and parts[0][0] == 0
    return r


# ---------------------------------------------------------------------------------------------
# pairwise (GPU)
# ---------------------------------------------------------------------------------------------
def cluster_tasks(W: Path, n_assign: int, n: int):
    sizes = sum(np.diff(np.load(W / "assign" / f"task_{t:03d}_off.npy")) for t in range(n_assign))
    cost = sizes.astype(np.float64) ** 2 + sizes
    cut = np.searchsorted(np.cumsum(cost), np.linspace(0, cost.sum(), n + 1)[1:-1])
    return sizes, np.concatenate([[0], cut, [len(sizes)]]).astype(np.int64)


def cmd_pairwise(args):
    import torch
    import torch.nn.functional as F
    W = Path(args.work)
    meta = load_meta(W)
    t, n = args.task, args.tasks
    (W / "pairwise").mkdir(exist_ok=True)
    na = len(sorted((W / "assign").glob("task_*_off.npy")))
    sizes, cuts = cluster_tasks(W, na, n)
    c0, c1 = int(cuts[t]), int(cuts[t + 1])
    dcent = np.concatenate([np.load(W / "assign" / f"task_{a:03d}_dcent.npy") for a in range(na)])
    L = global_local_diversity(W, meta)
    blocks = []
    for a in range(na):
        off = np.load(W / "assign" / f"task_{a:03d}_off.npy")
        semb = np.load(W / "assign" / f"task_{a:03d}_semb.npy", mmap_mode="r")
        sgid = np.load(W / "assign" / f"task_{a:03d}_sgid.npy", mmap_mode="r")
        r0, r1 = int(off[c0]), int(off[c1])
        blocks.append((off[c0:c1 + 1] - r0, np.asarray(sgid[r0:r1]), np.asarray(semb[r0:r1])))
    log(f"pairwise task {t}/{n}: clusters [{c0},{c1}), {int(sizes[c0:c1].sum()):,} images")
    out_g, out_sdd, out_std, t0 = [], [], [], time.time()
    for c in range(c0, c1):
        k = c - c0
        g = np.concatenate([b[1][b[0][k]:b[0][k + 1]] for b in blocks])
        if len(g) == 0:
            continue
        out_g.append(g)
        if len(g) == 1:
            out_sdd.append(np.full(1, -np.inf, np.float32)); out_std.append(np.full(1, -np.inf, np.float32))
            continue
        e = np.concatenate([b[2][b[0][k]:b[0][k + 1]] for b in blocks])
        x = F.normalize(torch.from_numpy(e).cuda().float(), dim=1)
        res = []
        for prio in (dcent[g], L[g]):                  # SemDeDup priority, then local diversity
            o = np.argsort(-prio, kind="stable")
            s = max_prev(x[torch.as_tensor(o, device="cuda")]).cpu().numpy()
            r = np.empty(len(g), np.float32)
            r[o] = s
            res.append(r)
        out_sdd.append(res[0]); out_std.append(res[1])
    o = W / "pairwise" / f"task_{t:03d}"
    save(f"{o}_gid.npy", np.concatenate(out_g) if out_g else np.zeros(0, np.int64))
    save(f"{o}_sdd.npy", np.concatenate(out_sdd) if out_sdd else np.zeros(0, np.float32))
    save(f"{o}_std.npy", np.concatenate(out_std) if out_std else np.zeros(0, np.float32))
    log(f"done in {time.time() - t0:.0f}s")


# ---------------------------------------------------------------------------------------------
# select (CPU)
# ---------------------------------------------------------------------------------------------
def cmd_select(args):
    W = Path(args.work)
    meta = load_meta(W)
    N = meta["N"]
    na = len(sorted((W / "assign").glob("task_*_off.npy")))
    parts = sorted([(int(np.load(W / "assign" / f"task_{a:03d}_gid0.npy")[0]), a) for a in range(na)])
    labels = np.concatenate([np.load(W / "assign" / f"task_{a:03d}_labels.npy") for _, a in parts]).astype(np.int64)
    assert len(labels) == N
    K = int(np.load(W / "centroids.npy", mmap_mode="r").shape[0])
    m = np.full(N, np.nan, np.float32)
    s_std = np.full(N, np.nan, np.float32)
    for f in sorted((W / "pairwise").glob("task_*_gid.npy")):
        g = np.load(f)
        m[g] = np.load(str(f).replace("_gid", "_sdd"))
        s_std[g] = np.load(str(f).replace("_gid", "_std"))
    assert not np.isnan(m).any() and not np.isnan(s_std).any(), "pairwise incomplete"
    L = global_local_diversity(W, meta)
    B = int(round(args.frac * N))
    log(f"N {N:,}, K {K:,}, budget {B:,}")

    # SemDeDup at the budget
    n_heads = int(np.isneginf(m).sum())
    sdd_set = np.zeros(N, bool)
    if B < n_heads:   # fewer slots than clusters: the cluster heads tie at -inf, draw them at random
        tie = np.random.default_rng(args.seed + 1).random(N)
        sdd_set[np.lexsort((tie, m))[:B]] = True
    else:
        sdd_set[np.argsort(m, kind="stable")[:B]] = True
    # GeoSelect: SemDeDup's per-cluster budgets B_c, filled by S_i
    G = 1.0 - s_std.astype(np.float64)
    G[~np.isfinite(G)] = G[np.isfinite(G)].max()       # the most diverse member of each cluster
    G = np.maximum(G, 1e-6)
    quota = np.bincount(labels[sdd_set], minlength=K)
    score = robust_z(np.log(G)) + robust_z(L)
    order = np.lexsort((-score, labels))
    lab = labels[order]
    start = np.searchsorted(lab, lab, side="left")
    geo = np.sort(order[np.arange(N) - start < quota[lab]])
    assert len(geo) == B, len(geo)
    sdd = np.flatnonzero(sdd_set)
    out = W / "lists"
    keys = {c: np.load(W / f"keys_{c}.npy", mmap_mode="r") for c in KEYS}
    for name, sel in (("semdedup", sdd), ("geoselect", geo)):
        fn = out / f"{name}_{args.rows_tag}.parquet"
        write_keep_list(fn, *(np.asarray(keys[c][sel]) for c in KEYS))
        log(f"-> {fn}: {len(sel):,} images")
    rep = {"N": N, "K": K, "budget": B, "n_heads": n_heads, "geoselect_in_semdedup": float(sdd_set[geo].mean())}
    (out / f"report_{args.rows_tag}.json").write_text(json.dumps(rep, indent=1))
    log(json.dumps(rep))


# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["scan", "merge", "assign", "std_hist", "std_eps", "std_score", "pairwise",
                                     "select"])
    ap.add_argument("--work", required=True, help="state directory")
    ap.add_argument("--root", help="S2-NAIP root (scan, merge)")
    ap.add_argument("--emb-dir", help="s2naip.embed output, token means (scan, merge)")
    ap.add_argument("--std-dir", help="s2naip.embed --emit std output (merge)")
    ap.add_argument("--full-index", help="training index of the whole pool (s2naip.index): pool size, filters "
                                         "and validation tiles (scan, merge)")
    ap.add_argument("--task", type=int, default=0)
    ap.add_argument("--tasks", type=int, default=1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42, help="draws among cluster heads when the budget is smaller "
                                                        "than K (select)")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--frac", type=float, default=0.01, help="budget, as a fraction of the pool (select)")
    ap.add_argument("--rows-tag", default="1pct", help="name of the lists (select)")
    args = ap.parse_args()
    if args.step in ("scan", "merge"):
        if not (args.root and args.emb_dir and args.full_index):
            ap.error("scan and merge need --root, --emb-dir and --full-index")
        m = json.loads((Path(args.full_index) / "meta.json").read_text())
        args.pool_size, args.val_mod = m["n_train"], m["val_mod"]
        args.max_cloud, args.max_nodata = m["max_cloud"], m["max_nodata"]
    t0 = time.time()
    globals()[f"cmd_{args.step}"](args)
    log(f"{args.step} done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
