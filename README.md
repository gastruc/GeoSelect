# GeoSelect

### Less Is More: Semantic Curation of Earth Observation Data for Self-Supervised Learning

[Guillaume Astruc](https://gastruc.github.io/), [Nicolas Gonthier](https://ngonthier.github.io/), [Clément Mallet](https://www.umr-lastig.fr/clement-mallet/), [Loïc Landrieu](https://loiclandrieu.com/)

LIGM, ENPC, IP Paris, Univ Gustave Eiffel, CNRS · LASTIG, Univ Gustave Eiffel, IGN, ENSG · IGN · CNES

[![project page](https://img.shields.io/badge/Project-page-1f6fd1)](https://gastruc.github.io/geoselect)
[![arXiv](https://img.shields.io/badge/arXiv-2611.41412-b31b1b.svg)](https://arxiv.org/abs/2611.41412)
[![python](https://img.shields.io/badge/-Python_3.10+-blue?logo=python&logoColor=white)](https://www.python.org/)
[![pytorch](https://img.shields.io/badge/PyTorch_2.1+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![lightning](https://img.shields.io/badge/-Lightning_2.1+-792ee5?logo=pytorchlightning&logoColor=white)](https://lightning.ai/)
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](LICENSE)

**Pretrain on 1% of a global Sentinel-2 archive, and get better representations than with all of it.**

Earth-observation archives are highly redundant: spatial autocorrelation, and vast homogeneous regions
such as oceans, ice sheets, deserts and closed forests. **GeoSelect** is a simple, training-free curation
method. In a single pass over the features of a frozen EO foundation model, it selects a fixed-size subset
that is diverse at two levels: *across* observations (global diversity) and *within* each observation
(local diversity, measured from its patch tokens). On Major-TOM, a ViT-B pretrained on the 1% it keeps
(22k of 2.24M tiles, 0.2 TB of 21 TB) improves GEO-Bench linear probing by **+2.4 points in
classification and +2.2 mIoU in segmentation** over pretraining on the whole archive, and beats every
geographic, metadata-based and semantic curation baseline at the same budget.

<p align="center"><img src="assets/teaser.png" alt="GeoSelect keeps locally diverse, non-redundant observations; at a 1% budget it beats every other curation strategy and the full archive" width="62%"></p>

This repository contains the curation pipeline, the baselines, the pretraining and evaluation code, and
**the GeoSelect subsets of the paper** ([`keeplists/`](keeplists)).

## Released subsets

A keep-list is a parquet of `(grid_cell, timestamp)` keys naming observations of the archive. Train on one
with `dataset.keep_rows_path=<keep-list>` (see [Reproducing the paper](#reproducing-the-paper)).

| Archive | GeoSelect subsets | Paper |
| --- | --- | --- |
| Major-TOM Core-S2L2A ([`keeplists/majortom_s2/`](keeplists/majortom_s2)) | `geoselect_{0.1,1,5,10,25,50}pct` | Tables 1, 3, 5, Fig. 5 |
| Major-TOM Core-S1RTC, curated from S1 ([`keeplists/majortom_s1/`](keeplists/majortom_s1)) | `geoselect_{1,10}pct` | Table 4 |
| Major-TOM Core-S1RTC, curated from S2 | `geoselect_s2_{1,10}pct` | Table 4 |
| AI2-S2-NAIP ([`keeplists/s2naip/`](keeplists/s2naip)) | `geoselect_1pct` (3.0M observations) | Table 6 |

Each Major-TOM directory also holds `local_diversity.parquet`: the candidate pool with the local diversity
L_i of every observation in it. With the public UniverSat embeddings, it is all GeoSelect needs, so the
selection can be rerun at any budget without running the encoder. The baselines are rebuilt by the code in
[`baselines/`](baselines) (see [Curation](#curation)).

## Method

<details open>
<summary><b>Four steps on frozen features</b></summary>

Each observation is embedded once by a frozen EO foundation model (UniverSat) into patch tokens; their
mean is its global embedding f_i. GeoSelect outputs observation identifiers only: the subset can then
pretrain any architecture, with any objective, even on another sensor.

1. **Local diversity.** The dispersion of the patch tokens, a diagonal approximation of the MCR² coding
   rate: L_i = ½ Σ_d log(1 + σ²_{i,d} / ε²_d), where σ_{i,d} is the standard deviation of feature d over
   the tokens of observation i and ε_d its median over the archive. Uniform water, sand or closed canopy
   give near-constant tokens; fields, rivers, coastlines and relief give varied ones.
2. **Global diversity.** k-means on f_i (K = N/200). Within a cluster, each observation is compared with the
   more locally diverse ones: G_i = 1 − max cos(f_i, f_j) over j in the same cluster with L_j > L_i. Of two
   near-duplicates, the less locally diverse one gets a small G_i.
3. **Budget allocation.** SemDeDup's redundancy m_i (closest earlier observation, centroid ordering) and
   one global threshold τ_B such that exactly B observations satisfy m_i ≤ τ_B; each cluster's budget B_c
   is its count of such observations. Clusters of near-duplicates (open sea, ice sheets, sand seas) get a
   single slot for hundreds of tiles.
4. **Selection.** Each cluster keeps its B_c observations with the highest
   S_i = log G_i / IQR(log G) + L_i / IQR(L).

No training, no labels, no reference data. On Major-TOM, clustering and selection take under a minute on
one GPU; the one-time cost is the UniverSat pass for the patch-token statistics (about 65 A100 GPU-hours
at 20 m).
</details>

## Results

GEO-Bench linear probing of a ViT-B pretrained with MAE on each 1% subset of Major-TOM, every run with
the same 180k optimizer steps of 256 crops. First row: pretraining on the full archive; other rows:
difference with it (mean over 5 classification and 5 segmentation tasks).

| Curation | Kept | Classification | Segmentation |
| --- | --- | --- | --- |
| *Full archive* | 100% | 62.9 | 50.2 |
| *Official subset (Core-S2L2A-249k)* | 11% | −1.0 | −0.5 |
| Uniform | 1% | −0.9 | −2.2 |
| Europe | 1% | −0.4 | +0.8 |
| Urban, top-% | 1% | −0.5 | +2.0 |
| Land cover, stratified | 1% | +1.1 | +1.2 |
| Climate, stratified | 1% | +1.0 | +1.6 |
| Soil, stratified | 1% | −0.1 | +0.5 |
| Hierarchical k-means (UniverSat) | 1% | +0.5 | +0.4 |
| pHash + Hierarchical k-means (UniverSat) | 1% | +0.7 | +0.4 |
| SemDeDup (DINOv2) | 1% | +0.3 | −0.8 |
| SemDeDup (UniverSat) | 1% | +1.0 | +1.5 |
| **GeoSelect** | 1% | **+2.4** | **+2.2** |

<p align="center"><img src="assets/budgets.png" alt="Mean GEO-Bench classification and segmentation as a function of the share of Major-TOM kept" width="70%"></p>

GeoSelect beats full-archive pretraining from 0.1% to 25% of the archive, with the largest gain at 1%.

<details>
<summary><b>Other SSL objectives, Sentinel-1, ablations, S2-NAIP</b></summary>

**DINOv2 and LeJEPA** (ViT-B, same subsets; classification / segmentation):

| Curation | Kept | DINOv2 | LeJEPA |
| --- | --- | --- | --- |
| *Full archive* | 100% | 63.8 / 48.6 | 63.3 / 48.4 |
| Urban, top-% | 10% | +3.5 / +3.2 | +2.4 / +1.8 |
| SemDeDup (UniverSat) | 10% | +1.9 / +2.2 | +1.2 / +1.4 |
| **GeoSelect** | 10% | **+3.8 / +3.4** | **+4.0 / +2.6** |
| Urban, top-% | 1% | +3.4 / +3.4 | +2.9 / +2.2 |
| SemDeDup (UniverSat) | 1% | +2.1 / +1.7 | +1.8 / +1.2 |
| **GeoSelect** | 1% | +3.4 / +3.1 | **+3.4 / +2.6** |

**Sentinel-1** (MAE on Core-S1RTC; reBEN-S1 µF1 with a linear probe and with k-NN, Sen1Floods11 mIoU):

| Curated from | Kept | reBEN-S1 linear | reBEN-S1 k-NN | Sen1Floods11 |
| --- | --- | --- | --- | --- |
| *Full archive* | 100% | 59.6 | 54.0 | 79.0 |
| Sentinel-1 | 10% | 60.8 | 56.6 | 79.1 |
| Sentinel-2 | 10% | 61.4 | 54.8 | 79.1 |
| Sentinel-1 | 1% | 61.2 | 56.3 | 79.0 |
| Sentinel-2 | 1% | 60.3 | 53.5 | 79.1 |

**Combining global and local diversity** (MAE, 1%, gain over the full archive):

| Selection | Local filter | Within-cluster ranking | Cls. | Seg. |
| --- | --- | --- | --- | --- |
| SemDeDup | none | lowest m_i | +1.0 | +1.5 |
| SemDeDup | top 50% by L_i | lowest m_i | +2.1 | +2.0 |
| Local ranking | none | highest L_i | +2.0 | +2.3 |
| GeoSelect | tie breaker in G_i | highest S_i | +2.4 | +2.2 |

**AI2-S2-NAIP** (one country, 16 to 32 dates per place, 302M observations after cleaning; MAE, 1% = 3.0M
observations, more than all of Major-TOM):

| Curation | Kept | Classification | Segmentation | k-NN |
| --- | --- | --- | --- | --- |
| *Full archive* | 100% | 69.0 | 51.1 | 61.9 |
| Random | 1% | −0.2 | −0.7 | +0.2 |
| Urban, top-% | 1% | +0.1 | −2.6 | +1.1 |
| SemDeDup (UniverSat) | 1% | +0.4 | −1.0 | +0.5 |
| **GeoSelect** | 1% | −0.1 | **+0.2** | **+1.4** |
</details>

### What GeoSelect keeps

<p align="center"><img src="assets/maps_1pct.png" alt="Tiles kept at a 1% budget by random sampling, by built-up fraction and by GeoSelect" width="100%"></p>

GeoSelect stays broadly distributed over land and favours coastlines, river networks and relief. It
discards open sea and strongly downsamples ice caps (to 13% of their archive share) and tropical rainforest
(to 33%), whose tiles have low local diversity. It is not a metadata heuristic in disguise: its keep/discard
decisions are only weakly associated with climate, soil, land cover, built-up fraction or Europe (at most
0.10), and its gains span Europe, Asia, Africa and North America. The near-duplicates it removes are rarely
neighbours (median distance 1,500 km), so spatial thinning would not remove them.

## Installation

```bash
conda env create -f environment.yaml && conda activate geoselect     # or: pip install -r requirements.txt
```

The UniverSat encoder, needed only to compute patch-token statistics (`geoselect.extract`, `s2naip.embed`),
is loaded with torch hub from `gastruc/UniverSat`; `--universat DIR` uses a local clone instead.

## Reproducing the paper

Every step is a Python entry point with `--help`. Data live under `data/` (or pass `paths.data_dir=...`):

| Directory | Content |
| --- | --- |
| `data/MajorTOM-S2/` | the `images/part_*.parquet` shards of [Major-TOM/Core-S2L2A](https://huggingface.co/datasets/Major-TOM/Core-S2L2A) (4,492), directly in the directory |
| `data/MajorTOM-S1/` | the same for [Major-TOM/Core-S1RTC](https://huggingface.co/datasets/Major-TOM/Core-S1RTC) (2,930 shards) |
| `data/MajorTOM-S2-249k/` | the same for [Major-TOM/Core-S2L2A-249k](https://huggingface.co/datasets/Major-TOM/Core-S2L2A-249k), the official subset |
| `data/GeoBench/` | `classification_v1.0/` and `segmentation_v1.0/` of [GEO-Bench](https://github.com/ServiceNow/geo-bench) |
| `data/V2/` | [reBEN](https://bigearth.net) (BigEarthNet v2.0): `BigEarthNet-S1/` and `metadata.parquet` |
| `data/PangeaBench/Sen1Floods11/` | [Sen1Floods11](https://github.com/cloudtostreet/Sen1Floods11), in the PANGAEA-bench layout (`v1.1/`) |
| `data/S2NAIP/` | built by the [S2-NAIP pipeline](#s2-naip) |

Curation also reads the global embeddings released by Major-TOM:
[Core-S2L2A-UniverSat](https://huggingface.co/datasets/Major-TOM/Core-S2L2A-UniverSat),
[Core-S1RTC-UniverSat](https://huggingface.co/datasets/Major-TOM/Core-S1RTC-UniverSat) and, for the DINOv2
baseline, [Core-S2RGB-DINOv2](https://huggingface.co/datasets/Major-TOM/Core-S2RGB-DINOv2). The normalisation
statistics and the train / validation / test split of every run are in `src/data/norms/` and `src/data/splits/`.

### Curation

**GeoSelect on Major-TOM**, from the released pools (writes `OUT/geoselect_<budget>.parquet`):

```bash
python -m geoselect --embeddings $EMB/Core-S2L2A-UniverSat --local_diversity keeplists/majortom_s2/local_diversity.parquet \
    --out $OUT/s2 --fractions 0.001,0.01,0.05,0.1,0.25,0.5
python -m geoselect --embeddings $EMB/Core-S1RTC-UniverSat --local_diversity keeplists/majortom_s1/local_diversity.parquet \
    --out $OUT/s1 --fractions 0.01,0.1 --archive_size 1458500
# Table 5 ablations: SemDeDup on the top 50% by L_i, Local ranking, and top L_i alone (Table S1)
python -m geoselect --embeddings $EMB/Core-S2L2A-UniverSat --local_diversity keeplists/majortom_s2/local_diversity.parquet \
    --out $OUT/s2 --fractions 0.01 --variants local_filter,local_ranking,local_only
# Sentinel-1 subsets curated from Sentinel-2 (Table 4), drawn to 10% / 1% of the S1 training split
python -m geoselect.transfer --keeplist keeplists/majortom_s2/geoselect_10pct.parquet --fraction 0.1 \
    --s1_images data/MajorTOM-S1 --s1_metadata $CORE_S1RTC/metadata.parquet --out $OUT/s1/geoselect_s2_10pct.parquet
```

These commands reproduce the released lists bit for bit on the same hardware: k-means runs in fp16, so the
clustering depends on the GPU and the PyTorch version. The released lists were built on an H100 with PyTorch
2.10, except the Sentinel-2 10% list (A100, PyTorch 2.7). On other hardware the subsets differ as they would
with another seed.

**Local diversity from scratch.** The pools were computed as follows: tiles whose footprint contains land (by
ESA WorldCover), then UniverSat at 20 m (240 m patches, 44 × 44 tokens), then the pool filter (first
occurrence of each key, at most 1% missing pixels and, for Sentinel-2, 5% cloud) and L_i. The extraction is
the one-time cost of GeoSelect: about 65 A100 GPU-hours for Core-S2L2A.

```bash
python -m baselines.rasters --source worldcover --out_dir data/rasters
python -m geoselect.pool --cells data/MajorTOM-S2 --worldcover data/rasters/worldcover_100m.tif --out $OUT/land_pool.parquet
python -m geoselect.extract --sensor s2 --images data/MajorTOM-S2 --norm src/data/norms/majortom \
    --out $OUT/stats_s2 --keep $OUT/land_pool.parquet          # --rank / --world_size to split over GPUs
python -m geoselect.local_diversity --stats $OUT/stats_s2 --out $OUT/local_diversity_s2.parquet
# Sentinel-1: --sensor s1 --images data/MajorTOM-S1, same land pool
```

**Baselines** (Table 1, Fig. 5). Inputs: the rasters of `python -m baselines.rasters --source all --out_dir
data/rasters --koppen_zip koppen_geiger_tif.zip` ([Köppen-Geiger 1 km](https://doi.org/10.1038/s41597-023-02549-6),
[SoilGrids](https://soilgrids.org), [ESA WorldCover](https://esa-worldcover.org)), and the Major-TOM grid
`MT_grid_10km_global.parquet` ([Major-TOM/Spatial-Reference-Grid](https://huggingface.co/datasets/Major-TOM/Spatial-Reference-Grid)).
A list depends on the random draws made before it in the same command, so these are the exact commands of the paper:

```bash
R=data/rasters; M="--tiles data/MajorTOM-S2 --coords $GRID/MT_grid_10km_global.parquet"
python -m baselines.metadata $M --out $OUT/uniform --methods uniform --fractions 0.001,0.01,0.05,0.25,0.5
python -m baselines.metadata $M --out $OUT/uniform10 --methods uniform --strategies balanced,proportional \
    --fractions 0.001,0.01,0.05,0.1,0.25,0.5,0.75                                   # Uniform 10%
python -m baselines.metadata $M --out $OUT/urban --methods urban --fractions 0.001,0.01,0.05,0.1,0.25,0.5 \
    --landcover_raster $R/worldcover_100m.tif
python -m baselines.metadata $M --out $OUT/strata --methods europe,landcover,climate,soil --strategies balanced,proportional \
    --fractions 0.01,0.1 --climate_raster $R/koppen_1991_2020_1km.tif --landcover_raster $R/worldcover_100m.tif \
    --soil_raster $R/soilgrids_wrb_1000m.tif                                        # Table 1 uses the balanced lists
python -m baselines.semdedup --embeddings $EMB/Core-S2L2A-UniverSat --out $OUT/sdd_universat --fractions 0.01,0.1
python -m baselines.semdedup --embeddings $EMB/Core-S2RGB-DINOv2/embeddings --out $OUT/sdd_dinov2 --fractions 0.01,0.1 \
    --device cpu --precision fp16
python -m baselines.hierarchical_kmeans --embeddings $EMB/Core-S2L2A-UniverSat --out $OUT/hkm --fractions 0.01,0.1
python -m baselines.hierarchical_kmeans --embeddings $EMB/Core-S2L2A-UniverSat --out $OUT/phash_hkm \
    --images data/MajorTOM-S2 --fractions 0.01,0.1                                  # pHash first
```

These rebuild the paper's Uniform, Europe, Land cover, Climate, Soil and DINOv2 SemDeDup lists exactly, and
its Urban lists exactly except at 10% (J = 0.998, built from an earlier WorldCover download). The baselines
on UniverSat embeddings (SemDeDup, Hierarchical k-means, pHash + Hierarchical k-means) were run on GPUs whose
k-means summation order varies between runs, so their lists are not reproduced bit for bit; they now use
deterministic kernels. Budgets are fractions of the 2,245,886 image rows (metadata baselines) or of the
2,238,687 distinct tiles (feature baselines).

### S2-NAIP

The AI2-S2-NAIP experiment (Table 6, App. D) curates 302M Sentinel-2 images out of core. Plan for about
25 TB of downloads, 17 TB of cleaned records, 1,000 CPU core-hours of cleaning, 30 H100 GPU-hours of
embedding and about 6 GPU-hours of k-means (K = 96,367, 20 Lloyd iterations on all images).

```bash
python -m s2naip.download --dest $S2NAIP                                         # Sentinel-2 part of allenai/s2-naip
python -m s2naip.clean meta --root $S2NAIP
python -m s2naip.clean pixels --root $S2NAIP [--task-id i --num-tasks n]         # one image per datatake, offset, clouds
python -m s2naip.index --root $S2NAIP --out $S2NAIP/train_index/cloud0.05_nodata0  # the full archive
python -m s2naip.embed --root $S2NAIP --out-dir $EMB                             # token mean
python -m s2naip.embed --root $S2NAIP --out-dir $EMB_STD --emit std              # token std
A="--root $S2NAIP --emb-dir $EMB --std-dir $EMB_STD --full-index $S2NAIP/train_index/cloud0.05_nodata0"
python -m s2naip.curate scan --work $W $A [--task i --tasks n]
python -m s2naip.curate merge --work $W $A
torchrun --nproc_per_node 4 -m s2naip.kmeans --work $W
for step in assign std_hist std_eps std_score pairwise select; do
    python -m s2naip.curate $step --work $W                                       # array steps take --task i --tasks n
done                                                                              # -> $W/lists/{geoselect,semdedup}_1pct.parquet
python -m s2naip.baselines random --work $W
python -m s2naip.baselines urban --work $W --raster data/rasters/worldcover_100m.tif
# training index of a keep-list
python -m s2naip.index --root $S2NAIP --out $S2NAIP/train_index/geoselect_1pct \
    --keep-list keeplists/s2naip/geoselect_1pct.parquet --norm $S2NAIP/train_index/cloud0.05_nodata0/norm.json
```

The released list rebuilds exactly the paper's training index. A new k-means run gives another clustering,
and hence other lists.

### Pretraining

Every subset is pretrained with the same recipe and the same number of steps: an epoch is 2,000 optimizer
steps whatever the subset size. The paper used one node of 4 GPUs (`trainer.devices=4`); the global batch
size is fixed by the recipe.

| Paper | Command | Checkpoint |
| --- | --- | --- |
| Tables 1, 5, Fig. 5 | `python src/train.py exp=MajorTOM_MAE dataset.keep_rows_path=<keep-list>` (no keep-list: full archive) | `epoch_089.ckpt` |
| Official subset | `python src/train.py exp=MajorTOM_249k_MAE` | `epoch_089.ckpt` |
| Table 3 (DINOv2) | `python src/train.py exp=MajorTOM_DINOv2 dataset.keep_rows_path=<keep-list>` | `epoch_099.ckpt` |
| Table 3 (LeJEPA) | `python src/train.py exp=MajorTOM_LeJEPA dataset.keep_rows_path=<keep-list>` | `epoch_099.ckpt` |
| Table 4 | `python src/train.py exp=MajorTOM_S1_MAE dataset.keep_rows_path=keeplists/majortom_s1/<keep-list>` | `epoch_199.ckpt` |
| Table 6 | `python src/train.py exp=S2NAIP_MAE dataset.index_dir=$S2NAIP/train_index/<index>` | `epoch_089.ckpt` |

Checkpoints are written to `logs/<run>/checkpoints/periodic/`, where the run name joins the dataset, the
objective and the keep-list.

### Evaluation

Linear probing (and k-NN for classification) of a frozen checkpoint, with the paper's settings as defaults:

```bash
python src/LP_eval.py -m ckpt_path=$CKPT dataset/geobench_dataset=m-bigearthnet,m-so2sat,m-forestnet,m-eurosat,m-pv4ger,\
m-cashew-plant,m-chesapeake,m-SA-crop-type,m-NeonTree,m-pv4ger-seg
python src/LP_eval.py -m ckpt_path=$CKPT dataset=BigEarthNetS1,Sen1floods11          # Sentinel-1 models
```

Each run sweeps the probe learning rate and weight decay (and the pooling: mean or max patch token for MAE;
mean token, register token or both for DINOv2 and LeJEPA), keeps the best configuration on validation, and
writes `results/<run>/LP_eval/<dataset>_<run>_e<epoch>.json`. The paper reports `best_LP` (test accuracy,
µF1 for BigEarthNet and reBEN-S1, mIoU for segmentation) and `best_knn`; classification and segmentation
means are over the five tasks of each group. Add `torchrun --standalone --nproc_per_node=N` for several GPUs.

## Repository layout

```
geoselect/     GeoSelect: token statistics, local diversity, land pool, selection, S2 -> S1 transfer
baselines/     geographic, metadata, SemDeDup and hierarchical k-means baselines
s2naip/        AI2-S2-NAIP: download, cleaning, embedding, curation, training index
src/           pretraining (train.py), evaluation (LP_eval.py), data loaders, models
configs/       Hydra configs; exp/ holds one config per pretraining recipe
keeplists/     every subset of the paper, and the candidate pools with their local diversity
```

## Citation

```bibtex
@article{astruc2026geoselect,
  title   = {Less Is More: Semantic Curation of Earth Observation Data
             for Self-Supervised Learning},
  author  = {Astruc, Guillaume and Gonthier, Nicolas and Mallet, Clement
             and Landrieu, Loic},
  journal = {arXiv preprint arXiv:2611.41412},
  year    = {2026}
}
```

## Acknowledgements

[Major-TOM](https://huggingface.co/Major-TOM) for the archives and their embedding releases,
[UniverSat](https://arxiv.org/abs/2606.23503) for the curation features,
[AI2-S2-NAIP](https://huggingface.co/datasets/allenai/s2-naip),
[GEO-Bench](https://github.com/ServiceNow/geo-bench) for evaluation,
[SemDeDup](https://arxiv.org/abs/2303.09540) and [Vo et al. (2024)](https://arxiv.org/abs/2405.15613)
for the selection methods we build on, and the
[Lightning-Hydra template](https://github.com/ashleve/lightning-hydra-template).
