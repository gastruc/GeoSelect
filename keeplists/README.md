# GeoSelect keep-lists

The subsets selected by GeoSelect in the paper. Each file is a keep-list: a parquet table that names, by
their keys, the observations of an archive to keep. It holds no imagery; download the archive itself
from its original source.

```
majortom_s2/   Major-TOM Core-S2L2A
    geoselect_{0.1,1,5,10,25,50}pct.parquet   GeoSelect subsets at 0.1% to 50% of the archive
    local_diversity.parquet                   candidate pool and its local diversity L_i
majortom_s1/   Major-TOM Core-S1RTC
    geoselect_{1,10}pct.parquet               curated from Sentinel-1 embeddings
    geoselect_s2_{1,10}pct.parquet            curated from Sentinel-2, carried over by grid cell
    local_diversity.parquet                   candidate pool and its local diversity L_i
s2naip/        AI2-S2-NAIP
    geoselect_1pct.parquet                    1% subset (3.0M images)
    norm.json                                 per-band mean / std used by every S2-NAIP run of the paper
```

## Columns

| Files | Columns | Meaning |
| --- | --- | --- |
| `majortom_*/geoselect_*.parquet` | `grid_cell`, `timestamp` (strings) | Major-TOM grid cell (e.g. `0U_416R`) and acquisition time as written in the product id (`20220113T074301`) |
| `majortom_*/local_diversity.parquet` | `grid_cell`, `timestamp`, `local_diversity` | one row per candidate (land, nodata ≤ 1%, cloud ≤ 5% for S2) and its L_i |
| `s2naip/geoselect_1pct.parquet` | `projection`, `col`, `row`, `index` (integers) | AI2-S2-NAIP identifiers: UTM EPSG code, tile column and row, position of the image in the tile's Sentinel-2 stack |

## Budgets

A percentage is a fraction of the whole archive, not of the candidate pool: 2,245,884 observations for
Core-S2L2A and 1,458,500 for Core-S1RTC. The `geoselect_s2_*` lists are drawn to the same fraction of the
Sentinel-1 training split, so they are slightly smaller than the lists curated from Sentinel-1.

## Use

Train on a subset with the loader of this repository:

```bash
python src/train.py exp=MajorTOM_MAE dataset.keep_rows_path=keeplists/majortom_s2/geoselect_1pct.parquet
python src/train.py exp=MajorTOM_S1_MAE dataset.keep_rows_path=keeplists/majortom_s1/geoselect_1pct.parquet
```

With another pipeline, join a keep-list with the archive's metadata on its key columns. S2-NAIP lists
go through a training index first (`python -m s2naip.index ... --keep-list keeplists/s2naip/geoselect_1pct.parquet --norm keeplists/s2naip/norm.json`).

A `local_diversity.parquet` file, together with the public UniverSat embeddings, is all `python -m geoselect`
needs to select a subset at any other budget. Keep its row order: k-means draws its initial centroids by
position. The [main README](../README.md#reproducing-the-paper) gives every command.
