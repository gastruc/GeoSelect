"""Curation of AI2-S2-NAIP (supplementary Sec. D): 302M single-date Sentinel-2 images of the contiguous US.

Pipeline (each step is ``python -m s2naip.<step> --help``):
    download     the Sentinel-2 part of allenai/s2-naip (25 TB of tars)
    clean        one image per datatake, radiometric offset removed, cloud fraction, GPU-ready records
    index        training index (full pool, or one keep-list), read by src/data/S2NAIPReady.py
    embed        UniverSat token mean and token std of every pool image (20 m, 4 x 4 tokens of 160 m)
    curate       SemDeDup and GeoSelect, out of core
    kmeans       k-means on all 302M images (the clustering of SemDeDup and GeoSelect)
    baselines    Random and Urban

The GeoSelect 1% partition of the paper is keeplists/s2naip/geoselect_1pct.parquet.
"""
