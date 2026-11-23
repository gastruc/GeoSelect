"""Curation baselines of the paper (Sec. 4.2).

    python -m baselines.metadata             Uniform, Europe, Urban (geographic priors),
                                             Climate, Land cover, Soil (metadata stratification)
    python -m baselines.semdedup             budget-controlled SemDeDup on UniverSat or DINOv2 embeddings
    python -m baselines.hierarchical_kmeans  Hierarchical k-means, optionally after pHash
    python -m baselines.rasters              download the Köppen / SoilGrids / WorldCover rasters

All baselines write keep-lists in the same format as GeoSelect.
"""
