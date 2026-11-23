"""BigEarthNet-S1 (reBEN / BigEarthNet v2): 19-class multi-label classification of 120x120 px S1 patches.

Expected layout under ``path``:

    BigEarthNet-S1/<scene>/<patch>/<patch>_{VV,VH}.tif    (a flat <patch>/ layout also works)
    metadata.parquet

v2 metadata is S2-centric: the S1 patch name is in ``s1_name``, which is used when
present. The patches are sigma0 in dB; the third channel is derived as in
``MajorTOMS1Dataset``.
"""

import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset

from .MajorTOM import OUTPUT_UNITS_DEFAULT, S1_UNITS, s1_convert_units, s1_ratio_channel
from .utils import NORM_FILENAME_FMT, apply_norm, load_norm

# the 19-class nomenclature; index = position in the multi-hot target
BEN19_CLASSES: List[str] = [
    "Urban fabric",
    "Industrial or commercial units",
    "Arable land",
    "Permanent crops",
    "Pastures",
    "Complex cultivation patterns",
    "Land principally occupied by agriculture, with significant areas of natural vegetation",
    "Agro-forestry areas",
    "Broad-leaved forest",
    "Coniferous forest",
    "Mixed forest",
    "Natural grassland and sparsely vegetated areas",
    "Moors, heathland and sclerophyllous vegetation",
    "Transitional woodland, shrub",
    "Beaches, dunes, sands",
    "Inland wetlands",
    "Coastal wetlands",
    "Inland waters",
    "Marine waters",
]
CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(BEN19_CLASSES)}

S1_POLARISATIONS: List[str] = ["VV", "VH"]


def collate_fn(batch):
    keys = list(batch[0].keys())
    output = {}
    if 'name' in keys:
        output['name'] = [x['name'] for x in batch]
        keys.remove('name')
    for key in keys:
        output[key] = torch.stack([x[key] for x in batch])
    return output


class BigEarthNetS1(Dataset):
    def __init__(
        self,
        path,
        modalities,
        transform,
        split: str = "train",
        max_samples: Optional[int] = None,
        norm_path=None,
        num_classes: int = 19,
        patch_dir: str = "BigEarthNet-S1",
        metadata_path: Optional[str] = None,
        split_column: str = "split",
        label_column: str = "labels",
        patch_id_column: Optional[str] = None,
        s1_source_units: str = "db",
        s1_output_units: str = OUTPUT_UNITS_DEFAULT,
        norm_filename_fmt: str = NORM_FILENAME_FMT,
    ):
        """
        Args:
            max_samples: keep at most this many samples, evenly spaced over the split
                (the metadata is ordered by tile, so a prefix would be one region).
            patch_id_column: column holding the S1 patch name; None = ``s1_name`` if present, else ``patch_id``.
            s1_source_units / s1_output_units: radiometry on disk / emitted; the latter must
                match the encoder's pretraining (MajorTOMS1Dataset.output_units).
        """
        self.path = path
        self.modalities = modalities
        self.transform = transform
        self.split = split
        self.num_classes = num_classes
        self.patch_dir = patch_dir

        self.s1_source_units = str(s1_source_units).lower()
        self.s1_output_units = str(s1_output_units).lower()
        for name, val in (("s1_source_units", self.s1_source_units),
                          ("s1_output_units", self.s1_output_units)):
            assert val in S1_UNITS, f"{name} must be one of {S1_UNITS}, got {val!r}"

        self.split_mapping = {"train": "train", "val": "validation", "test": "test"}

        meta_path = metadata_path or os.path.join(self.path, "metadata.parquet")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"BigEarthNet metadata not found at {meta_path}. Pass metadata_path "
                f"explicitly if your release stores it elsewhere."
            )
        meta = (
            pd.read_parquet(meta_path) if meta_path.endswith(".parquet")
            else pd.read_csv(meta_path)
        )

        if patch_id_column is None:
            patch_id_column = "s1_name" if "s1_name" in meta.columns else "patch_id"
        if patch_id_column not in meta.columns:
            raise KeyError(
                f"Patch-id column {patch_id_column!r} not in {meta_path}. "
                f"Columns: {list(meta.columns)}"
            )
        self.patch_id_column = patch_id_column

        wanted = self.split_mapping[self.split]
        mask = meta[split_column].isin({wanted, self.split})
        meta = meta[mask].reset_index(drop=True)
        if len(meta) == 0:
            raise ValueError(
                f"No rows for split '{self.split}' (looked for "
                f"{{{wanted!r}, {self.split!r}}}) in {split_column!r} of {meta_path}. "
                f"Values present: {sorted(set(meta[split_column].unique()))[:10]}"
            )

        n_keep = len(meta)
        if max_samples is not None:
            n_keep = min(n_keep, max(1, int(max_samples)))
        if n_keep < len(meta):
            idx = np.linspace(0, len(meta) - 1, n_keep).astype(np.int64)
            meta = meta.iloc[idx].reset_index(drop=True)

        self.patch_ids: List[str] = meta[patch_id_column].astype(str).tolist()
        self.labels: List[List[str]] = [
            list(v) if isinstance(v, (list, np.ndarray)) else json.loads(v)
            for v in meta[label_column].tolist()
        ]

        self.norm = load_norm(norm_path, self.modalities, self,
                              filename_fmt=norm_filename_fmt)

        self.collate_fn = collate_fn

    def __len__(self) -> int:
        return len(self.patch_ids)

    def _patch_dir_path(self, patch_id: str) -> str:
        """<patch_dir>/<scene>/<patch> (scene = patch name minus <tile>_<row>_<col>), or <patch_dir>/<patch>."""
        root = os.path.join(self.path, self.patch_dir)
        scene = patch_id.rsplit("_", 3)[0]
        nested = os.path.join(root, scene, patch_id)
        if os.path.isdir(nested):
            return nested
        flat = os.path.join(root, patch_id)
        if os.path.isdir(flat):
            return flat
        raise FileNotFoundError(
            f"Patch {patch_id!r} not found under {root} as either "
            f"{os.path.join(scene, patch_id)} (v2, scene-nested) or {patch_id} (flat)."
        )

    def _read_polarisation(self, patch_id: str, pol: str) -> torch.Tensor:
        tif = os.path.join(self._patch_dir_path(patch_id), f"{patch_id}_{pol}.tif")
        with rasterio.open(tif) as src:
            arr = src.read(1)
        # nodata is NaN at scene edges
        return torch.from_numpy(np.nan_to_num(arr)).float()

    def _multi_hot(self, labels: List[str]) -> torch.Tensor:
        target = torch.zeros(self.num_classes, dtype=torch.float32)
        for name in labels:
            idx = CLASS_TO_IDX.get(name)
            if idx is not None and idx < self.num_classes:
                target[idx] = 1.0
        return target

    def __getitem__(self, index):
        patch_id = self.patch_ids[index]

        bands = [self._read_polarisation(patch_id, p) for p in S1_POLARISATIONS]
        vv, vh = s1_convert_units(bands, self.s1_source_units, self.s1_output_units)
        ratio_band = s1_ratio_channel(vv, vh, self.s1_output_units)
        s1_image = torch.stack((vv, vh, ratio_band), dim=0)

        output = {
            "name": patch_id,
            "s1": s1_image.unsqueeze(0),        # leading time axis, as Sen1Floods11
            "label": self._multi_hot(self.labels[index]),
        }

        output = apply_norm(self.norm, output)

        return self.transform(output)
