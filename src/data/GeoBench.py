"""GEO-Bench datasets as seen by an S2 encoder: S2 in the 12-band ALL_BANDS layout, missing bands zero-filled."""

import ast
import io
import json
import os
import pickle
from typing import Dict, List

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .utils import apply_norm, load_norm

BAND_INFO: Dict[str, Dict] = {
    "B01": {"desc": "Coastal aerosol",        "wavelength_nm": 442.7,  "resolution_m": 60},
    "B02": {"desc": "Blue",                   "wavelength_nm": 492.4,  "resolution_m": 10},
    "B03": {"desc": "Green",                  "wavelength_nm": 559.8,  "resolution_m": 10},
    "B04": {"desc": "Red",                    "wavelength_nm": 664.6,  "resolution_m": 10},
    "B05": {"desc": "Vegetation red edge 1",  "wavelength_nm": 704.1,  "resolution_m": 20},
    "B06": {"desc": "Vegetation red edge 2",  "wavelength_nm": 740.5,  "resolution_m": 20},
    "B07": {"desc": "Vegetation red edge 3",  "wavelength_nm": 782.8,  "resolution_m": 20},
    "B08": {"desc": "NIR",                    "wavelength_nm": 832.8,  "resolution_m": 10},
    "B8A": {"desc": "Narrow NIR",             "wavelength_nm": 864.7,  "resolution_m": 20},
    "B09": {"desc": "Water vapour",           "wavelength_nm": 945.1,  "resolution_m": 60},
    "B11": {"desc": "SWIR 1",                 "wavelength_nm": 1613.7, "resolution_m": 20},
    "B12": {"desc": "SWIR 2",                 "wavelength_nm": 2202.4, "resolution_m": 20},
}

ALL_BANDS = sorted(list(BAND_INFO.keys()))

# geo-bench HDF5 keys look like "08A - Narrow NIR": map band codes to that leading token
_GEOBENCH_S2_TOKEN = {
    "B01": "01", "B02": "02", "B03": "03", "B04": "04",
    "B05": "05", "B06": "06", "B07": "07", "B08": "08",
    "B8A": "08A", "B09": "09", "B11": "11", "B12": "12",
}


def _s2_keys_by_token(file_keys):
    """HDF5 keys by exact leading token: '08A - Narrow NIR' -> '08A'."""
    return {k.split(" - ", 1)[0].strip().upper(): k for k in file_keys}


def _resolve_s2_key(keys_by_token, band):
    """Return the HDF5 key for ``band`` (e.g. 'B8A'), or None if absent."""
    token = _GEOBENCH_S2_TOKEN.get(band, band).upper()
    return keys_by_token.get(token) or keys_by_token.get(band.upper())


def collate_fn(batch):
    keys = batch[0].keys()
    return {k: torch.stack([sample[k] for sample in batch], dim=0) for k in keys}


class IgnoreGeoBenchUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        # geobench classes are replaced by a dummy, so the package is not needed
        if module.startswith("geobench"):
            class Dummy:
                def __new__(cls, *_args, **_kwargs):
                    return super(Dummy, cls).__new__(cls)
            return Dummy
        return super().find_class(module, name)


class GeoBench(Dataset):
    def __init__(
        self,
        path,
        modalities: Dict[str, List[str]],
        transform,
        split: str = "train",
        norm_path: str = None,
        img_size: int = 256,
        s2_alias: Dict[str, str] = None,
        s2_bands: List[str] = None,
    ):
        """
        Args:
            path: folder of one geo-bench dataset (HDF5 files + default_partition.json).
            modalities: {"s2": [bands], ["label": [key]]}; "label" marks a segmentation mask.
            s2_alias: for a non-S2 sensor, S2 band code -> HDF5 key of the band placed in
                that slot (e.g. Landsat "05 - NIR" -> B08), since sensor band numbers differ.
            s2_bands: band layout of the evaluated encoder, the order of the emitted ``s2``
                tensor. None: the 12-band Major-TOM layout (ALL_BANDS); an S2-NAIP encoder
                passes its 10 bands. Statistics stay stored in the ALL_BANDS layout.
        """
        super(GeoBench, self).__init__()
        self.path = path
        self.modalities = modalities
        self.transform = transform
        self.norm_path = norm_path
        self.img_size = img_size
        self.s2_bands = ALL_BANDS            # switched to ``s2_bands`` once the norm is loaded
        out_s2_bands = list(s2_bands) if s2_bands is not None else None
        if out_s2_bands is not None and (set(out_s2_bands) - set(ALL_BANDS) or
                                         len(set(out_s2_bands)) != len(out_s2_bands)):
            raise ValueError(f"s2_bands must be distinct codes from {ALL_BANDS}; got {out_s2_bands}")
        self.s2_alias = dict(s2_alias) if s2_alias is not None else None
        if split == "val":
            split = "valid"
        assert split in ["train", "valid", "test"], "split must be one of 'train', 'valid' or 'test'"
        self.split = split

        with open(os.path.join(path, "default_partition.json"), "r") as f:
            self.partition = json.load(f)[self.split]
        with h5py.File(os.path.join(self.path, self.partition[0] + ".hdf5"), 'r') as f:
            self.avail_bands = list(f.keys())

        self.norm = None
        if self.norm_path is not None:
            self.modalities_to_norm = [m for m in self.modalities if m != 'label']
            self.norm = load_norm(self.norm_path, self.modalities_to_norm, self)

            # stats of the dataset's own bands -> the 12-band layout (0 / 1 on missing bands)
            if self.norm is not None and 's2' in self.norm and 's2' in self.modalities:
                mean, std = self.norm['s2']
                sel_bands = list(self.modalities['s2'])
                all_bands = list(self.s2_bands)

                if mean.numel() == len(sel_bands) and mean.numel() != len(all_bands):
                    band_to_idx = {b: i for i, b in enumerate(sel_bands)}
                    new_mean = []
                    new_std = []
                    for b in all_bands:
                        if b in band_to_idx:
                            idx = band_to_idx[b]
                            new_mean.append(mean[idx].item())
                            new_std.append(std[idx].item())
                        else:
                            new_mean.append(0.0)
                            new_std.append(1.0)
                    self.norm['s2'] = (
                        torch.tensor(new_mean).float(),
                        torch.tensor(new_std).float()
                    )

        if out_s2_bands is not None and out_s2_bands != list(ALL_BANDS):
            # the encoder's layout, selected by band name from the ALL_BANDS statistics
            if self.norm is not None and 's2' in self.norm and 's2' in self.modalities:
                mean, std = self.norm['s2']
                if mean.numel() != len(ALL_BANDS):
                    raise ValueError(f"s2 norm under {self.norm_path} has {mean.numel()} entries, expected the "
                                     f"{len(ALL_BANDS)}-band layout {ALL_BANDS}")
                idx = torch.tensor([ALL_BANDS.index(b) for b in out_s2_bands])
                self.norm['s2'] = (mean[idx].clone(), std[idx].clone())
            self.s2_bands = out_s2_bands

        self.collate_fn = collate_fn

    def __len__(self):
        return len(self.partition)

    def __getitem__(self, idx):
        name = self.partition[idx] + ".hdf5"

        out = {}
        with h5py.File(os.path.join(self.path, name), 'r') as f:

            raw = ast.literal_eval(f.attrs["pickle"])
            attr_dict = IgnoreGeoBenchUnpickler(io.BytesIO(raw)).load()

            if 's2' in self.modalities:
                keys_by_token = _s2_keys_by_token(f.keys())
                s2_arrays = []
                fallback_shape = (self.img_size, self.img_size)
                matched_any = False
                for band in self.s2_bands:
                    if self.s2_alias is not None:
                        alias_name = self.s2_alias.get(band)
                        key = None
                        if alias_name is not None:
                            matches = [k for k in f.keys() if k.startswith(alias_name)]
                            if matches:
                                key = matches[0]
                    else:
                        key = _resolve_s2_key(keys_by_token, band)
                    if key is None:                     # band absent: zero-fill
                        s2_arrays.append(np.zeros(fallback_shape, dtype=np.float32))
                        continue
                    arr = f[key][()]
                    fallback_shape = arr.shape
                    s2_arrays.append(arr)
                    matched_any = True
                if not matched_any:
                    raise KeyError(
                        f"No S2 bands matched HDF5 keys for {name}. "
                        f"Wanted {self.s2_bands}; file has {list(f.keys())}."
                    )
                out['s2'] = torch.from_numpy(np.stack(s2_arrays, axis=0)).float()   # native resolution

            if 'label' not in self.modalities.keys():
                # classification: scalar or multi-hot label from the pickled attributes
                label = attr_dict['label']
                out['label'] = torch.tensor(label).long()
            else:
                # segmentation: dense mask stored in the HDF5
                lab = None
                for band in self.modalities['label']:
                    matches = [key for key in f.keys() if key.startswith(band)]
                    if matches:
                        lab = f[matches[0]][()]
                        break
                if lab is None:
                    raise KeyError(
                        f"No label band {self.modalities['label']} found in {name}; "
                        f"file has {list(f.keys())}."
                    )
                out['label'] = torch.from_numpy(np.asarray(lab)).squeeze().long()

            if self.norm is not None:
                out = apply_norm(self.norm, out)

        return out
