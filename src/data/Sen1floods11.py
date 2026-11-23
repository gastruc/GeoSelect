"""Sen1Floods11 hand-labelled flood segmentation (https://github.com/cloudtostreet/Sen1Floods11)."""

import os

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from .MajorTOM import OUTPUT_UNITS_DEFAULT, S1_UNITS, s1_convert_units, s1_ratio_channel
from .utils import NORM_FILENAME_FMT, apply_norm, load_norm


def collate_fn(batch):
    keys = list(batch[0].keys())
    output = {}
    if "name" in keys:
        output["name"] = [x["name"] for x in batch]
        keys.remove("name")
    for key in keys:
        output[key] = torch.stack([x[key] for x in batch])
    return output


class Sen1Floods11(Dataset):
    """Samples ``{"s1": (1, 3, H, W), ["s2": (1, 10, H, W)], "label": (H, W), "name"}``.

    S1 is (vv, vh, ratio) in ``s1_output_units``, which must match the encoder's
    pretraining (MajorTOMS1Dataset.output_units). The chips on disk are sigma0 in
    dB (GEE COPERNICUS/S1_GRD), hence ``s1_source_units="db"``.
    """

    def __init__(
        self,
        path,
        modalities,
        transform,
        split: str = "train",
        norm_path=None,
        ignore_index: int = -1,
        num_classes: int = 2,
        s1_source_units: str = "db",
        s1_output_units: str = OUTPUT_UNITS_DEFAULT,
        norm_filename_fmt: str = NORM_FILENAME_FMT,
    ):
        self.path = path
        self.modalities = modalities
        self.transform = transform
        self.split = split
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.s1_source_units = str(s1_source_units).lower()
        self.s1_output_units = str(s1_output_units).lower()
        for name, val in (("s1_source_units", self.s1_source_units), ("s1_output_units", self.s1_output_units)):
            assert val in S1_UNITS, f"{name} must be one of {S1_UNITS}, got {val!r}"

        split_name = {"train": "train", "val": "valid", "test": "test"}[split]
        split_file = os.path.join(path, "v1.1", f"splits/flood_handlabeled/flood_{split_name}_data.csv")
        data_root = os.path.join(path, "v1.1", "data/flood_events/HandLabeled/")
        with open(split_file) as f:
            file_list = [line.rstrip().split(",") for line in f]
        self.s1_image_list = [os.path.join(data_root, "S1Hand", f[0]) for f in file_list]
        self.s2_image_list = [os.path.join(data_root, "S2Hand", f[0].replace("S1Hand", "S2Hand")) for f in file_list]
        self.target_list = [os.path.join(data_root, "LabelHand", f[1]) for f in file_list]

        self.collate_fn = collate_fn
        self.norm = load_norm(norm_path, self.modalities, self, filename_fmt=norm_filename_fmt)

    def __len__(self):
        return len(self.s1_image_list)

    def __getitem__(self, index):
        output = {"name": str(index)}
        if "s2" in self.modalities:
            with rasterio.open(self.s2_image_list[index]) as src:
                output["s2"] = torch.from_numpy(src.read()).float()[[1, 2, 3, 4, 5, 6, 7, 8, 11, 12]].unsqueeze(0)
        with rasterio.open(self.s1_image_list[index]) as src:
            s1_image = torch.from_numpy(np.nan_to_num(src.read())).float()
        with rasterio.open(self.target_list[index]) as src:
            output["label"] = torch.from_numpy(src.read(1)).long()

        vv, vh = s1_convert_units([s1_image[0], s1_image[1]], self.s1_source_units, self.s1_output_units)
        output["s1"] = torch.stack((vv, vh, s1_ratio_channel(vv, vh, self.s1_output_units)), dim=0).unsqueeze(0)
        return self.transform(apply_norm(self.norm, output))
