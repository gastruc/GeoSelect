import json
import os

import numpy as np
import torch
from tqdm import tqdm


NORM_FILENAME_FMT = "NORM_{mod}_patch.json"


def compute_norm_vals(dataset, norm_path, modalities, n_samples=10000,
                      filename_fmt=NORM_FILENAME_FMT):
    os.makedirs(norm_path, exist_ok=True)
    dataset.norm = None

    print(f"Computing normalization values for {modalities}...")

    means = {m: [] for m in modalities}
    stds = {m: [] for m in modalities}

    # Determine number of samples
    n_samples = min(n_samples, len(dataset))

    indices = range(n_samples)

    for i in tqdm(indices, desc="Computing Norm Stats"):
        try:
            item = dataset[i]
        except Exception as e:
            print(f"Error loading sample {i}: {e}")
            continue

        for mod in modalities:
            if mod not in item:
                continue

            data = item[mod]
            if isinstance(data, torch.Tensor):
                data = data.float()
            else:
                data = torch.from_numpy(data).float()

            if data.ndim == 3:        # (C, H, W)
                dims = (1, 2)
            elif data.ndim == 4:      # (T, C, H, W)
                dims = (0, 2, 3)
            else:
                dims = tuple(range(1, data.ndim))

            means[mod].append(data.mean(dim=dims).numpy())
            stds[mod].append(data.std(dim=dims).numpy())

    norm_vals = {}
    for mod in modalities:
        if len(means[mod]) == 0:
            print(f"Warning: No data found for modality {mod}")
            continue

        mean_stack = np.stack(means[mod])
        std_stack = np.stack(stds[mod])

        mean = mean_stack.mean(axis=0)
        std = std_stack.mean(axis=0)
        # constant (zero-filled) channels: std 1
        std = np.where(np.abs(std) < 1e-6, 1.0, std)

        norm_vals[mod] = {"mean": mean.tolist(), "std": std.tolist()}

        file_path = os.path.join(norm_path, filename_fmt.format(mod=mod))
        with open(file_path, "w") as f:
            json.dump(norm_vals[mod], f, indent=4)

    return norm_vals

def load_norm(norm_path, modalities, dataset=None, max_samples=10000,
              filename_fmt=NORM_FILENAME_FMT):
    """Per-modality (mean, std) from ``<norm_path>/<filename_fmt>``, computed from ``dataset`` when missing.

    ``filename_fmt`` must contain ``{mod}``; the S1 benchmarks use ``NORM_{mod}.json``.
    """
    if norm_path is None:
        return None

    if "{mod}" not in filename_fmt:
        raise ValueError(
            f"filename_fmt must contain '{{mod}}'; got {filename_fmt!r}. Without it "
            f"a multi-modality dataset would write every modality to one file."
        )

    norm = {}
    for mod in modalities:
        file_path = os.path.join(norm_path, filename_fmt.format(mod=mod))
        if not os.path.exists(file_path):
            if dataset is not None:
                compute_norm_vals(dataset, norm_path, modalities,
                                  n_samples=max_samples, filename_fmt=filename_fmt)
            else:
                print(f"Warning: Normalization file for {mod} not found and no dataset provided for computation.")
                continue

        if os.path.exists(file_path):
            with open(file_path, "r") as f:
                vals = json.load(f)
            norm[mod] = (
                torch.tensor(vals["mean"]).float(),
                torch.tensor(vals["std"]).float()
            )
    return norm

def apply_norm(norm, output):
    if norm is None:
        return output

    for modality, (mean, std) in norm.items():
        if modality in output:
            data = output[modality]
            if data.ndim == 3: # (C, H, W)
                m = mean.view(-1, 1, 1)
                s = std.view(-1, 1, 1)
            elif data.ndim == 4: # (T, C, H, W)
                m = mean.view(1, -1, 1, 1)
                s = std.view(1, -1, 1, 1)
            else:
                continue

            # constant (zero-filled) channels have std 0
            s = torch.where(s.abs() < 1e-6, torch.ones_like(s), s)
            output[modality] = (data - m) / s

    return output

