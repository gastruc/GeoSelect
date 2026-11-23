class Identity(object):
    def __call__(self, batch, dataset_name=None):
        return batch


class SelectModality(object):
    """Keep one modality of a sample dict, as ``{modality: (C, H, W), "label", "name"}``.

    For the in-training probes (models/metrics/LP_SSL.py), which feed the encoder
    the first image key: Sen1Floods11 and BigEarthNet-S1 emit every sensor, their
    ``*_dates`` and a leading time axis of 1, which is squeezed here.
    """

    def __init__(self, modality: str = "s1", squeeze_time: bool = True, keep=("label", "name")):
        self.modality = modality
        self.squeeze_time = squeeze_time
        self.keep = tuple(keep)

    def __call__(self, batch, dataset_name=None):
        if self.modality not in batch:
            raise KeyError(f"SelectModality({self.modality!r}) but the sample only has {sorted(batch.keys())}.")
        x = batch[self.modality]
        if self.squeeze_time and hasattr(x, "ndim") and x.ndim == 4 and x.shape[0] == 1:
            x = x[0]
        out = {self.modality: x}
        for k in self.keep:
            if k in batch:
                out[k] = batch[k]
        return out
