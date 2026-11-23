import importlib
import time
from typing import Any, Dict, List, Optional

import lightning as L
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, IterableDataset

from src import utils

log = utils.get_pylogger(__name__)

# "spawn" workers: no CUDA state inherited through fork
try:
    if mp.get_start_method(allow_none=True) != "spawn":
        mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass


class DataModule(L.LightningDataModule):
    """One dataset per split. ``global_batch_size`` is split over nodes x devices;
    ``stop_iteration_*`` cap the batches per epoch; ``train_iters_per_epoch`` makes a
    streaming train set cycle to exactly that many steps per epoch."""

    def __init__(
        self,
        train_dataset,
        val_dataset,
        test_dataset,
        global_batch_size,
        num_workers,
        num_nodes=1,
        num_devices=1,
        stop_iteration_train=None,
        stop_iteration_val=None,
        train_iters_per_epoch=None,
        verbose=True
    ):
        super().__init__()
        self.verbose = verbose
        self._builders = {
            "train": train_dataset,
            "val": val_dataset,
            "test": test_dataset,
        }
        self.num_workers = num_workers
        self.stop_iteration_train = stop_iteration_train
        self.stop_iteration_val = stop_iteration_val
        self.train_iters_per_epoch = train_iters_per_epoch
        self.global_batch_size = global_batch_size
        self.batch_size = global_batch_size // (num_nodes * num_devices)
        if self.verbose:
            print(f"Each GPU will receive {self.batch_size} images", flush=True)
        self.save_hyperparameters(logger=False)

    def setup(self, stage=None):
        start_time = time.time()
        if stage == "fit" or stage is None:
            self.train_dataset = self._builders["train"]()
            self.val_dataset = self._builders["val"]()
            if self.train_iters_per_epoch and hasattr(self.train_dataset, "set_epoch_length"):
                # the per-rank batch: the dataset splits the step budget over its workers
                self.train_dataset.set_epoch_length(self.train_iters_per_epoch, self.batch_size)
            if self.verbose:
                print(f"Train dataset size: {len(self.train_dataset)}", flush=True)
                print(f"Val dataset size: {len(self.val_dataset)}", flush=True)
        else:
            self.test_dataset = self._builders["test"]()
            if self.verbose:
                print(f"Test dataset size: {len(self.test_dataset)}", flush=True)
        if self.verbose:
            print(f"Setup took {time.time() - start_time:.2f} seconds", flush=True)

    def train_dataloader(self):
        # streaming datasets shuffle and shard themselves
        is_iterable = isinstance(self.train_dataset, IterableDataset)
        epoch_value = None
        if is_iterable and self.trainer is not None:
            # The workers have no process group: hand them this rank so each one streams its own
            # share of the data, and the trainer's epoch so a resumed run continues the sequence.
            if hasattr(self.train_dataset, "_rank_world"):
                self.train_dataset._rank_world = (self.trainer.global_rank, self.trainer.world_size)
            if hasattr(self.train_dataset, "_shared_epoch"):
                epoch_value = mp.get_context("spawn").Value("q", -1, lock=False)
                self.train_dataset._shared_epoch = epoch_value
        return DataLoaderStop(
            dataset=self.train_dataset,
            stop_iteration=self.stop_iteration_train,
            epoch_value=epoch_value,
            trainer=self.trainer,
            batch_size=self.batch_size,
            shuffle=False if is_iterable else True,
            pin_memory=True,
            drop_last=True,
            num_workers=self.num_workers,
            collate_fn=self.train_dataset.collate_fn,
            persistent_workers=self.num_workers > 0,
            prefetch_factor=4 if self.num_workers > 0 else None,
        )

    def val_dataloader(self):
        return DataLoaderStop(
            dataset=self.val_dataset,
            stop_iteration=self.stop_iteration_val,
            batch_size=self.batch_size,
            shuffle=False,
            pin_memory=True,
            drop_last=True,
            num_workers=self.num_workers,
            collate_fn=self.val_dataset.collate_fn,
            persistent_workers=self.num_workers > 0,
            prefetch_factor=4 if self.num_workers > 0 else None,
        )

    def test_dataloader(self):
        return DataLoaderStop(
            dataset=self.test_dataset,
            stop_iteration=None,
            batch_size=self.batch_size,
            shuffle=False,
            pin_memory=True,
            num_workers=self.num_workers,
            collate_fn=self.test_dataset.collate_fn,
            persistent_workers=self.num_workers > 0,
            prefetch_factor=4 if self.num_workers > 0 else None,
        )

class DataLoaderStop(DataLoader):
    """DataLoader that stops after stop_iteration batches, and publishes the epoch about to run
    to streaming datasets (``epoch_value``)."""
    def __init__(self, stop_iteration=None, epoch_value=None, trainer=None, **kwargs):
        self.stop_iteration = stop_iteration
        self.epoch_value = epoch_value
        self._trainer = trainer
        super().__init__(**kwargs)

    def __iter__(self):
        # Lightning calls iter() once per epoch, right after on_train_epoch_start.
        if self.epoch_value is not None and self._trainer is not None:
            self.epoch_value.value = self._epoch_to_run()
        return super().__iter__()

    def _epoch_to_run(self) -> int:
        # epoch_from_progress (DeviceDecodeDataModule): without reload_dataloaders_every_n_epochs,
        # a resumed run builds its train iterator while current_epoch still holds the checkpoint's
        # count of completed epochs; the fit loop's progress counter is the epoch about to run.
        if getattr(self, "epoch_from_progress", False):
            return int(self._trainer.fit_loop.epoch_progress.current.processed)
        return self._trainer.current_epoch

    def __len__(self):
        len_data = super().__len__()
        if self.stop_iteration is not None and len_data > self.stop_iteration:
            return self.stop_iteration
        return super().__len__()


class DeviceDecodeDataModule(DataModule):
    """DataModule for datasets that ship compact raw batches decoded on the GPU (S2-NAIP).

    A dataset's collate_fn returns a dict with key "device_decode" = "<module>:<function>"; once
    Lightning has moved the batch to the device, that function maps the dict to the model input.
    ``multiprocessing_context`` / ``forkserver_preload`` start the workers from a forkserver that
    has already imported these modules, instead of spawning fresh interpreters.
    """

    _decoders: Dict[str, Any] = {}

    def __init__(self, *args, multiprocessing_context: Optional[str] = None,
                 forkserver_preload: Optional[List[str]] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.mp_context_name = multiprocessing_context
        self.forkserver_preload = list(forkserver_preload) if forkserver_preload else None

    def _with_context(self, loader):
        if self.mp_context_name and loader.num_workers > 0:
            ctx = mp.get_context(self.mp_context_name)
            if self.mp_context_name == "forkserver" and self.forkserver_preload:
                ctx.set_forkserver_preload(self.forkserver_preload)
            loader.multiprocessing_context = ctx
        return loader

    def train_dataloader(self):
        loader = self._with_context(super().train_dataloader())
        loader.epoch_from_progress = True  # see DataLoaderStop._epoch_to_run
        return loader

    def val_dataloader(self):
        return self._with_context(super().val_dataloader())

    def test_dataloader(self):
        return self._with_context(super().test_dataloader())

    def on_after_batch_transfer(self, batch, dataloader_idx):
        if isinstance(batch, dict) and "device_decode" in batch:
            name = batch["device_decode"]
            fn = self._decoders.get(name)
            if fn is None:
                mod, attr = name.split(":")
                fn = self._decoders[name] = getattr(importlib.import_module(mod), attr)
            return fn(batch)
        return batch
