import datetime
import gc
import math
import sys
import traceback

import numpy as np
import torch
from lightning import LightningModule

from models.metrics.LP_SSL import build_probe_datasets, evaluate_probes
from src import utils

log = utils.get_pylogger(__name__)


class SSLModule(LightningModule):
    """Shared plumbing of the MAE and DINOv2 pretraining modules.

    Subclasses define ``compute_loss(batch) -> dict``, ``probe_encoder`` and,
    optionally, ``parameter_groups``. Every ``eval_LP_every`` epochs (0 / None =
    off) the downstream probes of models/metrics/LP_SSL.py run on the
    ``eval_LP_sensor`` suite ("s2": GeoBench, "s1": Sen1Floods11 + BigEarthNet-S1),
    split across ranks.
    """

    def __init__(self, network, loss, scheduler, optimizer,
                 num_epochs, path_to_data, eval_LP_every, eval_LP_sensor: str = "s2",
                 scheduler_monitor: str = "val/loss", warmup_epochs: int = 0, eval_s2_bands=None):
        super().__init__()
        self.model = network.instance
        self.loss = loss
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scheduler_monitor = scheduler_monitor      # for ReduceLROnPlateau
        self.num_epochs = num_epochs
        self.warmup_epochs = warmup_epochs              # for CosineWithWarmup
        self.eval_LP_every = eval_LP_every
        self.eval_LP_enabled = eval_LP_every is not None and int(eval_LP_every) > 0
        # eval_s2_bands: the encoder's band layout for the GeoBench probes (None = the 12 Major-TOM bands)
        self.probe_datasets = (build_probe_datasets(path_to_data, sensor=eval_LP_sensor,
                                                    s2_bands=list(eval_s2_bands) if eval_s2_bands else None)
                               if self.eval_LP_enabled else [])
        self.step_time = []

    @property
    def probe_encoder(self):
        raise NotImplementedError

    def compute_loss(self, batch) -> dict:
        raise NotImplementedError

    def parameter_groups(self):
        return [{"params": self.model.parameters()}, {"params": self.loss.parameters()}]

    def decay_split_groups(self):
        """Trainable parameters, with no weight decay on 1-D ones, registers and mask tokens."""
        decay, no_decay = [], []
        for module in (self.model, self.loss):
            for name, param in module.named_parameters():
                if not param.requires_grad:
                    continue
                if param.ndim <= 1 or name.endswith("mask_token") or name.endswith("registers"):
                    no_decay.append(param)
                else:
                    decay.append(param)
        return [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}]

    # ----------------------------------------------------------------- steps
    def _log_all(self, prefix: str, metrics: dict, on_step: bool) -> None:
        for name, value in metrics.items():
            self.log(f"{prefix}/{name}", value, sync_dist=True, on_step=on_step, on_epoch=True)

    def training_step(self, batch, batch_idx):
        t_start = datetime.datetime.now()
        loss = self.compute_loss(batch)
        self._log_all("train", loss, on_step=True)
        self.step_time.append((datetime.datetime.now() - t_start).total_seconds())
        return loss

    @torch.no_grad()
    def validation_step(self, batch, batch_idx):
        self._log_all("val", self.compute_loss(batch), on_step=False)

    @torch.no_grad()
    def test_step(self, batch, batch_idx):
        self.compute_loss(batch)

    def on_train_epoch_start(self):
        log.info(f"Epoch: {self.current_epoch}")

    def on_train_epoch_end(self):
        if torch.cuda.is_available():
            log.info(f"Max memory allocated: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB / "
                     f"reserved {torch.cuda.max_memory_reserved() / 1e9:.2f} GB")
        if self.step_time:
            log.info(f"Median step time: {np.median(self.step_time):.2f} s")

    def on_validation_start(self):
        torch.cuda.empty_cache()

    def on_validation_epoch_end(self):
        torch.cuda.empty_cache()
        if self.trainer.sanity_checking:
            return
        if self.eval_LP_enabled and self.current_epoch % self.eval_LP_every == 0:
            self._log_all("val", self._run_probes(), on_step=False)

    def _run_probes(self) -> dict:
        gc.collect()
        torch.cuda.empty_cache()
        world_size = getattr(self.trainer, "world_size", 1) or 1
        rank = getattr(self, "global_rank", 0) or 0
        mine = [c for i, c in enumerate(self.probe_datasets) if i % world_size == rank]
        try:
            # Lightning runs this hook in inference mode; the segmentation probe trains a head.
            with torch.inference_mode(False), torch.enable_grad():
                # classification feature pooled like the network's image descriptor
                pooling = getattr(self.model, "global_pool", "patch_mean")
                metrics = (evaluate_probes(mine, self.probe_encoder, device=self.device, pooling=pooling)
                           if mine else {})
        except Exception:
            # every rank must still reach the all_gather below; log is rank-0 only
            print(f"[rank{rank}] probes failed on {[c.get('out_name') for c in mine]}:\n"
                  f"{traceback.format_exc()}", file=sys.stderr, flush=True)
            metrics = {"ft_eval_failed": 1.0}
        if torch.distributed.is_available() and torch.distributed.is_initialized() and world_size > 1:
            gathered = [None] * world_size
            torch.distributed.all_gather_object(object_list=gathered, obj=metrics)
        else:
            gathered = [metrics]
        merged = {}
        for m in gathered:
            if isinstance(m, dict):
                merged.update(m)
        log.info(f"Probe metrics: {merged}")
        gc.collect()
        torch.cuda.empty_cache()
        return merged

    # ------------------------------------------------------------- optimizer
    def configure_optimizers(self):
        optimizer = self.optimizer(params=self.parameter_groups())
        if self.scheduler is None:
            return {"optimizer": optimizer}

        # Open-loop schedules get the run length from the trainer, so it always matches max_epochs.
        kwargs = {}
        factory = getattr(self.scheduler, "func", self.scheduler)
        if getattr(factory, "needs_schedule_length", False):
            total = self._estimated_total_steps()
            kwargs["total_steps"] = total
            if total is None:
                log.warning("The trainer cannot estimate the number of steps: the LR schedule falls back "
                            "to warmup-then-constant. Cap the epoch length to get the cosine decay.")
            else:
                kwargs["warmup_steps"] = int(self.warmup_epochs * max(total // max(self.num_epochs, 1), 1))
        scheduler = self.scheduler(optimizer=optimizer, **kwargs)

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            config = {"scheduler": scheduler, "interval": "epoch", "frequency": 1, "monitor": self.scheduler_monitor}
        elif getattr(scheduler, "needs_schedule_length", False):
            config = {"scheduler": scheduler, "interval": "step", "frequency": 1}
            log.info(f"LR schedule: {type(scheduler).__name__} over {scheduler.total_steps} steps, "
                     f"{scheduler.warmup_steps} warmup, floor {scheduler.min_lr_ratio:g} x base")
        else:
            config = {"scheduler": scheduler, "interval": "epoch", "frequency": 1}
            scheduler.step()
        return {"optimizer": optimizer, "lr_scheduler": config}

    def _estimated_total_steps(self):
        """Optimizer steps of the whole run, or None when Lightning cannot tell."""
        total = getattr(self.trainer, "estimated_stepping_batches", None)
        if total is None or not math.isfinite(total) or total < 1:
            return None
        return int(total)
