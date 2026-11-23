"""Learning-rate schedules for SSL pretraining."""

import math

import torch
from torch.optim.lr_scheduler import LambdaLR


class CosineWithWarmup(LambdaLR):
    """Linear warmup then cosine decay to ``min_lr_ratio`` x base LR, stepped per optimizer step.

    ``total_steps`` and ``warmup_steps`` are filled in by ``SSLModule.configure_optimizers``
    from the trainer; with ``total_steps=None`` the LR stays constant after warmup.
    """

    needs_schedule_length = True

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        total_steps: int = None,
        warmup_steps: int = 0,
        min_lr_ratio: float = 0.01,
        last_epoch: int = -1,
    ):
        warmup_steps = max(int(warmup_steps), 0)
        decay_steps = None
        if total_steps is not None:
            decay_steps = max(int(total_steps) - warmup_steps, 1)

        def lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return (step + 1) / (warmup_steps + 1)
            if decay_steps is None:
                return 1.0
            progress = min(max((step - warmup_steps) / decay_steps, 0.0), 1.0)
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

        self.total_steps = total_steps
        self.warmup_steps = warmup_steps
        self.min_lr_ratio = min_lr_ratio
        super().__init__(optimizer, lr_lambda, last_epoch=last_epoch)
