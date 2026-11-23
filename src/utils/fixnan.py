import logging

import torch
from lightning import Callback

log = logging.getLogger(__name__)


class FixNANinGrad(Callback):
    """Zero non-finite gradient entries before each optimizer step, and stop after 5 non-finite
    losses in a row.

    ``fast``: check all gradients at once first (per-tensor max-abs with ``_foreach_norm(inf)``,
    one host sync); when every gradient is finite the per-parameter pass below would leave them
    unchanged, so it is skipped. Same result, without ~800 host syncs per step.
    """

    def __init__(self, monitor, fast: bool = True):
        super().__init__()
        self.monitor = monitor
        self.fast = fast
        self.continuous_nan_batchs = 0

    def on_before_optimizer_step(self, trainer, pl_module, optimizer) -> None:
        if self.fast:
            grads = [p.grad for p in pl_module.parameters() if p.grad is not None]
            if not grads:
                return
            norms = torch._foreach_norm(grads, float("inf"))
            if len({n.dtype for n in norms}) > 1:
                norms = [n.float() for n in norms]
            if bool(torch.stack(norms).isfinite().all()):
                return
        has_nan = []
        is_inf = []
        for name, param in pl_module.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any():
                    has_nan.append(name)
                if torch.isinf(param.grad).any():
                    is_inf.append(name)
                torch.nan_to_num(param.grad, nan=0, posinf=0, neginf=0, out=param.grad)
        if len(has_nan) > 0:
            print(f"Found NaN in {has_nan}")
        if len(is_inf) > 0:
            print(f"Found Inf in {is_inf}")

    def on_train_batch_end(
        self,
        trainer,
        pl_module,
        outputs,
        batch,
        batch_idx,
    ) -> None:
        logs = trainer.callback_metrics
        i = 0
        found_metric = False
        while i < len(self.monitor) and not found_metric:
            if self.monitor[i] in logs.keys():
                current = logs[self.monitor[i]].squeeze()
                found_metric = True
            else:
                i += 1
        if not found_metric:
            raise ValueError("Asked metric not in logs")

        if not torch.isfinite(current):
            self.continuous_nan_batchs += 1
            if self.continuous_nan_batchs >= 5:
                trainer.should_stop = True
                log.info(f"Training interrupted because of NaN in {self.monitor}")
        else:
            self.continuous_nan_batchs = 0
