import math

from models.module_base import SSLModule
from src import utils

log = utils.get_pylogger(__name__)


class ModuleMultiDINOv2(SSLModule):
    """DINOv2 pretraining (DINO + iBOT + KoLeo) with an EMA teacher.

    On top of the shared plumbing: the teacher EMA update after every step on a
    cosine momentum ramp, the teacher-temperature warmup, and the last-layer
    freeze of the first epochs. The probes run on the teacher.
    """

    def __init__(self, *args,
                 momentum_teacher: float = 0.992,
                 final_momentum_teacher: float = 1.0,
                 warmup_teacher_temp_epochs: int = 10,
                 freeze_last_layer_epochs: int = 1,
                 warmup_epochs: int = 10,
                 **kwargs):
        super().__init__(*args, warmup_epochs=warmup_epochs, **kwargs)
        self.momentum_teacher = momentum_teacher
        self.final_momentum_teacher = final_momentum_teacher
        self.warmup_teacher_temp_epochs = warmup_teacher_temp_epochs
        self.freeze_last_layer_epochs = freeze_last_layer_epochs
        self._total_steps = None

    @property
    def probe_encoder(self):
        return self.model.teacher_encoder

    def forward(self, x):
        return self.model(x)

    def compute_loss(self, batch) -> dict:
        student, teacher = self.forward(batch)
        return self.loss(student, teacher, average=True)

    def training_step(self, batch, batch_idx):
        loss = super().training_step(batch, batch_idx)
        self.log("train/teacher_momentum", self._momentum(), sync_dist=False, on_step=True, on_epoch=False)
        return loss

    def parameter_groups(self):
        # The EMA teacher (requires_grad=False) stays out of the optimizer.
        return self.decay_split_groups()

    def on_after_backward(self):
        # Freeze the prototype layer for the first epochs (its gradient is zeroed,
        # so weight decay still applies).
        if self.current_epoch >= self.freeze_last_layer_epochs:
            return
        grad = self.model.head.last_layer.weight.grad
        if grad is not None:
            grad.zero_()

    def _momentum(self) -> float:
        """Cosine ramp of the EMA momentum from `momentum_teacher` to its final value."""
        if self._total_steps is None:
            self._total_steps = self._estimated_total_steps()    # cached: Lightning recomputes it
        total = self._total_steps
        if total is None or total <= 1:
            return self.momentum_teacher
        progress = min(max(self.global_step / (total - 1), 0.0), 1.0)
        cos = 0.5 * (1 + math.cos(math.pi * progress))
        return self.final_momentum_teacher - (self.final_momentum_teacher - self.momentum_teacher) * cos

    def on_train_batch_end(self, outputs, batch, batch_idx):
        self.model.update_teacher(self._momentum())

    def on_fit_start(self):
        # also before the first epoch: on resume, sanity-check validation runs first
        self._set_teacher_temp()
        return super().on_fit_start()

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        self._set_teacher_temp()

    def _set_teacher_temp(self):
        """Linear warmup of the teacher temperature over the first epochs (anti-collapse)."""
        for loss_module in self.loss.loss.values():
            if not hasattr(loss_module, "set_teacher_temp"):
                continue
            warmup = max(self.warmup_teacher_temp_epochs, 0)
            if warmup == 0 or self.current_epoch >= warmup:
                temp = loss_module.final_teacher_temp
            else:
                ratio = self.current_epoch / warmup
                temp = loss_module.warmup_teacher_temp + ratio * (
                    loss_module.final_teacher_temp - loss_module.warmup_teacher_temp
                )
            loss_module.set_teacher_temp(temp)
