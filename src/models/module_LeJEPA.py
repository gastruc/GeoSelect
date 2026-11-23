from models.module_base import SSLModule


class ModuleMultiLeJEPA(SSLModule):
    """LeJEPA pretraining (invariance + SIGReg).

    A single branch: no EMA teacher, temperature warmup or last-layer freeze. The
    probes run on ``model.encoder``.
    """

    def __init__(self, *args, warmup_epochs: int = 10, **kwargs):
        super().__init__(*args, warmup_epochs=warmup_epochs, **kwargs)

    @property
    def probe_encoder(self):
        return self.model.encoder

    def forward(self, x):
        return self.model(x)

    def compute_loss(self, batch) -> dict:
        return self.loss(self.forward(batch), None, average=True)

    def parameter_groups(self):
        return self.decay_split_groups()
