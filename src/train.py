"""Pretraining entry point: python src/train.py exp=MajorTOM_MAE (see configs/exp)."""

import os
from datetime import timedelta
from pathlib import Path
from typing import List, Optional, Tuple

# Before numpy / torch are imported: cap BLAS threads (large nodes overflow OpenBLAS'
# compiled thread limit) and disable Inductor's on-disk caches.
for _thread_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "8")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # for trainer.deterministic=True
for _cache_var in ("TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE", "TORCHINDUCTOR_AUTOTUNE_REMOTE_CACHE",
                   "TORCHINDUCTOR_FX_GRAPH_CACHE", "TORCHINDUCTOR_AUTOTUNE_LOCAL_CACHE"):
    os.environ[_cache_var] = "0"

import hydra  # noqa: E402
import lightning as L  # noqa: E402
import pyrootutils  # noqa: E402
import torch  # noqa: E402
from lightning import Callback, LightningDataModule, LightningModule, Trainer  # noqa: E402
from lightning.pytorch.loggers import Logger  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

OmegaConf.register_new_resolver("eval", eval)
# Name of the training subset: the keep-list's file stem, the S2-NAIP index directory's name, or "full".
OmegaConf.register_new_resolver(
    "subset_name", lambda keep=None, index=None: (Path(str(keep)).stem if keep else
                                                  Path(str(index).rstrip("/")).name if index else "full"))
torch.backends.cudnn.benchmark = True       # static input shapes
pyrootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src import utils  # noqa: E402

log = utils.get_pylogger(__name__)

_ = torch._dynamo
torch._dynamo.config.cache_size_limit = 256
# activation-memory budget of compiled regions: 1.0 = recompute nothing; lower it on OOM
torch._functorch.config.activation_memory_budget = 1.0


def _disable_inductor_caches() -> None:
    try:
        import torch._inductor.config as inductor_config
        for name in ("fx_graph_cache", "fx_graph_remote_cache", "autotune_local_cache", "autotune_remote_cache"):
            if hasattr(inductor_config, name):
                setattr(inductor_config, name, False)
    except Exception:
        pass


@utils.task_wrapper
def train(cfg: DictConfig) -> Tuple[dict, dict]:
    """Train, then optionally test with the best checkpoint. Returns (metrics, instantiated objects)."""
    torch.set_float32_matmul_precision("medium")
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)
    _disable_inductor_caches()

    log.info(f"Instantiating datamodule <{cfg.datamodule._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.datamodule)

    log.info(f"Instantiating model <{cfg.model.instance._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model.instance)

    if cfg.get("compile"):
        log.info("Compiling model!")
        utils.compile_model(model, mode=cfg.get("compile_mode"))

    log.info("Instantiating callbacks...")
    callbacks: List[Callback] = utils.instantiate_callbacks(cfg.get("callbacks"))

    log.info("Instantiating loggers...")
    logger: List[Logger] = utils.instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer.trainer, callbacks=callbacks, logger=logger)
    # The in-training probes run on some ranks while the others wait at a collective, which can take
    # longer than the default 30 min NCCL timeout on slow file systems.
    if hasattr(trainer.strategy, "_timeout"):
        trainer.strategy._timeout = timedelta(hours=2)

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        utils.log_hyperparameters(object_dict)

    if cfg.get("train"):
        log.info("Starting training!")
        trainer.fit(model=model, datamodule=datamodule, ckpt_path=cfg.get("ckpt_path"), weights_only=False)

    train_metrics = trainer.callback_metrics

    if cfg.get("test"):
        log.info("Starting testing!")
        ckpt_path = trainer.checkpoint_callback.best_model_path
        if ckpt_path == "":
            log.warning("Best ckpt not found! Using current weights for testing...")
            ckpt_path = None
        trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path, weights_only=False)
        log.info(f"Best ckpt path: {ckpt_path}")

    test_metrics = trainer.callback_metrics

    metric_dict = {**train_metrics, **test_metrics}

    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="config.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    utils.extras(cfg)
    metric_dict, _ = train(cfg)
    return utils.get_metric_value(metric_dict=metric_dict, metric_name=cfg.get("optimized_metric"))


if __name__ == "__main__":
    main()
