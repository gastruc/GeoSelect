import hashlib
import os
from typing import List

import hydra
from omegaconf import DictConfig, open_dict
from lightning import Callback
from lightning.pytorch.loggers import Logger

from src.utils import pylogger

log = pylogger.get_pylogger(__name__)


def instantiate_callbacks(callbacks_cfg: DictConfig) -> List[Callback]:
    """Instantiates callbacks from config."""

    callbacks: List[Callback] = []

    if not callbacks_cfg:
        log.warning("No callback configs found! Skipping..")
        return callbacks

    if not isinstance(callbacks_cfg, DictConfig):
        raise TypeError("Callbacks config must be a DictConfig!")

    for _, cb_conf in callbacks_cfg.items():
        if isinstance(cb_conf, DictConfig) and "_target_" in cb_conf:
            log.info(f"Instantiating callback <{cb_conf._target_}>")
            callbacks.append(hydra.utils.instantiate(cb_conf))

    return callbacks


def resolve_wandb_run_id(lg_conf: DictConfig) -> None:
    """Pins the WandB run id so a job resubmitted by SLURM resumes its run.

    A resubmitted job re-enters the same run directory (that is how it picks its
    checkpoint back up), but WandB draws a fresh random id at every process start,
    so a single training run ends up scattered over several dashboards. The id is
    derived from the run directory -- what actually identifies the run -- so every
    (re)submission lands on the same WandB run; `resume` ("allow") then attaches to
    it rather than rejecting the duplicate id.

    Precedence: an explicit `id` in the config > `$WANDB_RUN_ID` > derived id.
    Set `logger.wandb.resume=null` to opt out and get a random id per launch.
    """

    if lg_conf.get("id") is not None:
        return

    if not lg_conf.get("resume"):
        return

    run_id = os.environ.get("WANDB_RUN_ID")
    source = "$WANDB_RUN_ID"
    if not run_id:
        run_dir = os.path.abspath(str(lg_conf.get("save_dir") or os.getcwd()))
        root = os.environ.get("PROJECT_ROOT")
        # hashing the repo-relative dir keeps the id stable if the run tree moves
        source = os.path.relpath(run_dir, os.path.abspath(root)) if root else run_dir
        run_id = hashlib.sha1(source.encode()).hexdigest()[:16]

    with open_dict(lg_conf):
        lg_conf.id = run_id

    log.info(f"WandB run id <{run_id}> from <{source}> (resume={lg_conf.get('resume')})")


def instantiate_loggers(logger_cfg: DictConfig) -> List[Logger]:
    """Instantiates loggers from config."""

    logger: List[Logger] = []

    if not logger_cfg:
        log.warning("No logger configs found! Skipping...")
        return logger

    if not isinstance(logger_cfg, DictConfig):
        raise TypeError("Logger config must be a DictConfig!")

    for _, lg_conf in logger_cfg.items():
        if isinstance(lg_conf, DictConfig) and "_target_" in lg_conf:
            if "wandb" in str(lg_conf._target_).lower():
                resolve_wandb_run_id(lg_conf)
            log.info(f"Instantiating logger <{lg_conf._target_}>")
            logger.append(hydra.utils.instantiate(lg_conf))

    return logger
