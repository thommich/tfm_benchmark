"""Cache-directory and offline-mode environment shared by the offline prep step and the job worker.

SageMaker jobs run with network isolation, so every model checkpoint must already sit in the
local cache the job mounts from S3. The prep step fills a cache laid out exactly like this one.
"""

from __future__ import annotations

import os
from pathlib import Path

# Environment variable -> sub-directory of the checkpoint root, as read by the TabTune models.
CACHE_SUBDIRS = {
    "HF_HOME": "huggingface",
    "TORCH_HOME": "torch",
    "XDG_CACHE_HOME": "xdg",
    "TABPFN_MODEL_CACHE_DIR": "tabpfn",
    "ILTM_CKPT_DIR": "iltm",
}
OFFLINE_FLAGS = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
                 "HF_HUB_DISABLE_TELEMETRY": "1", "DO_NOT_TRACK": "1"}

# Where the S3 "checkpoints" and "wheelhouse" channels are mounted in an isolated job.
JOB_CHECKPOINT_ROOT = "/opt/ml/processing/input/checkpoints"
JOB_WHEELHOUSE = "/opt/ml/processing/input/wheelhouse"
# Where a job with internet access (network_isolation=False) keeps its own downloads.
ONLINE_CHECKPOINT_ROOT = "/opt/ml/processing/checkpoints"


def cache_env(root: str | Path, *, offline: bool) -> dict[str, str]:
    env = {name: str(Path(root) / sub) for name, sub in CACHE_SUBDIRS.items()}
    if offline:
        env.update(OFFLINE_FLAGS)
    return env


def configure_cache_env(root: str | Path, *, offline: bool) -> dict[str, str]:
    """Point every cache variable at ``root`` (created if absent) and optionally forbid network use."""
    env = cache_env(root, offline=offline)
    for name, value in env.items():
        if name in CACHE_SUBDIRS:
            Path(value).mkdir(parents=True, exist_ok=True)
        os.environ[name] = value
    return env
