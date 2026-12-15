"""Public, optional SageMaker Processing API.

Importing this module never loads the SageMaker SDK or a model checkpoint.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .models import BenchmarkConfig, CloudBenchmarkResult, SageMakerConfig, SageMakerPlan


def plan_sagemaker_baseline(df: pd.DataFrame, config: BenchmarkConfig,
                            cloud_config: SageMakerConfig, calibration=None) -> SageMakerPlan:
    """Build an inspectable CPU-only plan without uploading data or creating jobs.

    ``calibration`` is a ``calibration.json`` written by an earlier run (or its records);
    measured peaks replace the analytic memory estimate for models that have them.
    """
    from .cloud_planning import build_cloud_plan
    return build_cloud_plan(df, config, cloud_config, calibration)


def save_plan(plan: SageMakerPlan, path: str | Path) -> Path:
    """Write the plan as an editable JSON file; see ``load_plan`` for the editable fields."""
    from .plan_io import save_plan as _save
    return _save(plan, Path(path))


def load_plan(path: str | Path, *, refresh_prices: bool = True) -> SageMakerPlan:
    """Read a (possibly edited) plan file, validate the edits and re-seal its identity."""
    from .plan_io import load_plan as _load
    return _load(Path(path), refresh_prices=refresh_prices)


def run_sagemaker_baseline(df: pd.DataFrame, cloud_plan: SageMakerPlan,
                            output_dir: str | Path) -> CloudBenchmarkResult:
    """Stage a reviewed snapshot and schedule GPU Processing jobs."""
    from .cloud_runtime import launch_run
    return launch_run(df, cloud_plan, Path(output_dir))


def resume_sagemaker_baseline(run_uri: str, output_dir: str | Path) -> CloudBenchmarkResult:
    """Reconcile a staged run and continue it without duplicate submissions."""
    from .cloud_runtime import resume_run
    return resume_run(run_uri, Path(output_dir))


def prepare_offline_assets(assets_uri: str, image_uri: str, **kwargs):
    """Stage the wheelhouse and model checkpoints that network-isolated jobs need (run with internet).

    See ``tabtune_baseline.offline_assets``; also available as
    ``python -m tabtune_baseline.offline_assets prepare --assets-uri ... --image-uri ...``.
    """
    from .offline_assets import prepare_offline_assets as _prepare
    return _prepare(assets_uri, image_uri, **kwargs)
