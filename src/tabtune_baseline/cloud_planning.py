"""CPU-only planning against declared Processing resources, never Studio hardware."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd

from .models import (BenchmarkConfig, CloudModelPlan, SageMakerConfig,
                     SageMakerPlan, new_cloud_run_id)
from .planning import _assemble_plan, _validate_config, resolve_seed, split_masks
from .cloud_catalog import processing_catalog, suitable_candidates
from .cloud_estimate import estimate_model_resources, load_calibration

GIB = 1024 ** 3


def _remote_profile(df: pd.DataFrame, features: list[str], train: Any, valid: Any) -> dict[str, Any]:
    dtype_counts: dict[str, int] = {}
    for dtype in df[features].dtypes:
        kind = ("numeric" if pd.api.types.is_numeric_dtype(dtype) else
                "datetime" if pd.api.types.is_datetime64_any_dtype(dtype) else "categorical_or_text")
        dtype_counts[kind] = dtype_counts.get(kind, 0) + 1
    size = int(df.memory_usage(index=True, deep=True).sum())
    reference_row_bytes = max(1, int(df.loc[train, features].memory_usage(index=True, deep=True).sum()
                                     / int(train.sum())))
    return {
        "rows": len(df), "reference_rows": int(train.sum()), "validation_rows": int(valid.sum()),
        "features": len(features), "dtypes": dtype_counts,
        "missing_cells": int(df[features].isna().sum().sum()), "dataframe_bytes": size,
        "reference_row_bytes": reference_row_bytes,
        # Planning headroom is a logical envelope, not an observation of the Studio host.
        "cpu_count": None, "ram_total_bytes": 1024 * GIB,
        "ram_available_bytes": 1024 * GIB, "scratch_free_bytes": 1024 * GIB,
        "gpu": {"available": True, "name": "candidate Processing GPU", "vram_bytes": 80 * GIB},
        "planning_resource": "remote_candidate_envelope",
    }


MIN_FIT_CONTEXT = 1_000


def _estimate(profile, item, config, calibration):
    return estimate_model_resources(profile, item.context_rows, len(item.feature_cols),
                                    item.prediction_batch_rows, item.name, model_params=item.model_params,
                                    safety_factor=config.memory_safety_factor, calibration=calibration)


def _fit_contexts(baseline, profile, cloud, catalog, source, priced_at, calibration) -> None:
    """Shrink each model's context until some priced GPU fits it, then apply the limits policy."""
    config = baseline.config
    for item in baseline.models:
        if item.status != "ready":
            continue
        original = item.context_rows
        while item.context_rows > MIN_FIT_CONTEXT:
            estimate = _estimate(profile, item, config, calibration)
            if suitable_candidates(estimate, cloud, catalog, source, priced_at):
                break
            if item.name == "TabICLv2" and item.model_params.get("batch_size", 8) > 1:
                # Ensemble members are independent: fewer in flight saves VRAM without changing results.
                item.model_params["batch_size"] = max(1, item.model_params.get("batch_size", 8) // 2)
                item.adaptations.append(f"Ensemble batch_size -> {item.model_params['batch_size']} to fit GPU memory")
                continue
            item.context_rows //= 2
        if item.context_rows < original:
            item.adaptations.append(f"Context reduced to fit the largest priced GPU: {original} -> {item.context_rows}")
    ready = [m for m in baseline.models if m.status == "ready"]
    if config.limits_policy == "harmonize" and ready:
        common = min(m.context_rows for m in ready)
        for item in ready:
            if item.context_rows != common:
                item.adaptations.append(f"Common context for comparability: {item.context_rows} -> {common}")
                item.context_rows = common
    elif config.limits_policy == "exclude_limited" and config.target_context_rows:
        for item in ready:
            if item.context_rows < config.target_context_rows:
                item.status = "excluded"
                item.reason = (f"Only {item.context_rows} context rows fit; below target_context_rows="
                               f"{config.target_context_rows} (limits_policy=exclude_limited)")


def build_cloud_plan(df: pd.DataFrame, config: BenchmarkConfig,
                     cloud: SageMakerConfig, calibration: Any = None) -> SageMakerPlan:
    config = resolve_seed(config)
    records = load_calibration(calibration)
    features, positive, negative = _validate_config(df, config)
    train, valid, source, cutoff = split_masks(df, config)
    profile = _remote_profile(df, features, train, valid)
    profile["calibration"] = records
    baseline = _assemble_plan(df, config, features, positive, negative,
                              train, valid, source, cutoff, profile)
    catalog, price_source, priced_at = processing_catalog(cloud)
    _fit_contexts(baseline, profile, cloud, catalog, price_source, priced_at, records)
    models: list[CloudModelPlan] = []
    for item in baseline.models:
        estimate = _estimate(profile, item, config, records) if item.status == "ready" else {}
        candidates = suitable_candidates(estimate, cloud, catalog, price_source, priced_at) if estimate else []
        reasons = [item.reason] if item.reason else []
        if item.status == "ready" and not candidates:
            reasons.append("No priced sa-east-1 Processing GPU meets estimated RAM, per-GPU VRAM and EBS needs")
        models.append(CloudModelPlan(name=item.name, estimate=estimate, candidates=candidates,
                                     unavailable_reasons=reasons,
                                     recommended_instance=candidates[0].instance_type if candidates else None))
    plan = SageMakerPlan(run_id=new_cloud_run_id(), baseline=baseline, cloud=cloud,
                         models=models, created_utc=datetime.now(timezone.utc).isoformat())
    plan.identity = plan.compute_identity()
    return plan
