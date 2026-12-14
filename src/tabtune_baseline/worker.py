"""Single-model zero-shot execution, used inside one SageMaker Processing job."""

from __future__ import annotations

import hashlib
import importlib.metadata
import random
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .models import ModelPlan, RunPlan
from .planning import split_masks


def select_context(X: pd.DataFrame, y: pd.Series, maximum: int, seed: int,
                   positive_rate: float | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Select a seeded, class-aware reference context without touching the OOT sample.

    By default the class mix of the reference data is preserved. With ``positive_rate``
    (for very rare defaults) the context is enriched to that share of positives, limited
    by the positives available; the remainder are sampled negatives.
    """
    if len(X) <= maximum:
        return X, y
    if maximum < 2:
        raise ValueError("Context needs at least two rows")
    labels = pd.unique(y)
    if len(labels) != 2:
        raise ValueError("Context selection needs two classes")
    pos_label = 1 if 1 in set(labels) else labels[0]
    neg_label = next(label for label in labels if label != pos_label)
    n_pos_avail = int((y == pos_label).sum())
    n_neg_avail = len(y) - n_pos_avail
    share = positive_rate if positive_rate is not None else n_pos_avail / len(y)
    n_pos = max(1, min(n_pos_avail, maximum - 1, round(maximum * share)))
    n_neg = maximum - n_pos
    if n_neg > n_neg_avail:
        n_neg = n_neg_avail
        n_pos = min(n_pos_avail, maximum - n_neg)
    if n_pos < 1 or n_neg < 1:
        raise ValueError("Cannot select a two-class context of the requested size")
    rng = np.random.default_rng(seed)
    positions = np.concatenate([
        rng.choice(np.flatnonzero((y == label).to_numpy()), size=n, replace=False)
        for label, n in ((pos_label, n_pos), (neg_label, n_neg))
    ])
    positions.sort()
    return X.iloc[positions], y.iloc[positions]


def _reset_peaks() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def measured_peaks() -> dict[str, float | None]:
    """Peak GPU memory (allocated and reserved by PyTorch) and host RSS, for calibration."""
    import resource
    out: dict[str, float | None] = {
        "peak_host_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2, 3),
        "peak_vram_allocated_gib": None, "peak_vram_reserved_gib": None, "gpu_total_gib": None}
    try:
        import torch
        if torch.cuda.is_available():
            out.update(peak_vram_allocated_gib=round(torch.cuda.max_memory_allocated() / 1024**3, 3),
                       peak_vram_reserved_gib=round(torch.cuda.max_memory_reserved() / 1024**3, 3),
                       gpu_total_gib=round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 3))
    except Exception:
        pass
    return out


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _class_order(pipeline: Any) -> list[Any]:
    processor = getattr(pipeline, "processor", None)
    custom = getattr(processor, "custom_preprocessor_", None)
    for owner in (custom, processor, getattr(pipeline, "model", None), pipeline):
        encoder = getattr(owner, "label_encoder_", None)
        if encoder is not None and hasattr(encoder, "classes_"):
            return list(encoder.classes_)
        classes = getattr(owner, "classes_", None)
        if classes is not None:
            return list(classes)
    raise ValueError("Cannot verify the pipeline's probability class order")


def _default_pipeline_factory(**kwargs: Any) -> Any:
    from tabtune import TabularPipeline
    return TabularPipeline(**kwargs)


def _checkpoint_identity(pipeline: Any, model_plan: ModelPlan) -> dict[str, Any]:
    """Record the resolved local checkpoint when TabTune exposes its path."""
    identity: dict[str, Any] = {"declared_source": model_plan.weights, "resolution": "unavailable"}
    model = getattr(pipeline, "model", None)
    if model is None:
        return identity
    for attr in ("checkpoint_version", "model_version", "checkpoint_revision"):
        value = getattr(model, attr, None)
        if isinstance(value, (str, int, float)):
            identity[attr] = str(value)
    candidates = [getattr(model, attr, None) for attr in
                  ("checkpoint_path", "model_path_", "checkpoint_file", "model_path")]
    if model_plan.name == "TabPFN" and importlib.metadata.version("tabtune") == "0.2.1":
        try:
            from tabtune.models.tabpfn.model_loading import resolve_model_path
            candidates.insert(0, resolve_model_path(None, "classifier", version="v2")[0])
        except Exception:
            pass
    for candidate in candidates:
        if not isinstance(candidate, (str, Path)) or str(candidate) == "auto":
            continue
        path = Path(candidate)
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            identity.update({"resolution": "local_file", "path": str(path),
                             "sha256": digest.hexdigest(), "size_bytes": path.stat().st_size})
            break
        if isinstance(candidate, str):
            identity["reported_reference"] = candidate
    return identity


def execute_model(
    df: pd.DataFrame,
    run_plan: RunPlan,
    model_plan: ModelPlan,
    scores_path: Path,
    *,
    pipeline_factory: Callable[..., Any] = _default_pipeline_factory,
    on_phase: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run one model, preserving every validation row in the score artifact."""
    if model_plan.status != "ready":
        raise ValueError(f"Model {model_plan.name} is not ready")
    started = time.perf_counter()
    cfg = run_plan.config
    train, valid, _, _ = split_masks(df, cfg)
    X_ref = df.loc[train, model_plan.feature_cols]
    y_ref = (df.loc[train, cfg.target_col] == run_plan.positive_label).astype(int)
    X_val = df.loc[valid, model_plan.feature_cols]
    y_val = (df.loc[valid, cfg.target_col] == run_plan.positive_label).astype(int)
    seed_everything(cfg.seed)
    X_ref, y_ref = select_context(X_ref, y_ref, model_plan.context_rows, cfg.seed,
                                  cfg.context_positive_rate)
    model_params = dict(model_plan.model_params)
    if model_plan.name in {"Mitra", "MitraV2"}:
        model_params["use_pretrained_weights"] = True
    if model_plan.name == "TabPFN" and pipeline_factory is _default_pipeline_factory:
        # The registry licenses v2, while TabTune 0.2.1 defaults to v2.5.
        from tabtune.models.tabpfn.model_loading import resolve_model_path
        model_params["model_path"] = str(resolve_model_path(None, "classifier", version="v2")[0])
    if on_phase:
        on_phase("model_initialization")
    _reset_peaks()
    pipeline = pipeline_factory(
        model_name=model_plan.name,
        task_type="classification",
        tuning_strategy="inference",
        tuning_params=model_plan.tuning_params,
        processor_params=model_plan.processor_params,
        model_params=model_params,
        envelope_mode="error",
        license_mode="commercial" if model_plan.commercial_ok else "research",
        validate=True,
    )
    if on_phase:
        on_phase("fit")
    pipeline.fit(X_ref, y_ref)
    checkpoint = _checkpoint_identity(pipeline, model_plan) if pipeline_factory is _default_pipeline_factory else {"resolution": "test_stub"}
    order = _class_order(pipeline)
    if len(order) != 2 or set(order) != {0, 1}:
        raise ValueError(f"Expected probability classes [0, 1], found {order!r}")
    positive_index = order.index(1)
    scores = np.empty(len(X_val), dtype=np.float64)
    if on_phase:
        on_phase("predict")
    batch = model_plan.prediction_batch_rows
    for start in range(0, len(X_val), batch):
        stop = min(start + batch, len(X_val))
        probabilities = np.asarray(pipeline.predict_proba(X_val.iloc[start:stop]))
        if probabilities.shape != (stop - start, 2):
            raise ValueError(f"Bad probability shape {probabilities.shape}; expected {(stop-start, 2)}")
        if not np.isfinite(probabilities).all() or (probabilities < -1e-6).any() or (probabilities > 1 + 1e-6).any():
            raise ValueError("Probabilities contain non-finite or out-of-range values")
        if not np.allclose(probabilities.sum(axis=1), 1, atol=1e-3):
            raise ValueError("Probability rows do not sum to one")
        scores[start:stop] = np.clip(probabilities[:, positive_index], 0.0, 1.0)
    auc = float(roc_auc_score(y_val, scores))
    score_frame = pd.DataFrame({
        cfg.id_col: df.loc[valid, cfg.id_col].to_numpy(),
        cfg.target_col: df.loc[valid, cfg.target_col].to_numpy(),
        "score_positive": scores,
    })
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    score_frame.to_parquet(scores_path, index=False)
    if on_phase:
        on_phase("complete")
    return {
        "name": model_plan.name, "status": "completed", "auc": auc,
        "gini": 2 * auc - 1, "scored_rows": len(scores),
        "context_rows": len(X_ref), "feature_count": len(model_plan.feature_cols),
        "positive_label": run_plan.positive_label, "probability_order": order,
        "seconds": round(time.perf_counter() - started, 3),
        "scores_file": str(scores_path), "seed": cfg.seed,
        "commercial_ok": model_plan.commercial_ok, "adaptations": list(model_plan.adaptations),
        "model_params": model_params, "tuning_params": model_plan.tuning_params,
        "processor_params": model_plan.processor_params, "weights": model_plan.weights,
        "checkpoint": checkpoint, "prediction_batch_rows": batch, "memory": measured_peaks(),
    }
