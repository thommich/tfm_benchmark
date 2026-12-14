"""Single-model zero-shot execution, used inside one SageMaker Processing job."""

from __future__ import annotations

import gc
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
from .planning import split_masks, split_parts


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
    if model_plan.registry_name == "TabPFN" and importlib.metadata.version("tabtune") == "0.2.1":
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


def _score(pipeline: Any, X: pd.DataFrame, batch: int, positive_index: int) -> np.ndarray:
    """Probabilities of the positive class for every row, validated batch by batch."""
    scores = np.empty(len(X), dtype=np.float64)
    for start in range(0, len(X), batch):
        stop = min(start + batch, len(X))
        probabilities = np.asarray(pipeline.predict_proba(X.iloc[start:stop]))
        if probabilities.shape != (stop - start, 2):
            raise ValueError(f"Bad probability shape {probabilities.shape}; expected {(stop-start, 2)}")
        if not np.isfinite(probabilities).all() or (probabilities < -1e-6).any() or (probabilities > 1 + 1e-6).any():
            raise ValueError("Probabilities contain non-finite or out-of-range values")
        if not np.allclose(probabilities.sum(axis=1), 1, atol=1e-3):
            raise ValueError("Probability rows do not sum to one")
        scores[start:stop] = np.clip(probabilities[:, positive_index], 0.0, 1.0)
    return scores


def _positive_index(pipeline: Any) -> tuple[list[Any], int]:
    order = _class_order(pipeline)
    if len(order) != 2 or set(order) != {0, 1}:
        raise ValueError(f"Expected probability classes [0, 1], found {order!r}")
    return order, order.index(1)


def _build_pipeline(factory: Callable[..., Any], model_plan: ModelPlan, model_params: dict[str, Any],
                    strategy: str, tuning_params: dict[str, Any]) -> Any:
    return factory(
        model_name=model_plan.registry_name,
        task_type="classification",
        tuning_strategy=strategy,
        tuning_params=tuning_params,
        processor_params=model_plan.processor_params,
        model_params=model_params,
        envelope_mode="error",
        license_mode="commercial" if model_plan.commercial_ok else "research",
        validate=True,
    )


def _model_params(model_plan: ModelPlan, pipeline_factory: Callable[..., Any]) -> dict[str, Any]:
    model_params = dict(model_plan.model_params)
    if model_plan.registry_name in {"Mitra", "MitraV2"}:
        model_params["use_pretrained_weights"] = True
    if model_plan.registry_name == "TabPFN" and pipeline_factory is _default_pipeline_factory:
        # The registry licenses v2, while TabTune 0.2.1 defaults to v2.5.
        from tabtune.models.tabpfn.model_loading import resolve_model_path
        model_params["model_path"] = str(resolve_model_path(None, "classifier", version="v2")[0])
    return model_params


def _torch_module(pipeline: Any) -> Any:
    model = getattr(pipeline, "model", None)
    for owner in (model, ):
        for attr in ("model_", "model", "network_", "net_"):
            module = getattr(owner, attr, None)
            if hasattr(module, "named_parameters"):
                return module
        if hasattr(owner, "named_parameters"):
            return owner
    return None


def peft_status(pipeline: Any) -> dict[str, Any]:
    """Count LoRA/trainable parameters. TabTune silently falls back to full fine-tuning if LoRA
    cannot be applied, so a PEFT scenario is only reported when adapters are actually present."""
    module = _torch_module(pipeline)
    if module is None:
        raise ValueError("Cannot inspect the network to verify that LoRA adapters were applied")
    total = trainable = lora = 0
    for name, param in module.named_parameters():
        count = int(param.numel())
        total += count
        if param.requires_grad:
            trainable += count
        if "lora" in name.lower():
            lora += count
    if lora == 0 or trainable >= total:
        raise ValueError("PEFT was requested but no LoRA adapters are active (TabTune fell back to full "
                         "fine-tuning or skipped training); this scenario is not reported as PEFT")
    return {"trainable_params": trainable, "total_params": total, "lora_params": lora,
            "trainable_fraction": round(trainable / total, 6)}


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _es_sample(X: pd.DataFrame, y: pd.Series, maximum: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    """Seeded random early-stop evaluation sample; the natural class mix is kept."""
    if len(X) > maximum:
        keep = np.sort(np.random.default_rng(seed).choice(len(X), maximum, replace=False))
        X, y = X.iloc[keep], y.iloc[keep]
    if y.nunique() != 2:
        raise ValueError("The early-stop evaluation sample must contain both classes")
    return X, y


def execute_peft(df: pd.DataFrame, run_plan: RunPlan, model_plan: ModelPlan, scores_path: Path, *,
                 pipeline_factory: Callable[..., Any] = _default_pipeline_factory,
                 on_phase: Callable[[str], None] | None = None) -> dict[str, Any]:
    """LoRA scenario: fit on pre-early-stop months, pick the epoch count on the early-stop months, score OOT once.

    TabTune has no per-epoch validation hook, so each rung of the epoch ladder is a fresh fit
    (same seed). The best rung stays resident; the others are released.
    """
    started = time.perf_counter()
    cfg = run_plan.config
    parts = split_parts(df, cfg)
    feats, label = model_plan.feature_cols, run_plan.positive_label
    train, es, oot = parts["train"], parts["es"], parts["oot"]
    if not cfg.early_stop_months or not es.any():
        raise ValueError("PEFT needs early-stop months to select epochs without touching OOT")
    X_ref = df.loc[train, feats]
    y_ref = (df.loc[train, cfg.target_col] == label).astype(int)
    X_val = df.loc[oot, feats]
    y_val = (df.loc[oot, cfg.target_col] == label).astype(int)
    seed_everything(cfg.seed)
    X_ref, y_ref = select_context(X_ref, y_ref, model_plan.context_rows, cfg.seed, cfg.context_positive_rate)
    training = model_plan.training
    X_es, y_es = _es_sample(df.loc[es, feats], (df.loc[es, cfg.target_col] == label).astype(int),
                            int(training["es_eval_rows"]), cfg.seed)
    model_params = _model_params(model_plan, pipeline_factory)
    verify = pipeline_factory is _default_pipeline_factory
    batch = model_plan.prediction_batch_rows
    _reset_peaks()
    rungs: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    since_best = 0
    for epochs in training["epoch_ladder"]:
        if on_phase:
            on_phase(f"train_{epochs}_epochs")
        seed_everything(cfg.seed)
        tuning = {**model_plan.tuning_params, "epochs": epochs}
        pipeline = _build_pipeline(pipeline_factory, model_plan, model_params, "peft", tuning)
        t0 = time.perf_counter()
        pipeline.fit(X_ref, y_ref)
        train_seconds = time.perf_counter() - t0
        status = peft_status(pipeline) if verify else {"verified": False}
        order, positive_index = _positive_index(pipeline)
        t1 = time.perf_counter()
        es_auc = float(roc_auc_score(y_es, _score(pipeline, X_es, batch, positive_index)))
        rungs.append({"epochs": epochs, "es_auc": es_auc, "train_seconds": round(train_seconds, 3),
                      "es_seconds": round(time.perf_counter() - t1, 3)})
        if best is None or es_auc > best["es_auc"] + 1e-6:
            if best is not None:
                best["pipeline"] = None
            best = {"pipeline": pipeline, "epochs": epochs, "es_auc": es_auc, "order": order,
                    "positive_index": positive_index, "status": status}
            since_best = 0
        else:
            since_best += 1
            del pipeline
        _free_gpu()
        if since_best >= training["patience"]:
            break
    assert best is not None
    if on_phase:
        on_phase("predict")
    scores = _score(best["pipeline"], X_val, batch, best["positive_index"])
    auc = float(roc_auc_score(y_val, scores))
    checkpoint = (_checkpoint_identity(best["pipeline"], model_plan) if verify else {"resolution": "test_stub"})
    score_frame = pd.DataFrame({cfg.id_col: df.loc[oot, cfg.id_col].to_numpy(),
                                cfg.target_col: df.loc[oot, cfg.target_col].to_numpy(),
                                "score_positive": scores})
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    score_frame.to_parquet(scores_path, index=False)
    if on_phase:
        on_phase("complete")
    n_episodes = int(model_plan.tuning_params.get("n_episodes", 0))
    return {
        "name": model_plan.name, "status": "completed", "auc": auc, "gini": 2 * auc - 1,
        "strategy": "peft", "base_model": model_plan.registry_name, "scored_rows": len(scores),
        "context_rows": len(X_ref), "feature_count": len(feats), "positive_label": label,
        "probability_order": best["order"], "seconds": round(time.perf_counter() - started, 3),
        "scores_file": str(scores_path), "seed": cfg.seed, "commercial_ok": model_plan.commercial_ok,
        "adaptations": list(model_plan.adaptations), "model_params": model_params,
        "tuning_params": model_plan.tuning_params, "processor_params": model_plan.processor_params,
        "weights": model_plan.weights, "checkpoint": checkpoint, "prediction_batch_rows": batch,
        "memory": measured_peaks(),
        "training": {
            "selected_epochs": best["epochs"], "selected_es_auc": best["es_auc"], "rungs": rungs,
            "early_stop_rows": int(es.sum()), "es_eval_rows": len(X_es), "peft": best["status"],
            "train_seconds": round(sum(r["train_seconds"] for r in rungs), 3),
            "total_steps": sum(r["epochs"] for r in rungs) * n_episodes,
            "context_source": "pre_early_stop_months", "fit_rows": len(X_ref),
            "oot_scored_once": True},
    }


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
    if model_plan.strategy == "peft":
        return execute_peft(df, run_plan, model_plan, scores_path,
                            pipeline_factory=pipeline_factory, on_phase=on_phase)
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
    model_params = _model_params(model_plan, pipeline_factory)
    if on_phase:
        on_phase("model_initialization")
    _reset_peaks()
    pipeline = _build_pipeline(pipeline_factory, model_plan, model_params, "inference", model_plan.tuning_params)
    if on_phase:
        on_phase("fit")
    pipeline.fit(X_ref, y_ref)
    checkpoint = _checkpoint_identity(pipeline, model_plan) if pipeline_factory is _default_pipeline_factory else {"resolution": "test_stub"}
    order, positive_index = _positive_index(pipeline)
    if on_phase:
        on_phase("predict")
    batch = model_plan.prediction_batch_rows
    scores = _score(pipeline, X_val, batch, positive_index)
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
        "gini": 2 * auc - 1, "strategy": "inference", "scored_rows": len(scores),
        "context_rows": len(X_ref), "feature_count": len(model_plan.feature_cols),
        "positive_label": run_plan.positive_label, "probability_order": order,
        "seconds": round(time.perf_counter() - started, 3),
        "scores_file": str(scores_path), "seed": cfg.seed,
        "commercial_ok": model_plan.commercial_ok, "adaptations": list(model_plan.adaptations),
        "model_params": model_params, "tuning_params": model_plan.tuning_params,
        "processor_params": model_plan.processor_params, "weights": model_plan.weights,
        "checkpoint": checkpoint, "prediction_batch_rows": batch, "memory": measured_peaks(),
    }
