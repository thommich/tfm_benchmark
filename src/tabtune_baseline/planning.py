"""Time-aware validation, profiling, and comparability-aware model planning.

Everything here is CPU-only: planning never loads or downloads a checkpoint.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import secrets
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from .models import BenchmarkConfig, ModelPlan, POLICY_VERSION, RunPlan
from . import peft as peft_mod

LIMIT_POLICIES = ("per_model", "harmonize", "exclude_limited")
MI_BINS = 20
MI_MAX_CATEGORIES = 50
MI_MAX_ROWS = 300_000
MIN_CONTEXT_POSITIVES = 100


def dataframe_fingerprint(df: pd.DataFrame) -> str:
    """Hash values, column names, dtypes and row order without copying the frame."""
    try:
        row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy()
    except TypeError as exc:
        raise ValueError("Dataframe contains values that cannot be fingerprinted") from exc
    digest = hashlib.sha256()
    digest.update(repr([(str(c), str(t)) for c, t in df.dtypes.items()]).encode())
    digest.update(row_hashes.tobytes())
    return digest.hexdigest()


def _native(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def resolve_seed(config: BenchmarkConfig) -> BenchmarkConfig:
    """Draw a random seed once; it is stored in the plan, manifest and report."""
    return config if config.seed is not None else replace(config, seed=secrets.randbelow(2**31 - 1))


def _validate_config(df: pd.DataFrame, config: BenchmarkConfig) -> tuple[list[str], Any, Any]:
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Provide a nonempty pandas DataFrame")
    if not df.columns.is_unique:
        raise ValueError("Dataframe column names must be unique")
    required = [config.id_col, config.target_col, config.time_col]
    if config.baseline_score_col:
        required.append(config.baseline_score_col)
    missing = [col for col in required if col not in df]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if df[config.id_col].isna().any() or df[config.id_col].duplicated().any():
        raise ValueError("ID values must be non-null and unique per row")
    if df[config.target_col].isna().any():
        raise ValueError("Target values must be non-null")
    labels = list(pd.unique(df[config.target_col]))
    if len(labels) != 2:
        raise ValueError(f"Binary classification needs exactly two target labels; found {len(labels)}")
    positive = config.positive_label
    if positive is None:
        if any(type(_native(label)) is bool and _native(label) is True for label in labels):
            positive = True
        elif any(type(_native(label)) is int and label == 1 for label in labels):
            positive = 1
        else:
            raise ValueError("Set positive_label; automatic inference is limited to 1/True")
    matches = [label for label in labels if label == positive]
    if len(matches) != 1:
        raise ValueError(f"positive_label={positive!r} does not identify exactly one target label")
    positive = _native(matches[0])
    negative = _native(next(label for label in labels if label != positive))
    excluded = {config.id_col, config.target_col, config.time_col, config.baseline_score_col}
    features = list(config.feature_cols) if config.feature_cols is not None else [c for c in df if c not in excluded]
    if not features or len(features) != len(set(features)):
        raise ValueError("feature_cols must contain unique feature names and at least one feature")
    if any(f not in df or f in excluded for f in features):
        raise ValueError("feature_cols contains a missing or reserved column")
    if config.prediction_batch_rows < 1:
        raise ValueError("prediction_batch_rows must be positive")
    if config.oot_months < 1 or config.early_stop_months < 0 or config.cv_folds < 0:
        raise ValueError("oot_months must be >= 1; early_stop_months and cv_folds must be >= 0")
    if config.limits_policy not in LIMIT_POLICIES:
        raise ValueError(f"limits_policy must be one of {LIMIT_POLICIES}")
    if config.target_context_rows is not None and config.target_context_rows < 2:
        raise ValueError("target_context_rows must be at least 2")
    if config.context_positive_rate is not None and not 0 < config.context_positive_rate < 1:
        raise ValueError("context_positive_rate must be between 0 and 1")
    if config.memory_safety_factor < 1.0:
        raise ValueError("memory_safety_factor must be >= 1")
    if config.peft_models is not None and not config.include_peft:
        raise ValueError("peft_models needs include_peft=True")
    if config.include_peft and config.early_stop_months < 1:
        raise ValueError("include_peft needs early_stop_months >= 1 (epochs are selected before OOT)")
    if config.bootstrap_samples < 0:
        raise ValueError("bootstrap_samples must be >= 0")
    return features, positive, negative


def month_periods(df: pd.DataFrame, config: BenchmarkConfig) -> pd.Series:
    try:
        dates = pd.to_datetime(df[config.time_col], errors="raise", utc=True)
    except Exception as exc:
        raise ValueError("time_col contains invalid timestamps") from exc
    if dates.isna().any():
        raise ValueError("time_col contains missing timestamps")
    return dates.dt.tz_localize(None).dt.to_period("M")


def split_parts(df: pd.DataFrame, config: BenchmarkConfig) -> dict[str, Any]:
    """Out-of-time split by calendar month.

    OOT = latest ``oot_months``; ES = the ``early_stop_months`` right before it;
    train = everything older. Foundation models use train + ES as reference data.
    """
    months = month_periods(df, config)
    latest = months.max()
    oot_start = latest - (config.oot_months - 1)
    es_start = oot_start - config.early_stop_months
    oot = (months >= oot_start).to_numpy()
    es = ((months >= es_start) & (months < oot_start)).to_numpy()
    train = (months < es_start).to_numpy()
    if not train.any() or not oot.any():
        raise ValueError("The time span must leave reference months before the OOT months")
    if config.early_stop_months and not es.any():
        raise ValueError("early_stop_months selects no rows")
    checks = [("reference", train | es), ("OOT", oot)]
    if config.early_stop_months:
        checks += [("training", train), ("early-stopping", es)]
    for name, mask in checks:
        if df.loc[mask, config.target_col].nunique() != 2:
            raise ValueError(f"The {name} sample must contain both target classes")
    return {"train": train, "es": es, "reference": train | es, "oot": oot, "months": months,
            "oot_start": str(oot_start), "es_start": str(es_start) if config.early_stop_months else None}


def split_masks(df: pd.DataFrame, config: BenchmarkConfig) -> tuple[np.ndarray, np.ndarray, str, str | None]:
    """Return disjoint reference/OOT masks and the first OOT month."""
    parts = split_parts(df, config)
    return parts["reference"], parts["oot"], "time", parts["oot_start"]


def expanding_window_folds(df: pd.DataFrame, config: BenchmarkConfig, n_folds: int | None = None
                           ) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window CV over the pre-OOT months: fold k trains on all months before block k."""
    n_folds = config.cv_folds if n_folds is None else n_folds
    parts = split_parts(df, config)
    months = parts["months"][parts["reference"]]
    unique = sorted(months.unique())
    if n_folds < 1 or len(unique) < n_folds + 1:
        raise ValueError("Not enough pre-OOT months for the requested expanding-window folds")
    blocks = np.array_split(np.arange(len(unique)), n_folds + 1)[1:]
    all_months = parts["months"]
    folds = []
    for block in blocks:
        start, stop = unique[block[0]], unique[block[-1]]
        folds.append(((all_months < start).to_numpy() & parts["reference"],
                      ((all_months >= start) & (all_months <= stop)).to_numpy() & parts["reference"]))
    return folds


def _profile(df: pd.DataFrame, features: list[str], train: np.ndarray, valid: np.ndarray) -> dict[str, Any]:
    dtype_counts: dict[str, int] = {}
    for dtype in df[features].dtypes:
        kind = ("numeric" if pd.api.types.is_numeric_dtype(dtype) else
                "datetime" if pd.api.types.is_datetime64_any_dtype(dtype) else "categorical_or_text")
        dtype_counts[kind] = dtype_counts.get(kind, 0) + 1
    return {
        "rows": len(df), "reference_rows": int(train.sum()), "validation_rows": int(valid.sum()),
        "features": len(features), "dtypes": dtype_counts,
        "missing_cells": int(df[features].isna().sum().sum()),
        "dataframe_bytes": int(df.memory_usage(index=True, deep=True).sum()),
        "reference_row_bytes": max(1, int(df.loc[train, features].memory_usage(index=True, deep=True).sum()
                                          / int(train.sum()))),
    }


def _codes(series: pd.Series) -> np.ndarray:
    """Comparable discrete codes for every dtype; missing values get their own bin."""
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.astype("float").fillna(-1).to_numpy().astype(np.int64) + 1
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        series = series.astype("int64").where(series.notna())
    if pd.api.types.is_numeric_dtype(series.dtype) or pd.api.types.is_datetime64_any_dtype(series.dtype):
        data = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)
        try:
            binned = pd.qcut(data, MI_BINS, duplicates="drop")
            return binned.cat.codes.to_numpy().astype(np.int64) + 1
        except ValueError:
            return data.notna().to_numpy().astype(np.int64)
    text = series.astype("string").fillna("<missing>")
    top = text.value_counts().head(MI_MAX_CATEGORIES - 1).index
    return pd.factorize(text.where(text.isin(top), "<other>"))[0].astype(np.int64)


def _mutual_information(codes: np.ndarray, y: np.ndarray) -> float:
    """Plug-in MI between a binned feature and a binary label (same estimator for all dtypes)."""
    n_codes = int(codes.max()) + 1
    joint = np.bincount(codes * 2 + y, minlength=n_codes * 2).reshape(n_codes, 2).astype(float)
    joint /= joint.sum()
    px, py = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nonzero = joint > 0
    return float((joint[nonzero] * np.log(joint[nonzero] / (px @ py)[nonzero])).sum())


def feature_scores(X: pd.DataFrame, y: pd.Series, seed: int) -> dict[str, float]:
    """Univariate supervised MI on reference rows only (capped sample, class-preserving)."""
    y_binary = pd.factorize(y)[0].astype(np.int64)
    if len(X) > MI_MAX_ROWS:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(X), MI_MAX_ROWS, replace=False))
        X, y_binary = X.iloc[keep], y_binary[keep]
    return {col: _mutual_information(_codes(X[col]), y_binary) for col in X}


def _rank_features(features: list[str], scores: dict[str, float]) -> dict[str, int]:
    order = sorted(features, key=lambda col: (-scores[col], features.index(col)))
    return {col: rank for rank, col in enumerate(order)}


def _eligibility(spec: Any, config: BenchmarkConfig) -> tuple[str, str] | None:
    if spec.name.upper() == "XRFM":
        return "excluded", "Trains from scratch even in TabTune inference mode"
    if spec.name in config.exclude_models:
        return "excluded", "Excluded by the user (exclude_models)"
    if spec.license.commercial_use_ok is not True and not config.include_noncommercial:
        return "excluded", "Weight license is not explicitly commercial-safe (set include_noncommercial=True to report it)"
    if "inference" not in spec.classification_strategies:
        return "excluded", "No binary-classification inference strategy"
    if spec.envelope.max_classes is not None and spec.envelope.max_classes < 2:
        return "excluded", "Checkpoint cannot represent both classes"
    return None


def _row_cap(env: Any, n_features: int, reference_rows: int, target: int | None) -> int:
    caps = [reference_rows]
    if target:
        caps.append(target)
    if env.max_rows:
        caps.append(env.max_rows)
    if env.max_cells:
        caps.append(env.max_cells // max(1, n_features))
    return min(caps)


def _limits_row(spec: Any, n_features: int, reference_rows: int, config: BenchmarkConfig) -> dict[str, Any]:
    env = spec.envelope
    feats = min(n_features, env.max_features) if env.max_features else n_features
    return {"name": spec.name, "max_features": env.max_features, "max_rows": env.max_rows,
            "max_cells": env.max_cells, "usable_features": feats,
            "usable_context_rows": _row_cap(env, feats, reference_rows, config.target_context_rows),
            "commercial_ok": spec.license.commercial_use_ok is True}


def _plan_model(spec: Any, features: list[str], context_rows: int, valid_rows: int,
                profile: dict[str, Any], config: BenchmarkConfig, pos_rate: float) -> ModelPlan:
    item = ModelPlan(name=spec.name, status="ready", license=spec.license.name,
                     license_url=spec.license.url,
                     attribution_required=spec.license.requires_attribution,
                     commercial_ok=spec.license.commercial_use_ok is True,
                     weights=spec.weights, feature_cols=list(features),
                     context_rows=context_rows, validation_rows=valid_rows,
                     prediction_batch_rows=config.prediction_batch_rows)
    if not item.commercial_ok:
        item.adaptations.append("NOT LICENSED FOR COMMERCIAL USE: research comparison only, do not deploy")
    if item.context_rows < 2:
        item.status, item.reason = "excluded", "No valid two-class context fits the declared envelope"
        return item
    gpu = profile["gpu"]
    item.tuning_params = {"device": "cuda" if gpu.get("available") else "cpu"}
    if spec.name == "TabICLv2":
        limited = gpu.get("vram_bytes", 0) < 8 * 1024**3
        item.model_params = {"n_estimators": 4 if limited else 8, "batch_size": 4 if limited else 8}
        if item.context_rows > 100_000:
            item.model_params.update({"kv_cache": True, "offload_mode": "auto"})
            item.adaptations.append("TabICLv2 KV cache offloading enabled")
    if spec.name in {"Mitra", "MitraV2"}:
        # TabTune's "auto" mode silently substitutes random weights on download failure.
        item.model_params["use_pretrained_weights"] = True
    from tabtune.registry import check_envelope
    try:
        check_envelope(spec, n_rows=item.context_rows, n_features=len(item.feature_cols), n_classes=2, mode="error")
    except Exception as exc:
        item.status, item.reason = "excluded", str(exc)
    return item


def plan_models(df: pd.DataFrame, config: BenchmarkConfig, features: list[str], train: np.ndarray,
                valid: np.ndarray, profile: dict[str, Any], specs: list[Any],
                positive: Any) -> tuple[list[ModelPlan], list[dict[str, Any]], list[str]]:
    """Apply the limits policy; return model plans, the limits table and the common feature list."""
    reference_rows = int(train.sum())
    valid_rows = int(valid.sum())
    eligible = {s.name: s for s in specs if _eligibility(s, config) is None}
    table = [_limits_row(s, len(features), reference_rows, config) for s in eligible.values()]
    chosen: dict[str, tuple[list[str], int]] = {}
    skip: dict[str, str] = {}
    n_features = len(features)
    caps = {s.name: s.envelope.max_features for s in eligible.values() if s.envelope.max_features}
    scores = None
    if config.limits_policy == "exclude_limited":
        for name, cap in caps.items():
            if cap < n_features:
                skip[name] = f"Needs at most {cap} of {n_features} features; excluded by limits_policy=exclude_limited"
    if config.limits_policy == "harmonize":
        common_n = min([n_features, *caps.values()])
    else:
        common_n = n_features
    needs_ranking = common_n < n_features or (config.limits_policy == "per_model" and caps and min(caps.values()) < n_features)
    if needs_ranking:
        scores = feature_scores(df.loc[train, features], df.loc[train, config.target_col], config.seed)
        rank = _rank_features(features, scores)
    for name, spec in eligible.items():
        if name in skip:
            continue
        count = common_n if config.limits_policy == "harmonize" else min(n_features, caps.get(name, n_features))
        selected = features if count >= n_features else sorted(sorted(features, key=rank.get)[:count], key=features.index)
        context = _row_cap(spec.envelope, len(selected), reference_rows, config.target_context_rows)
        if (config.limits_policy == "exclude_limited" and config.target_context_rows
                and context < config.target_context_rows):
            skip[name] = (f"Context limit {context} is below target_context_rows="
                          f"{config.target_context_rows}; excluded by limits_policy=exclude_limited")
            continue
        chosen[name] = (selected, context)
    if config.limits_policy == "harmonize" and chosen:
        common_context = min(context for _, context in chosen.values())
        chosen = {name: (selected, common_context) for name, (selected, _) in chosen.items()}
    pos_rate = float((df.loc[train, config.target_col] == positive).mean())
    models: list[ModelPlan] = []
    for spec in specs:
        reason = _eligibility(spec, config)
        if reason is None and spec.name in skip:
            reason = ("excluded", skip[spec.name])
        if reason is not None:
            models.append(ModelPlan(name=spec.name, status=reason[0], reason=reason[1], license=spec.license.name,
                                    license_url=spec.license.url, weights=spec.weights,
                                    attribution_required=spec.license.requires_attribution,
                                    commercial_ok=spec.license.commercial_use_ok is True,
                                    feature_cols=[], validation_rows=valid_rows))
            continue
        selected, context = chosen[spec.name]
        item = _plan_model(spec, selected, context, valid_rows, profile, config, pos_rate)
        if len(selected) < n_features:
            item.adaptations.append(
                f"Supervised reference-only feature selection: {n_features} -> {len(selected)}"
                + (" (common subset for all models and the GBM)" if config.limits_policy == "harmonize" else ""))
        if context < reference_rows:
            rate = config.context_positive_rate or pos_rate
            expected = int(context * rate)
            item.adaptations.append(
                f"Class-aware reference context: {reference_rows} -> {context}; OOT unchanged"
                f" (about {expected} positives)")
            if expected < MIN_CONTEXT_POSITIVES:
                item.adaptations.append(
                    f"WARNING: only about {expected} positives in context; consider context_positive_rate")
        models.append(item)
    return models, table, (features if common_n >= n_features else sorted(
        sorted(features, key=rank.get)[:common_n], key=features.index))


def plan_peft_models(df: pd.DataFrame, config: BenchmarkConfig, models: list[ModelPlan],
                     specs: list[Any], parts: dict[str, Any]) -> list[ModelPlan]:
    """One ``<model>+peft`` scenario per ready zero-shot model that TabTune can LoRA-tune.

    Adapters and context use the pre-early-stop months only; the early-stop months select
    the epoch count; OOT is untouched. Same features as the zero-shot model.
    """
    by_name = {s.name: s for s in specs}
    train_only = int(parts["train"].sum())
    out: list[ModelPlan] = []
    for base in models:
        spec = by_name.get(base.name)
        support = peft_mod.peft_support(base.name, config) if spec is not None else None
        if support is None or "peft" not in spec.classification_strategies or base.status != "ready":
            continue
        item = ModelPlan(
            name=peft_mod.peft_name(base.name), status="ready", license=base.license, license_url=base.license_url,
            attribution_required=base.attribution_required, commercial_ok=base.commercial_ok,
            weights=base.weights, feature_cols=list(base.feature_cols),
            context_rows=min(base.context_rows, train_only), validation_rows=base.validation_rows,
            model_params=dict(base.model_params), processor_params=dict(base.processor_params),
            prediction_batch_rows=base.prediction_batch_rows, adaptations=list(base.adaptations),
            strategy="peft", base_model=base.name)
        tuning, training = peft_mod.propose_training(item.context_rows)
        item.tuning_params = {**base.tuning_params, **tuning}
        item.training = training
        item.adaptations.append(
            "PEFT (LoRA): adapters fitted on pre-early-stop months only; epochs chosen on the early-stop months; "
            "OOT scored once")
        if support == "experimental":
            item.adaptations.append("EXPERIMENTAL PEFT in TabTune: LoRA may be skipped (the run then fails, "
                                    "it is never reported as PEFT)")
        if item.context_rows < 2:
            item.status, item.reason = "excluded", "Too few pre-early-stop rows for a PEFT context"
        out.append(item)
    return out


def _assemble_plan(df: pd.DataFrame, config: BenchmarkConfig, features: list[str],
                   positive: Any, negative: Any, train: np.ndarray, valid: np.ndarray,
                   source: str, cutoff: str | None, profile: dict[str, Any]) -> RunPlan:
    from tabtune.registry import list_models
    specs = list_models()
    models, table, common = plan_models(df, config, features, train, valid, profile, specs, positive)
    if config.include_peft:
        models.extend(plan_peft_models(df, config, models, specs, split_parts(df, config)))
    profile["limits"] = table
    profile["common_features"] = common
    profile["target_counts"] = {str(k): int(v) for k, v in df[config.target_col].value_counts().items()}
    profile["reference_target_counts"] = {str(k): int(v) for k, v in df.loc[train, config.target_col].value_counts().items()}
    profile["validation_target_counts"] = {str(k): int(v) for k, v in df.loc[valid, config.target_col].value_counts().items()}
    parts = split_parts(df, config)
    profile["split"] = {"oot_start": parts["oot_start"], "early_stop_start": parts["es_start"],
                        "train_rows": int(parts["train"].sum()), "early_stop_rows": int(parts["es"].sum()),
                        "oot_rows": int(parts["oot"].sum())}
    profile["tabtune_version"] = importlib.metadata.version("tabtune")
    profile["pandas_version"] = pd.__version__
    return RunPlan(config=config, fingerprint=dataframe_fingerprint(df),
                   positive_label=positive, negative_label=negative,
                   feature_cols=features, split_source=source, cutoff=cutoff,
                   train_rows=int(train.sum()), validation_rows=int(valid.sum()),
                   profile=profile, models=models)


def validate_plan(df: pd.DataFrame, plan: RunPlan) -> None:
    """Reject a plan whose data, split, registry or eligibility drifted since planning."""
    if plan.policy_version != POLICY_VERSION:
        raise ValueError("Plan policy version differs from this package")
    if plan.config.seed is None:
        raise ValueError("Plan has no resolved seed")
    if importlib.metadata.version("tabtune") != plan.profile.get("tabtune_version"):
        raise ValueError("TabTune version changed after planning; create a new plan")
    if dataframe_fingerprint(df) != plan.fingerprint:
        raise ValueError("Dataframe changed after planning; create a new plan")
    features, positive, negative = _validate_config(df, plan.config)
    if (features, positive, negative) != (plan.feature_cols, plan.positive_label, plan.negative_label):
        raise ValueError("Data schema or target mapping changed after planning")
    train, valid, source, cutoff = split_masks(df, plan.config)
    if (source, cutoff, int(train.sum()), int(valid.sum())) != (
        plan.split_source, plan.cutoff, plan.train_rows, plan.validation_rows
    ):
        raise ValueError("Split changed after planning")
    if len({m.name for m in plan.models}) != len(plan.models):
        raise ValueError("Plan contains duplicate model entries")
    from tabtune.registry import check_envelope, get_model_spec, list_models
    registry = {s.name for s in list_models()}
    if {m.name for m in plan.models if m.strategy == "inference"} != registry:
        raise ValueError("Plan must retain every registered model for the report")
    if any(m.strategy not in ("inference", "peft") for m in plan.models):
        raise ValueError("Unknown model strategy in plan")
    for item in plan.models:
        if item.status != "ready":
            continue
        spec = get_model_spec(item.registry_name)
        if item.name.upper() == "XRFM":
            raise ValueError("xRFM trains from scratch and is not eligible")
        if spec.license.commercial_use_ok is not True and not plan.config.include_noncommercial:
            raise ValueError(f"{item.name} is not commercial-safe and include_noncommercial is off")
        if "inference" not in spec.classification_strategies:
            raise ValueError(f"{item.name} has no classification inference strategy")
        if not item.feature_cols or not set(item.feature_cols).issubset(plan.feature_cols):
            raise ValueError(f"{item.name} has invalid feature columns")
        if item.context_rows > plan.train_rows or item.context_rows < 2 or item.prediction_batch_rows < 1:
            raise ValueError(f"{item.name} has invalid context or batch size")
        check_envelope(spec, n_rows=item.context_rows, n_features=len(item.feature_cols), n_classes=2, mode="error")
        if item.strategy == "peft":
            if not plan.config.include_peft:
                raise ValueError(f"{item.name} is a PEFT scenario but include_peft is off")
            if "peft" not in spec.classification_strategies:
                raise ValueError(f"{item.name} has no PEFT strategy in the TabTune registry")
            peft_mod.validate_peft_item(item, plan.config, peft_mod.peft_support(item.registry_name, plan.config))
            if item.context_rows > int(split_parts(df, plan.config)["train"].sum()):
                raise ValueError(f"{item.name}: PEFT context must come from the pre-early-stop months only")
        elif {"epochs", "learning_rate", "peft_config", "save_checkpoint_path"}.intersection(item.tuning_params):
            raise ValueError(f"{item.name} includes training-only parameters")
