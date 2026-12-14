"""GBM baseline: score a provided booster/score column, and retrain on a reduced feature set.

Runs in the Studio notebook process (CPU). Loading a ``.pkl`` executes arbitrary code:
only load boosters you trust.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .metrics import gini
from .models import RunPlan
from .planning import expanding_window_folds, split_parts

DEFAULT_PARAMS = {"learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 100,
                  "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0}
DEFAULT_ESTIMATORS = 2000
NO_ES_ESTIMATORS = 300
EARLY_STOPPING_ROUNDS = 100
_DROP = {"random_state", "n_jobs", "verbose", "verbosity", "silent", "importance_type", "callbacks",
         "eval_metric", "early_stopping_rounds", "num_threads", "seed", "metric", "objective_seed"}


def load_booster(path: str | Path) -> Any:
    path = Path(path)
    if path.suffix == ".txt":
        import lightgbm as lgb
        return lgb.Booster(model_file=str(path))
    if path.suffix in {".json", ".ubj"}:
        import xgboost as xgb
        booster = xgb.Booster()
        booster.load_model(str(path))
        return booster
    with path.open("rb") as stream:
        return pickle.load(stream)  # noqa: S301 - documented: trusted files only


def describe(model: Any) -> dict[str, Any]:
    """Engine, feature names and retrievable parameters of a trained booster."""
    module = type(model).__module__
    engine = "xgboost" if module.startswith("xgboost") else "lightgbm" if module.startswith("lightgbm") else None
    if engine is None:
        raise ValueError(f"Unsupported booster type {type(model).__name__}; use LightGBM or XGBoost")
    features, params = None, {}
    if hasattr(model, "get_params"):  # sklearn API
        params = {k: v for k, v in model.get_params().items() if v is not None and k not in _DROP}
        features = (list(model.feature_names_in_) if hasattr(model, "feature_names_in_") else
                    list(model.booster_.feature_name()) if engine == "lightgbm" else
                    list(model.get_booster().feature_names or []))
    elif engine == "lightgbm":
        params = {k: v for k, v in dict(getattr(model, "params", {})).items() if k not in _DROP}
        features = list(model.feature_name())
    else:
        features = list(model.feature_names or [])
        params = {}
    return {"engine": engine, "features": features or None, "params": params}


def _prepare(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for col in X.columns:
        if X[col].dtype == object or str(X[col].dtype) in {"string", "boolean"}:
            X[col] = X[col].astype("category")
    return X


def predict(model: Any, X: pd.DataFrame) -> np.ndarray:
    X = _prepare(X)
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X))[:, 1]
    if type(model).__module__.startswith("xgboost"):
        import xgboost as xgb
        return np.asarray(model.predict(xgb.DMatrix(X, enable_categorical=True)))
    return np.asarray(model.predict(X))


def _fit(engine: str, params: dict[str, Any], seed: int, X_tr, y_tr, X_es=None, y_es=None,
         n_estimators: int | None = None):
    early = X_es is not None
    n = n_estimators or (DEFAULT_ESTIMATORS if early else params.get("n_estimators", NO_ES_ESTIMATORS))
    params = {k: v for k, v in params.items() if k != "n_estimators"}
    if engine == "xgboost":
        import xgboost as xgb
        model = xgb.XGBClassifier(n_estimators=n, enable_categorical=True, random_state=seed,
                                  early_stopping_rounds=EARLY_STOPPING_ROUNDS if early else None,
                                  eval_metric="auc", **params)
        model.fit(_prepare(X_tr), y_tr, eval_set=[(_prepare(X_es), y_es)] if early else None, verbose=False)
        return model, int(getattr(model, "best_iteration", n - 1)) + 1 if early else n
    import lightgbm as lgb
    model = lgb.LGBMClassifier(n_estimators=n, random_state=seed, verbose=-1, **params)
    callbacks = [lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)] if early else None
    model.fit(_prepare(X_tr), y_tr, eval_set=[(_prepare(X_es), y_es)] if early else None,
              eval_metric="auc", callbacks=callbacks)
    return model, int(model.best_iteration_ or n) if early else n


def evaluate_baseline(df: pd.DataFrame, plan: RunPlan) -> list[dict[str, Any]]:
    """Return baseline rows (with OOT scores): as provided, and retrained on the common features."""
    cfg = plan.config
    parts = split_parts(df, cfg)
    oot, train, es = parts["oot"], parts["train"], parts["es"]
    y_all = (df[cfg.target_col] == plan.positive_label).astype(int)
    y_oot = y_all[oot].to_numpy()
    rows: list[dict[str, Any]] = []
    model, info = None, None
    if cfg.baseline_model_path:
        model = load_booster(cfg.baseline_model_path)
        info = describe(model)
        feats = info["features"] or plan.feature_cols
        missing = [f for f in feats if f not in df]
        if missing:
            raise ValueError(f"Baseline booster needs columns absent from the data: {missing[:5]}")
        scores = predict(model, df.loc[oot, feats])
        rows.append({"name": "GBM (as provided)", "kind": "provided", "scores": scores,
                     "feature_count": len(feats), "notes": [f"{info['engine']} booster with {len(feats)} features"]})
    elif cfg.baseline_score_col:
        scores = df.loc[oot, cfg.baseline_score_col].to_numpy(dtype=float)
        if not np.isfinite(scores).all():
            raise ValueError("baseline_score_col has missing or non-finite values on the OOT rows")
        rows.append({"name": "GBM (as provided)", "kind": "provided", "scores": scores, "feature_count": None,
                     "notes": ["Score column supplied; the model itself is unknown"]})
    else:
        return rows
    common = plan.profile.get("common_features") or plan.feature_cols
    reduced = cfg.limits_policy == "harmonize" and len(common) < len(plan.feature_cols)
    if reduced:
        engine = info["engine"] if info else "lightgbm"
        if info and info["params"]:
            params, source = dict(info["params"]), "retrieved from the provided booster"
        else:
            params, source = dict(DEFAULT_PARAMS), ("default LightGBM parameters (no booster supplied: "
                                                     "only a score column)" if not info else "default parameters")
            if engine == "xgboost":
                params = {"learning_rate": 0.05, "max_depth": 6, "subsample": 0.8,
                          "colsample_bytree": 0.8, "min_child_weight": 10}
        use_es = cfg.early_stop_months > 0 and es.any()
        X_tr = df.loc[train, common]
        trained, n_iter = _fit(engine, params, cfg.seed, X_tr, y_all[train],
                               df.loc[es, common] if use_es else None, y_all[es] if use_es else None)
        notes = [f"Retrained on the {len(common)} common features ({engine}); parameters {source}",
                 f"{n_iter} trees" + (" via early stopping on the months before OOT" if use_es else
                                       " (no early-stopping window configured)")]
        if not use_es and (not info):
            notes.append("Default retrain: set early_stop_months for a tuned tree count")
        if cfg.cv_folds:
            folds = expanding_window_folds(df, cfg)
            cv = []
            for tr_mask, va_mask in folds:
                fold_model, _ = _fit(engine, params, cfg.seed, df.loc[tr_mask, common], y_all[tr_mask], n_estimators=n_iter)
                cv.append(gini(y_all[va_mask].to_numpy(), predict(fold_model, df.loc[va_mask, common])))
            notes.append("Expanding-window CV Gini per fold: " + ", ".join(f"{g:.3f}" for g in cv))
        rows.append({"name": f"GBM (retrained, {len(common)} common features)", "kind": "retrained",
                     "scores": predict(trained, df.loc[oot, common]), "feature_count": len(common),
                     "notes": notes, "params_source": "booster" if info and info["params"] else "default"})
    for row in rows:
        row["gini"] = gini(y_oot, row["scores"])
        row["auc"] = (row["gini"] + 1) / 2
    return rows
