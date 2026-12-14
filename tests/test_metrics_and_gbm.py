import numpy as np
import pandas as pd
import pytest

from tabtune_baseline import BenchmarkConfig
from tabtune_baseline.gbm import describe, evaluate_baseline, load_booster
from tabtune_baseline.metrics import compute_metrics, gini, ks
from test_baseline import cfg, local_plan, wide_frame


def test_metrics_paired_bootstrap_and_months():
    rng = np.random.default_rng(1)
    y = (rng.random(4000) < 0.2).astype(int)
    strong = y * 0.6 + rng.random(4000) * 0.7
    weak = y * 0.1 + rng.random(4000)
    months = np.array(["2025-10", "2025-11"] * 2000)
    out = compute_metrics(y, months, {"strong": strong, "weak": weak}, "weak", 200, 3)
    assert out["strong"]["ks"] == pytest.approx(ks(y, strong))
    lo, hi = out["strong"]["gini_ci"]
    assert lo < gini(y, strong) < hi
    assert out["strong"]["delta_vs_baseline"]["significant"] and out["strong"]["delta_vs_baseline"]["mean"] > 0
    assert set(out["strong"]["monthly_gini"]) == {"2025-10", "2025-11"}
    assert "delta_vs_baseline" not in out["weak"]


def booster_frame():
    df = wide_frame(n_features=6, per_month=300)
    df["cat"] = np.where(df["f2"] > 0, "a", "b")
    return df


def fit_lightgbm(df, features, cutoff="2025-10-01"):
    import lightgbm as lgb
    train = df["date"] < cutoff
    model = lgb.LGBMClassifier(n_estimators=40, learning_rate=0.2, num_leaves=7, min_child_samples=10, verbose=-1)
    X = df.loc[train, features].copy()
    for col in X.select_dtypes("object"):
        X[col] = X[col].astype("category")
    model.fit(X, df.loc[train, "target"])
    return model


def test_provided_booster_is_scored_and_retrained_on_common_features_with_its_params(tmp_path, monkeypatch):
    import pickle
    import tabtune.registry as registry
    from test_baseline import fixture_specs
    df = booster_frame()
    features = [c for c in df if c not in {"id", "target", "date"}]
    model = fit_lightgbm(df, features)
    path = tmp_path / "gbm.pkl"
    path.write_bytes(pickle.dumps(model))
    info = describe(load_booster(path))
    assert info["engine"] == "lightgbm" and info["features"] == features and info["params"]["num_leaves"] == 7
    monkeypatch.setattr(registry, "list_models", lambda: fixture_specs(("Narrow", 2, None, True)))
    plan = local_plan(df, cfg(oot_months=3, early_stop_months=2, baseline_model_path=str(path)))
    rows = evaluate_baseline(df, plan)
    assert [r["kind"] for r in rows] == ["provided", "retrained"]
    assert rows[0]["feature_count"] == len(features) and rows[1]["feature_count"] == 2
    assert len(rows[0]["scores"]) == plan.validation_rows
    assert all(0.5 < r["auc"] <= 1 for r in rows)
    notes = " ".join(rows[1]["notes"])
    assert "retrieved from the provided booster" in notes and "early stopping" in notes
    assert rows[1]["params_source"] == "booster"


def test_score_column_only_uses_a_clearly_labelled_default_retrain(monkeypatch):
    import tabtune.registry as registry
    from test_baseline import fixture_specs
    df = booster_frame()
    df["gbm"] = df["f0"] * 0.5 + 0.1 * df["target"]
    monkeypatch.setattr(registry, "list_models", lambda: fixture_specs(("Narrow", 2, None, True)))
    plan = local_plan(df, cfg(oot_months=3, early_stop_months=1, baseline_score_col="gbm", cv_folds=2))
    rows = evaluate_baseline(df, plan)
    assert [r["kind"] for r in rows] == ["provided", "retrained"]
    assert "default" in " ".join(rows[1]["notes"]) and rows[1]["params_source"] == "default"
    assert "Expanding-window CV" in " ".join(rows[1]["notes"])


def test_no_retrain_when_features_are_not_reduced(tmp_path, monkeypatch):
    import tabtune.registry as registry
    from test_baseline import fixture_specs
    df = booster_frame()
    df["gbm"] = df["f0"]
    monkeypatch.setattr(registry, "list_models", lambda: fixture_specs(("Wide", None, None, True)))
    rows = evaluate_baseline(df, local_plan(df, cfg(baseline_score_col="gbm")))
    assert [r["kind"] for r in rows] == ["provided"]
