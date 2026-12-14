from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tabtune_baseline import BenchmarkConfig
from tabtune_baseline.cloud_planning import _remote_profile
from tabtune_baseline.models import RunPlan
from tabtune_baseline.planning import (_assemble_plan, _validate_config, dataframe_fingerprint,
                                       expanding_window_folds, feature_scores, resolve_seed,
                                       split_masks, split_parts, validate_plan)
from tabtune_baseline.report import render_report
from tabtune_baseline.worker import execute_model, select_context


def frame() -> pd.DataFrame:
    return pd.DataFrame({
        "id": list(range(12)), "score": [0, 1] * 6, "extra": list(range(12)),
        "target": [0, 1] * 6, "date": pd.date_range("2025-01-01", periods=12, freq="MS"),
    })


def cfg(**kwargs) -> BenchmarkConfig:
    return BenchmarkConfig("id", "target", "date", seed=7, **kwargs)


def local_plan(df: pd.DataFrame, config: BenchmarkConfig) -> RunPlan:
    """CPU-only planning path shared with the SageMaker planner, minus pricing."""
    config = resolve_seed(config)
    features, positive, negative = _validate_config(df, config)
    train, valid, source, cutoff = split_masks(df, config)
    profile = _remote_profile(df, features, train, valid)
    return _assemble_plan(df, config, features, positive, negative, train, valid, source, cutoff, profile)


def fixture_specs(*shapes):
    from tabtune.registry import CapabilityEnvelope, LicenseSpec, ModelSpec
    return [ModelSpec(name=name, family="icl", classification_strategies=frozenset({"inference"}),
                      envelope=CapabilityEnvelope(max_features=feats, max_rows=rows),
                      license=LicenseSpec(name="MIT" if commercial else "CC-BY-NC", commercial_use_ok=commercial))
            for name, feats, rows, commercial in shapes]


def wide_frame(n_features: int = 6, months: int = 12, per_month: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = months * per_month
    X = pd.DataFrame(rng.normal(size=(n, n_features)), columns=[f"f{i}" for i in range(n_features)])
    y = (X["f0"] + 0.5 * X["f1"] + rng.normal(size=n) > 1.0).astype(int)
    return X.assign(id=range(n), target=y,
                    date=np.repeat(pd.date_range("2025-01-01", periods=months, freq="MS"), per_month))


def test_time_split_uses_calendar_months_and_early_stopping_window():
    df = frame()
    parts = split_parts(df, cfg(oot_months=3, early_stop_months=2))
    assert parts["oot"].sum() == 3 and parts["es"].sum() == 2 and parts["train"].sum() == 7
    assert parts["oot_start"] == "2025-10" and parts["es_start"] == "2025-08"
    assert not (parts["oot"] & parts["reference"]).any()
    train, valid, source, cutoff = split_masks(df, cfg())
    assert source == "time" and train.sum() == 9 and valid.sum() == 3 and cutoff == "2025-10"
    # Reference data is strictly older than every OOT row.
    assert df.loc[train, "date"].max() < df.loc[valid, "date"].min()


def test_expanding_window_folds_never_train_on_the_future():
    df = wide_frame()
    folds = expanding_window_folds(df, cfg(oot_months=3, cv_folds=3))
    assert len(folds) == 3
    previous = 0
    for train, valid in folds:
        assert df.loc[train, "date"].max() < df.loc[valid, "date"].min()
        assert train.sum() > previous
        previous = train.sum()
        assert not (valid & split_parts(df, cfg())["oot"]).any()


@pytest.mark.parametrize("change,message", [
    (lambda d: d.drop(columns="date"), "Missing required columns"),
    (lambda d: d.assign(id=0), "unique"),
    (lambda d: d.assign(target=0), "exactly two"),
])
def test_data_validation(change, message):
    with pytest.raises(ValueError, match=message):
        local_plan(change(frame()), cfg())


def test_split_needs_reference_months_and_both_classes():
    with pytest.raises(ValueError, match="reference months"):
        local_plan(frame(), cfg(oot_months=12))
    df = frame().assign(target=lambda d: (d["date"] > "2025-09-30").astype(int))
    with pytest.raises(ValueError, match="both target classes"):
        local_plan(df, cfg())


def test_seed_is_random_when_missing_and_recorded():
    a = resolve_seed(BenchmarkConfig("id", "target", "date"))
    b = resolve_seed(BenchmarkConfig("id", "target", "date"))
    assert a.seed is not None and a.seed != b.seed
    plan = local_plan(frame(), BenchmarkConfig("id", "target", "date"))
    assert RunPlan.from_dict(plan.to_dict()).config.seed == plan.config.seed


def test_ambiguous_positive_label_requires_choice():
    df = frame().assign(target=lambda d: d["target"].map({0: "good", 1: "bad"}))
    with pytest.raises(ValueError, match="positive_label"):
        local_plan(df, cfg())
    assert local_plan(df, cfg(positive_label="bad")).positive_label == "bad"
    assert local_plan(frame().assign(target=lambda d: d["target"].astype(bool)), cfg()).positive_label is True


def test_baseline_score_column_is_not_a_feature():
    df = frame().assign(gbm=0.5)
    plan = local_plan(df, cfg(baseline_score_col="gbm"))
    assert "gbm" not in plan.feature_cols and plan.feature_cols == ["score", "extra"]


def test_fingerprint_and_plan_validation():
    df = frame()
    plan = local_plan(df, cfg())
    validate_plan(df, plan)
    assert dataframe_fingerprint(df) != dataframe_fingerprint(df.assign(extra=0))
    with pytest.raises(ValueError, match="changed after planning"):
        validate_plan(df.assign(extra=0), plan)
    assert next(m for m in plan.models if m.name == "XRFM").status == "excluded"
    assert len(plan.models) == len(__import__("tabtune").registry.list_models())


def test_feature_selection_is_not_fooled_by_id_like_columns():
    df = wide_frame(n_features=3, per_month=400)
    df["uid"] = [f"u{i}" for i in range(len(df))]  # near-unique strings
    df["stamp"] = pd.date_range("2024-01-01", periods=len(df), freq="min")  # near-unique datetimes
    scores = feature_scores(df[["f0", "f2", "uid", "stamp"]], df["target"], 1)
    assert scores["f0"] > scores["uid"] and scores["f0"] > scores["stamp"] and scores["f0"] > scores["f2"]


def planned(monkeypatch, specs, df, **kwargs):
    import tabtune.registry as registry
    monkeypatch.setattr(registry, "list_models", lambda: specs)
    return local_plan(df, cfg(**kwargs))


SHAPES = (("Wide", None, None, True), ("Narrow", 2, None, True), ("Tiny", 1, 100, True), ("Research", None, None, False))


def test_harmonize_gives_every_model_and_the_common_subset(monkeypatch):
    plan = planned(monkeypatch, fixture_specs(*SHAPES), wide_frame(), include_noncommercial=True)
    by = {m.name: m for m in plan.models}
    assert all(m.status == "ready" for m in by.values())
    assert len({tuple(m.feature_cols) for m in by.values()}) == 1 and len(by["Wide"].feature_cols) == 1
    assert len({m.context_rows for m in by.values()}) == 1 and by["Wide"].context_rows == 100
    assert plan.profile["common_features"] == by["Wide"].feature_cols
    assert plan.profile["common_features"] == ["f0"]  # the most informative feature survives
    assert any("common subset" in a for a in by["Wide"].adaptations)


def test_exclude_limited_drops_models_instead_of_shrinking_others(monkeypatch):
    plan = planned(monkeypatch, fixture_specs(*SHAPES), wide_frame(), limits_policy="exclude_limited",
                   include_noncommercial=True)
    by = {m.name: m for m in plan.models}
    assert by["Narrow"].status == by["Tiny"].status == "excluded"
    assert "exclude_limited" in by["Narrow"].reason
    assert len(by["Wide"].feature_cols) == 6 and by["Wide"].status == "ready"


def test_per_model_policy_and_user_exclusion(monkeypatch):
    plan = planned(monkeypatch, fixture_specs(*SHAPES), wide_frame(), limits_policy="per_model",
                   exclude_models=["Tiny"], include_noncommercial=True)
    by = {m.name: m for m in plan.models}
    assert len(by["Wide"].feature_cols) == 6 and len(by["Narrow"].feature_cols) == 2
    assert by["Tiny"].status == "excluded" and "user" in by["Tiny"].reason


def test_noncommercial_models_are_opt_in_and_flagged(monkeypatch):
    specs = fixture_specs(*SHAPES)
    off = {m.name: m for m in planned(monkeypatch, specs, wide_frame()).models}
    assert off["Research"].status == "excluded" and "include_noncommercial" in off["Research"].reason
    on = {m.name: m for m in planned(monkeypatch, specs, wide_frame(), include_noncommercial=True).models}
    assert on["Research"].status == "ready" and on["Research"].commercial_ok is False
    assert any("NOT LICENSED FOR COMMERCIAL USE" in a for a in on["Research"].adaptations)


def test_real_registry_noncommercial_models_pass_plan_validation_only_when_opted_in():
    df = frame()
    plan = local_plan(df, cfg(include_noncommercial=True))
    assert any(m.status == "ready" and not m.commercial_ok for m in plan.models)
    validate_plan(df, plan)
    plan.config.include_noncommercial = False
    with pytest.raises(ValueError, match="include_noncommercial"):
        validate_plan(df, plan)


def test_context_selection_is_seeded_class_aware_and_can_enrich_positives():
    rng = np.random.default_rng(0)
    y = pd.Series((rng.random(2000) < 0.02).astype(int))
    X = pd.DataFrame({"a": range(2000)})
    a, ay = select_context(X, y, 200, 7)
    b, _ = select_context(X, y, 200, 7)
    assert a.index.tolist() == b.index.tolist() and set(ay) == {0, 1}
    enriched, ey = select_context(X, y, 200, 7, positive_rate=0.25)
    assert ey.sum() == min(50, int(y.sum())) and len(enriched) == 200


class StubPipeline:
    def __init__(self, *, reversed_order=False, overshoot=False, **kwargs):
        assert kwargs["tuning_strategy"] == "inference"
        self.classes_ = [1, 0] if reversed_order else [0, 1]
        self.reversed_order, self.overshoot = reversed_order, overshoot

    def fit(self, X, y):
        assert set(y) == {0, 1}
        return self

    def predict_proba(self, X):
        p = np.where(X["score"].to_numpy() == 1, 0.9, 0.1)
        if self.overshoot:
            p = np.where(X["score"].to_numpy() == 1, 1 + 5e-7, -5e-7)
        return np.column_stack([p, 1 - p]) if self.reversed_order else np.column_stack([1 - p, p])


def ready_item(plan, **updates):
    item = next(m for m in plan.models if m.status == "ready")
    for key, value in updates.items():
        setattr(item, key, value)
    return item


def test_gini_probability_order_clipping_and_full_oot_scoring(tmp_path):
    df = frame()
    plan = local_plan(df, cfg(prediction_batch_rows=2))
    item = ready_item(plan, context_rows=4)
    for reversed_order, overshoot in ((False, False), (True, False), (False, True)):
        path = tmp_path / f"scores-{reversed_order}-{overshoot}.parquet"
        result = execute_model(df, plan, item, path, pipeline_factory=lambda **kw: StubPipeline(
            reversed_order=reversed_order, overshoot=overshoot, **kw))
        saved = pd.read_parquet(path)
        assert result["gini"] == pytest.approx(1.0) and result["seed"] == 7
        assert result["scored_rows"] == plan.validation_rows == len(saved) == 3
        assert result["memory"]["peak_host_rss_gib"] > 0 and result["prediction_batch_rows"] == 2
        assert saved["score_positive"].between(0, 1).all()  # float excursions are clipped, not failed later
        assert saved["id"].tolist() == [9, 10, 11]


def test_commercial_checkpoint_parameters_are_enforced(tmp_path, monkeypatch):
    from tabtune.models.tabpfn import model_loading
    import tabtune_baseline.worker as worker

    plan = local_plan(frame(), cfg())
    for name in ("Mitra", "MitraV2"):
        assert next(m for m in plan.models if m.name == name).model_params["use_pretrained_weights"] is True
    resolved = []

    def fake_resolve(path, kind, version="v2"):
        resolved.append(version)
        return (tmp_path / "tabpfn-v2.ckpt", None, None, None)

    captured = {}

    def fake_pipeline(**kwargs):
        captured.update(kwargs)
        return StubPipeline(**kwargs)

    monkeypatch.setattr(model_loading, "resolve_model_path", fake_resolve)
    monkeypatch.setattr(worker, "_default_pipeline_factory", fake_pipeline)
    item = next(m for m in plan.models if m.name == "TabPFN")
    item.model_params["model_path"] = "unreviewed-v2.5.ckpt"
    result = execute_model(frame(), plan, item, tmp_path / "scores.parquet", pipeline_factory=fake_pipeline)
    assert captured["model_params"]["model_path"].endswith("tabpfn-v2.ckpt")
    assert captured["license_mode"] == "commercial" and result["model_params"] == captured["model_params"]
    assert resolved and set(resolved) == {"v2"}


def test_research_models_run_with_research_license_mode(tmp_path):
    plan = local_plan(frame(), cfg())
    item = ready_item(plan, commercial_ok=False)
    seen = {}

    def factory(**kwargs):
        seen.update(kwargs)
        return StubPipeline(**kwargs)

    execute_model(frame(), plan, item, tmp_path / "s.parquet", pipeline_factory=factory)
    assert seen["license_mode"] == "research"


def test_report_flags_noncommercial_models_and_shows_baseline_comparison():
    plan = local_plan(frame(), cfg())
    tabpfn = next(m for m in plan.models if m.name == "TabPFN")
    model = {"name": "TabPFN", "status": "completed", "gini": 0.5, "auc": 0.75, "context_rows": 9,
             "feature_count": 2, "scored_rows": 3, "seconds": 1.0, "license": tabpfn.license,
             "attribution_required": tabpfn.attribution_required, "commercial_ok": False, "ks": 0.3,
             "gini_ci": [0.4, 0.6], "monthly_gini": {"2025-10": 0.5},
             "delta_vs_baseline": {"mean": 0.02, "ci": [0.01, 0.03], "significant": True}}
    base = {"name": "GBM (as provided)", "gini": 0.48, "auc": 0.74, "ks": 0.28, "gini_ci": [0.4, 0.55],
            "notes": ["lightgbm booster with 2 features"], "feature_count": 2, "comparison_reference": True,
            "monthly_gini": {"2025-10": 0.47}}
    html = render_report(plan, [model], "fixture", [base])
    assert "Built with PriorLabs-TabPFN" in html and "NOT FOR COMMERCIAL USE" in html
    assert "like-for-like reference" in html and "+0.0200" in html and "Seed: 7" in html
    assert "could not be evaluated" in render_report(plan, [], "fixture", [], "ValueError: boom")
