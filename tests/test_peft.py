"""PEFT (LoRA) scenarios: planning, comparability guards, execution and plan editing."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from tabtune_baseline import BenchmarkConfig, load_plan, plan_sagemaker_baseline, save_plan
from tabtune_baseline import peft as peft_mod
from tabtune_baseline.planning import split_parts, validate_plan
from tabtune_baseline.report import render_report
from tabtune_baseline.worker import execute_model
from test_baseline import local_plan, wide_frame
from test_sagemaker_contracts import settings

QUALITY = {1: 0.2, 2: 0.5, 4: 0.95, 8: -0.5}  # epoch -> weight on the signal (rest is noise); 8 epochs overfit


def peft_cfg(**kwargs) -> BenchmarkConfig:
    kwargs.setdefault("early_stop_months", 2)
    return BenchmarkConfig("id", "target", "date", seed=7, include_peft=True, **kwargs)


def peft_item(plan, name="TabICL+peft"):
    return next(m for m in plan.models if m.name == name)


class PeftStub:
    """Pipeline whose quality depends on the epoch count; records what it was trained and scored on."""

    fits: list = []
    predicted: list = []

    def __init__(self, **kwargs):
        assert kwargs["tuning_strategy"] == "peft" and kwargs["model_name"] == "TabICL"
        assert kwargs["tuning_params"]["peft_config"]["r"] == 8
        self.epochs = kwargs["tuning_params"]["epochs"]
        self.classes_ = [0, 1]

    def fit(self, X, y):
        PeftStub.fits.append((self.epochs, list(X.index)))
        return self

    def predict_proba(self, X):
        PeftStub.predicted.append((self.epochs, list(X.index)))
        w = QUALITY[self.epochs]
        p = 1 / (1 + np.exp(-(w * X["f0"].to_numpy() + (1 - abs(w)) * 3 * X["f5"].to_numpy())))
        return np.column_stack([1 - p, p])


@pytest.fixture(autouse=True)
def reset_stub():
    PeftStub.fits, PeftStub.predicted = [], []


def test_peft_scenarios_are_opt_in_and_need_early_stop_months():
    df = wide_frame()
    zero_shot = local_plan(df, BenchmarkConfig("id", "target", "date", seed=7, early_stop_months=2))
    assert not any(m.strategy == "peft" for m in zero_shot.models)
    with pytest.raises(ValueError, match="early_stop_months"):
        local_plan(df, peft_cfg(early_stop_months=0))
    with pytest.raises(ValueError, match="include_peft"):
        local_plan(df, BenchmarkConfig("id", "target", "date", seed=7, early_stop_months=1, peft_models=["TabICL"]))


def test_planner_proposes_peft_only_for_supported_models_and_flags_experimental():
    df = wide_frame()
    plan = local_plan(df, peft_cfg())
    peft = {m.name: m for m in plan.models if m.strategy == "peft"}
    assert "TabICL+peft" in peft and "Mitra+peft" in peft and "OrionMSP+peft" in peft
    assert "TabICLv2+peft" not in peft and "TabPFN+peft" not in peft  # no PEFT / experimental
    item = peft["TabICL+peft"]
    zero = next(m for m in plan.models if m.name == "TabICL")
    parts = split_parts(df, plan.config)
    assert item.base_model == "TabICL" and item.registry_name == "TabICL"
    assert item.feature_cols == zero.feature_cols  # same features as zero-shot
    assert item.context_rows <= int(parts["train"].sum())  # early-stop months never enter the context
    assert item.tuning_params["peft_config"] == {"r": 8, "lora_alpha": 16, "lora_dropout": 0.05}
    assert item.tuning_params["epochs"] == max(item.training["epoch_ladder"])
    assert item.training["context_source"] == "pre_early_stop_months"
    validate_plan(df, plan)

    both = local_plan(df, peft_cfg(peft_experimental=True))
    experimental = next(m for m in both.models if m.name == "TabPFN+peft")
    assert any("EXPERIMENTAL" in a for a in experimental.adaptations)
    only = local_plan(df, peft_cfg(peft_models=["Mitra"]))
    assert {m.name for m in only.models if m.strategy == "peft"} == {"Mitra+peft"}


def test_plan_validation_rejects_leaky_or_malformed_peft_entries():
    df = wide_frame()
    plan = local_plan(df, peft_cfg())
    item = peft_item(plan)
    item.context_rows = int(split_parts(df, plan.config)["train"].sum()) + 1
    with pytest.raises(ValueError, match="pre-early-stop"):
        validate_plan(df, plan)
    item.context_rows = 20
    item.training["context_source"] = "all_reference_months"
    with pytest.raises(ValueError, match="pre-early-stop"):
        validate_plan(df, plan)
    item.training["context_source"] = "pre_early_stop_months"
    item.tuning_params["save_checkpoint_path"] = "/tmp/x"
    with pytest.raises(ValueError, match="managed by the worker"):
        validate_plan(df, plan)
    item.tuning_params.pop("save_checkpoint_path")
    item.tuning_params["epochs"] = 3
    with pytest.raises(ValueError, match="largest epoch_ladder"):
        validate_plan(df, plan)
    item.tuning_params["epochs"] = 8
    next(m for m in plan.models if m.status == "ready" and m.strategy == "inference").tuning_params["epochs"] = 5  # zero-shot entries may never carry training parameters
    with pytest.raises(ValueError, match="training-only"):
        validate_plan(df, plan)


def test_epoch_selection_uses_only_early_stop_months_and_scores_oot_once(tmp_path):
    df = wide_frame()
    plan = local_plan(df, peft_cfg())
    item = peft_item(plan)
    parts = split_parts(df, plan.config)
    train_idx, es_idx, oot_idx = (set(df.index[parts[k]]) for k in ("train", "es", "oot"))
    result = execute_model(df, plan, item, tmp_path / "scores.parquet", pipeline_factory=PeftStub)

    training = result["training"]
    assert [r["epochs"] for r in training["rungs"]] == [1, 2, 4, 8]  # 8 got worse -> patience stops the ladder
    assert training["selected_epochs"] == 4 and result["strategy"] == "peft"
    assert training["oot_scored_once"] and training["context_source"] == "pre_early_stop_months"
    # Every fit saw only pre-early-stop rows.
    assert PeftStub.fits and all(set(idx) <= train_idx for _, idx in PeftStub.fits)
    # Early-stop scoring never touched OOT; OOT was scored exactly once, by the selected pipeline.
    es_calls = [(e, idx) for e, idx in PeftStub.predicted if set(idx) <= es_idx]
    oot_calls = [(e, idx) for e, idx in PeftStub.predicted if set(idx) & oot_idx]
    assert len(es_calls) >= 4 and all(not set(idx) & oot_idx for _, idx in es_calls)
    assert {e for e, _ in oot_calls} == {4} and sorted(i for _, idx in oot_calls for i in idx) == sorted(oot_idx)
    saved = pd.read_parquet(tmp_path / "scores.parquet")
    assert saved["id"].tolist() == df.loc[df.index[parts["oot"]], "id"].tolist()
    assert result["scored_rows"] == plan.validation_rows


def test_patience_waits_for_improvement_and_keeps_best_rung(tmp_path):
    df = wide_frame()
    plan = local_plan(df, peft_cfg())
    item = peft_item(plan)
    item.training["epoch_ladder"] = [2, 4]
    item.tuning_params["epochs"] = 4
    result = execute_model(df, plan, item, tmp_path / "s.parquet", pipeline_factory=PeftStub)
    assert result["training"]["selected_epochs"] == 4  # last rung is the best: no early stop


def test_fallback_to_full_finetuning_is_never_reported_as_peft():
    torch = pytest.importorskip("torch")
    from tabtune_baseline.worker import peft_status

    class Holder:
        def __init__(self, module):
            self.model = type("M", (), {"model_": module})()

    plain = torch.nn.Linear(4, 2)
    with pytest.raises(ValueError, match="no LoRA adapters"):
        peft_status(Holder(plain))

    class Lora(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base = torch.nn.Linear(64, 64)
            self.base.requires_grad_(False)
            self.lora_A = torch.nn.Linear(64, 4, bias=False)
            self.lora_B = torch.nn.Linear(4, 64, bias=False)

    status = peft_status(Holder(Lora()))
    assert 0 < status["trainable_fraction"] < 0.5 and status["lora_params"] == status["trainable_params"]


def test_cloud_plan_sizes_training_and_trims_the_ladder_to_the_runtime_limit():
    df = wide_frame()
    cfg = peft_cfg()
    plan = plan_sagemaker_baseline(df, cfg, settings())
    cloud = {m.name: m for m in plan.models}
    item = cloud["TabICL+peft"]
    assert item.estimate["strategy"] == "peft" and item.estimate["training_minutes"] > 0
    assert item.estimate["components"]["training_activations_gib"] > 0
    assert item.recommended_instance and item.candidates[0].estimated_minutes > cloud["TabICL"].candidates[0].estimated_minutes
    assert item.estimate["vram_per_gpu_gib"] >= cloud["TabICL"].estimate["vram_per_gpu_gib"]

    short = plan_sagemaker_baseline(df, cfg, replace(settings(), max_runtime_seconds=3600))
    trimmed = peft_item(short.baseline)
    assert len(trimmed.training["epoch_ladder"]) < 4
    assert trimmed.tuning_params["epochs"] == max(trimmed.training["epoch_ladder"])
    assert any("ladder trimmed" in a for a in trimmed.adaptations)


def test_plan_file_edits_are_limited_to_peft_training_settings(tmp_path):
    df = wide_frame()
    plan = plan_sagemaker_baseline(df, peft_cfg(), settings())
    path = save_plan(plan, tmp_path / "plan.json")
    assert load_plan(path).identity == plan.identity

    def edit(mutate):
        document = json.loads(path.read_text())
        mutate({m["name"]: m for m in document["plan"]["baseline"]["models"]})
        out = tmp_path / "edited.json"
        out.write_text(json.dumps(document))
        return out

    ok = edit(lambda m: m["TabICL+peft"]["training"].update(epoch_ladder=[1, 2], patience=1) or
              m["TabICL+peft"]["tuning_params"].update(epochs=2, learning_rate=5e-5))
    edited = load_plan(ok)
    item = peft_item(edited.baseline)
    assert item.training["epoch_ladder"] == [1, 2] and item.tuning_params["learning_rate"] == 5e-5
    cloud = {m.name: m for m in edited.models}["TabICL+peft"]
    original = {m.name: m for m in plan.models}["TabICL+peft"]
    assert cloud.estimate["training_minutes"] < original.estimate["training_minutes"]  # re-estimated

    with pytest.raises(ValueError, match="epoch_ladder"):
        load_plan(edit(lambda m: m["TabICL+peft"]["training"].update(epoch_ladder=[4, 2])))
    with pytest.raises(ValueError, match="capped"):
        load_plan(edit(lambda m: m["TabICL+peft"]["training"].update(epoch_ladder=[1, 99]) or
                       m["TabICL+peft"]["tuning_params"].update(epochs=99)))
    with pytest.raises(ValueError, match="only be edited for PEFT"):
        load_plan(edit(lambda m: m["TabICL"]["tuning_params"].update(epochs=3)))
    with pytest.raises(ValueError, match="pre-early-stop"):
        load_plan(edit(lambda m: m["TabICL+peft"]["training"].update(context_source="all")))


def test_report_shows_peft_scenarios_with_epoch_ladder(tmp_path):
    df = wide_frame()
    plan = local_plan(df, peft_cfg())
    result = execute_model(df, plan, peft_item(plan), tmp_path / "s.parquet", pipeline_factory=PeftStub)
    html = render_report(plan, [result], "run1")
    assert "PEFT · LoRA · 4 epochs" in html and "PEFT (LoRA) scenarios" in html and "early-stop AUC" in html


def test_calibration_records_carry_training_inputs_for_future_estimates():
    from tabtune_baseline.cloud_estimate import calibration_records_from_results, estimate_for_item
    df = wide_frame()
    plan = plan_sagemaker_baseline(df, peft_cfg(), settings())
    item = peft_item(plan.baseline)
    results = {"models": [{"name": item.name, "status": "completed", "context_rows": item.context_rows,
                           "feature_count": len(item.feature_cols), "strategy": "peft",
                           "prediction_batch_rows": item.prediction_batch_rows,
                           "model_params": item.model_params, "tuning_params": item.tuning_params,
                           "seconds": 900.0, "scored_rows": 10,
                           "training": {"train_seconds": 600.0, "total_steps": 3000, "es_eval_rows": 40},
                           "memory": {"peak_vram_reserved_gib": 9.0, "peak_host_rss_gib": 5.0}}]}
    records = calibration_records_from_results(results, {item.name: [{"instance_type": "ml.g5.xlarge"}]})
    assert records[0]["strategy"] == "peft" and records[0]["tuning_params"]["support_size"] == item.tuning_params["support_size"]
    assert records[0]["training_seconds"] == 600.0 and records[0]["train_steps"] == 3000
    estimate = estimate_for_item(plan.baseline.profile, item, 1.5, records)
    assert estimate["basis"] == "calibrated"
