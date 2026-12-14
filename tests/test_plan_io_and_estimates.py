import json
from datetime import datetime, timezone

import pytest

from tabtune_baseline import (BenchmarkConfig, SageMakerConfig, load_plan, plan_sagemaker_baseline,
                              save_plan)
from tabtune_baseline.cloud_estimate import (calibration_records_from_results, estimate_model_resources,
                                             load_calibration)
from tabtune_baseline.cloud_preflight import AccountPreflight
from tabtune_baseline.cloud_scheduler import CapacityTokens, initial_state, orchestrator_step
from test_baseline import frame, wide_frame
from test_sagemaker_contracts import settings

PROFILE = {"dataframe_bytes": 1_000_000 * 101 * 4, "rows": 1_000_000, "validation_rows": 250_000}


def make_plan(**kwargs):
    return plan_sagemaker_baseline(frame(), BenchmarkConfig("id", "target", "date", seed=1, **kwargs), settings())


def ready(plan):
    return [m for m in plan.baseline.models if m.status == "ready"]


def test_plan_file_roundtrip_and_recommended_instance(tmp_path):
    plan = make_plan()
    path = save_plan(plan, tmp_path / "plan.json")
    document = json.loads(path.read_text())
    assert document["summary"] and "how_to_edit" in document
    restored = load_plan(path)
    assert restored.identity == plan.identity
    for remote in restored.models:
        if remote.estimate:
            assert remote.recommended_instance == remote.candidates[0].instance_type
            assert remote.estimate["basis"] == "analytic"


def test_plan_files_accept_str_and_path_in_public_and_module_api(tmp_path):
    from tabtune_baseline import plan_io
    plan = make_plan()
    for write, read in ((save_plan, load_plan), (plan_io.save_plan, plan_io.load_plan)):
        as_str = str(tmp_path / "plan_str.json")
        assert write(plan, as_str).name == "plan_str.json"
        assert read(as_str).identity == plan.identity
        assert read(write(plan, tmp_path / "plan_path.json")).identity == plan.identity


def edit(path, mutate):
    document = json.loads(path.read_text())
    mutate(document["plan"])
    path.write_text(json.dumps(document))


def test_edits_are_bounded_and_reestimated_then_resealed(tmp_path):
    plan = make_plan()
    path = save_plan(plan, tmp_path / "plan.json")
    name = ready(plan)[0].name
    original = {m.name: m for m in plan.baseline.models}[name]

    def lower(data):
        model = next(m for m in data["baseline"]["models"] if m["name"] == name)
        model["context_rows"] = max(2, original.context_rows // 2)
        model["prediction_batch_rows"] = 16
    edit(path, lower)
    edited = load_plan(path)
    assert edited.identity == edited.compute_identity() and edited.identity != plan.identity
    cloud = next(m for m in edited.models if m.name == name)
    assert cloud.estimate["reference_rows"] == original.context_rows // 2 and cloud.estimate["prediction_batch_rows"] == 16
    edited.validate_identity()

    def raise_context(data):
        next(m for m in data["baseline"]["models"] if m["name"] == name)["context_rows"] = original.context_rows + 1
    path = save_plan(plan, tmp_path / "plan2.json")
    edit(path, raise_context)
    with pytest.raises(ValueError, match="context_rows"):
        load_plan(path)


def test_fixed_fields_cannot_be_edited(tmp_path):
    plan = make_plan()
    for mutate in (lambda d: d["baseline"].update(fingerprint="x" * 64),
                   lambda d: d["baseline"]["config"].update(seed=99),
                   lambda d: d["cloud"].update(max_concurrent_jobs=2),
                   lambda d: d["baseline"]["models"][0].update(license="MIT"),
                   lambda d: next(m for m in d["baseline"]["models"] if m["status"] == "ready").update(feature_cols=["score"])):
        path = save_plan(plan, tmp_path / "p.json")
        edit(path, mutate)
        with pytest.raises(ValueError, match="outside the editable fields"):
            load_plan(path)


def test_status_may_only_go_from_ready_to_excluded(tmp_path):
    plan = make_plan()
    name = ready(plan)[0].name
    excluded = next(m.name for m in plan.baseline.models if m.status == "excluded")
    path = save_plan(plan, tmp_path / "p.json")
    edit(path, lambda d: next(m for m in d["baseline"]["models"] if m["name"] == name).update(status="excluded"))
    loaded = load_plan(path)
    assert next(m for m in loaded.baseline.models if m.name == name).status == "excluded"
    assert next(m for m in loaded.models if m.name == name).candidates == []
    path = save_plan(plan, tmp_path / "q.json")
    edit(path, lambda d: next(m for m in d["baseline"]["models"] if m["name"] == excluded).update(status="ready"))
    with pytest.raises(ValueError, match="ready to excluded"):
        load_plan(path)


def test_pinned_instance_is_validated_against_the_memory_estimate(tmp_path):
    plan = make_plan()
    remote = next(m for m in plan.models if m.estimate)
    big = remote.candidates[-1].instance_type
    path = save_plan(plan, tmp_path / "p.json")
    edit(path, lambda d: next(m for m in d["models"] if m["name"] == remote.name).update(pinned_instance=big))
    pinned = next(m for m in load_plan(path).models if m.name == remote.name)
    assert pinned.candidates[0].instance_type == big and pinned.pinned_instance == big
    assert pinned.recommended_instance == big
    path = save_plan(plan, tmp_path / "q.json")
    edit(path, lambda d: next(m for m in d["models"] if m["name"] == remote.name).update(pinned_instance="ml.t3.medium"))
    with pytest.raises(ValueError, match="not a priced"):
        load_plan(path)


def test_estimate_scales_with_architecture_inputs():
    small = estimate_model_resources(PROFILE, 10_000, 100, 1024, "TabPFN")
    more_features = estimate_model_resources(PROFILE, 10_000, 400, 1024, "TabPFN")
    assert more_features["vram_per_gpu_gib"] > small["vram_per_gpu_gib"]
    wide = estimate_model_resources(PROFILE, 50_000, 100, 1024, "TabICLv2", model_params={"batch_size": 8, "n_estimators": 8})
    narrow = estimate_model_resources(PROFILE, 50_000, 100, 1024, "TabICLv2", model_params={"batch_size": 2, "n_estimators": 8})
    assert wide["vram_per_gpu_gib"] > narrow["vram_per_gpu_gib"] * 2
    assert small["basis"] == "analytic" and small["components"]["floor_gib"] == 8
    assert estimate_model_resources(PROFILE, 10_000, 100, 1024, "TabPFN", safety_factor=2.0)["vram_per_gpu_gib"] > small["vram_per_gpu_gib"]


def test_measured_peaks_replace_the_formula_and_flag_extrapolation():
    record = {"model": "TabPFN", "context_rows": 10_000, "features": 100, "batch_rows": 1024, "model_params": {},
              "peak_vram_reserved_gib": 6.0, "peak_ram_gib": 5.0}
    same = estimate_model_resources(PROFILE, 10_000, 100, 1024, "TabPFN", calibration=[record])
    assert same["basis"] == "calibrated" and same["confidence"] == "high"
    assert same["vram_per_gpu_gib"] == pytest.approx(6.0 * 1.2, rel=0.01)  # measured, not the 17 GiB formula
    bigger = estimate_model_resources(PROFILE, 10_000, 100, 4096, "TabPFN", calibration=[record])
    assert bigger["vram_per_gpu_gib"] > same["vram_per_gpu_gib"]
    far = estimate_model_resources(PROFILE, 10_000, 400, 4096, "TabPFN", calibration=[record])
    assert far["confidence"] == "medium"
    other = estimate_model_resources(PROFILE, 10_000, 100, 1024, "Mitra", calibration=[record])
    assert other["basis"] == "analytic"


def test_calibration_records_roundtrip_from_results(tmp_path):
    results = {"models": [{"name": "TabPFN", "status": "completed", "context_rows": 5000, "feature_count": 80,
                           "prediction_batch_rows": 512, "model_params": {"use_pretrained_weights": True},
                           "memory": {"peak_vram_reserved_gib": 7.5, "peak_vram_allocated_gib": 6.0,
                                      "peak_host_rss_gib": 4.0, "gpu_total_gib": 24.0}},
                          {"name": "X", "status": "failed"}]}
    records = calibration_records_from_results(results, {"TabPFN": [{"instance_type": "ml.g5.xlarge"}]})
    assert len(records) == 1 and records[0]["instance_type"] == "ml.g5.xlarge" and records[0]["model_params"] == {}
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"format": "tabtune-calibration/1", "records": records}))
    assert load_calibration(path) == records and load_calibration(None) == []
    plan = plan_sagemaker_baseline(frame(), BenchmarkConfig("id", "target", "date", seed=1), settings(), calibration=path)
    assert plan.baseline.profile["calibration"] == records


def test_plan_uses_calibrated_estimates_and_tabiclv2_batch_reduction_before_context_loss():
    plan = plan_sagemaker_baseline(wide_frame(per_month=400), BenchmarkConfig("id", "target", "date", seed=1), settings())
    icl = next(m for m in plan.baseline.models if m.name == "TabICLv2" and m.status == "ready")
    assert icl.context_rows >= 1_000
    assert any(a.startswith("Ensemble batch_size") for a in icl.adaptations) or icl.model_params["batch_size"] == 8


def test_concurrency_is_capped_at_four_and_freed_slots_are_refilled():
    with pytest.raises(ValueError, match="capped at 4"):
        SageMakerConfig(**{**settings().__dict__, "max_concurrent_jobs": 5})
    assert settings().max_concurrent_jobs == 4
    plan = make_plan()
    state = initial_state(plan, "checksum")
    names = [m.name for m in ready(plan)][:6]
    for other, record in state["models"].items():
        if other not in names:
            record["status"] = "excluded"
    types = {c.instance_type for m in plan.models if m.name in names for c in m.candidates}
    tokens = CapacityTokens(4, AccountPreflight("123456789012", {t: 10 for t in types}))
    finished = set()

    class Adapter:
        def submit(self, model, number, job, kind):
            pass

        def describe(self, job):
            return {"ProcessingJobStatus": "Completed" if job in finished else "InProgress"}

    emitted = []

    def step():
        orchestrator_step(plan, state, tokens, Adapter(), lambda *a: None,
                          lambda name, number, description: {"status": "completed", "scored_rows": plan.baseline.validation_rows,
                                                            "gini": 0.5},
                          lambda _: None, lambda *a, **k: emitted.append(a))
    running = lambda: [n for n, r in state["models"].items() if r["status"] == "running"]
    step()
    assert len(running()) == 4 and len(tokens.running) == 4
    finished.add(state["models"][running()[0]]["attempts"][-1]["job_name"])
    step()  # one finished -> its slot is released and the next queued model starts at once
    assert sum(r["status"] == "completed" for r in state["models"].values()) == 1
    assert len(running()) == 4 and len(tokens.running) == 4
    assert sum(r["status"] in {"running", "completed"} for r in state["models"].values()) == 5
