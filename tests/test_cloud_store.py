import io
import json
from dataclasses import asdict

from tabtune_baseline.cloud_store import LeaseHeld, S3RunStore
import pytest
from threading import Event
from tabtune_baseline.cloud_scheduler import (initial_state, reconcile_submission_intents,
                                               restore_tokens, orchestrator_step)
from tabtune_baseline.cloud_preflight import AccountPreflight
from tabtune_baseline import BenchmarkConfig, plan_sagemaker_baseline
from test_baseline import frame
from test_sagemaker_contracts import settings


class S3Error(Exception):
    def __init__(self, code):
        self.response = {"Error": {"Code": code}}


class FakeS3:
    def __init__(self):
        self.objects = {}
        self.serial = 0

    def get_object(self, *, Bucket, Key):
        if Key not in self.objects:
            raise S3Error("NoSuchKey")
        body, tag = self.objects[Key]
        return {"Body": io.BytesIO(body), "ETag": tag}

    def put_object(self, *, Bucket, Key, Body, IfNoneMatch=None, IfMatch=None, **kwargs):
        if IfNoneMatch == "*" and Key in self.objects:
            raise S3Error("PreconditionFailed")
        if IfMatch and (Key not in self.objects or self.objects[Key][1] != IfMatch):
            raise S3Error("PreconditionFailed")
        self.serial += 1
        tag = f'"{self.serial}"'
        self.objects[Key] = (Body, tag)
        return {"ETag": tag}

    def upload_file(self, path, bucket, key, ExtraArgs=None):
        self.put_object(Bucket=bucket, Key=key, Body=open(path, "rb").read())

    def download_file(self, bucket, key, path):
        with open(path, "wb") as stream:
            stream.write(self.objects[key][0])

    def delete_object(self, *, Bucket, Key):
        del self.objects[Key]


def test_conditional_lease_excludes_duplicate_scheduler():
    s3 = FakeS3()
    first = S3RunStore(s3, "s3://bucket/run/1/")
    second = S3RunStore(s3, "s3://bucket/run/1/")
    assert first.acquire_lease()
    assert not second.acquire_lease()
    first.renew_lease()
    first.release_lease()
    assert second.acquire_lease()


def test_state_writes_are_fenced_by_lease_and_etag():
    s3 = FakeS3()
    store = S3RunStore(s3, "s3://bucket/run/1/")
    with pytest.raises(LeaseHeld):
        store.put_state({"version": 1})
    assert store.acquire_lease()
    store.put_state({"version": 1})
    store.put_json("state.json", {"version": 2})
    with pytest.raises(LeaseHeld, match="changed under another scheduler"):
        store.put_state({"version": 3})


def test_heartbeat_renews_lease_during_long_work():
    from tabtune_baseline.cloud_runtime import _LeaseHeartbeat
    store = S3RunStore(FakeS3(), "s3://bucket/run/1/")
    assert store.acquire_lease()
    original_etag = store.lease_etag
    renewed = Event()
    original_renew = store.renew_lease
    def observe_renew():
        original_renew()
        renewed.set()
    store.renew_lease = observe_renew
    heartbeat = _LeaseHeartbeat(store, interval=0.01)
    heartbeat.start()
    try:
        assert renewed.wait(1)
    finally:
        heartbeat.stop()
    assert store.lease_etag != original_etag


def test_resume_reconciles_name_before_dispatch_and_preserves_concurrency():
    plan = plan_sagemaker_baseline(frame(), BenchmarkConfig("id", "target", "date"), settings())
    state = initial_state(plan, "checksum")
    model = next(m for m in plan.baseline.models if m.status == "ready")
    for name, record in state["models"].items():
        if name != model.name:
            record["status"] = "excluded"
    candidate = next(m.candidates[0] for m in plan.models if m.name == model.name)
    job = "known-job"
    state["submission_intents"][job] = {"model": model.name, "number": 1,
                                         "job_name": job, "instance_type": candidate.instance_type,
                                         "status": "submitting"}
    class Adapter:
        submits = 0
        def describe(self, name):
            return {"ProcessingJobStatus": "InProgress"}
        def submit(self, *args):
            self.submits += 1
    adapter = Adapter()
    persist = lambda _: None
    emit = lambda *args, **kwargs: None
    reconcile_submission_intents(state, adapter, persist, emit)
    account = AccountPreflight("123456789012", {candidate.instance_type: 1},
                               {candidate.instance_type: 1}, active_job_names={job})
    tokens = restore_tokens(plan, state, account)
    orchestrator_step(plan, state, tokens, adapter, lambda *args: None,
                      lambda *args: {}, persist, emit)
    assert len(state["models"][model.name]["attempts"]) == 1
    assert adapter.submits == 0 and len(tokens.running) == 1


def test_resume_does_not_subtract_completed_own_job_from_external_count():
    plan = plan_sagemaker_baseline(frame(), BenchmarkConfig("id", "target", "date"), settings())
    state = initial_state(plan, "checksum")
    model = next(m for m in plan.baseline.models if m.status == "ready")
    candidate = next(m.candidates[0] for m in plan.models if m.name == model.name)
    state["models"][model.name]["status"] = "running"
    state["models"][model.name]["attempts"] = [{"job_name": "completed-own-job",
                                                   "instance_type": candidate.instance_type}]
    account = AccountPreflight("123456789012", {candidate.instance_type: 1},
                               {candidate.instance_type: 1}, active_job_names={"external-job"})
    tokens = restore_tokens(plan, state, account)
    assert tokens.preflight.active_jobs[candidate.instance_type] == 1
    assert not tokens.available(candidate)


def test_resume_restores_kms_before_lease_write(tmp_path, monkeypatch):
    from dataclasses import replace
    import tabtune_baseline.cloud_runtime as runtime
    plan = plan_sagemaker_baseline(frame(), BenchmarkConfig("id", "target", "date"),
                                   replace(settings(), kms_key_id="arn:aws:kms:sa-east-1:123456789012:key/test"))
    state = initial_state(plan, "checksum")
    s3 = FakeS3()
    store = S3RunStore(s3, "s3://bucket/run/1/", kms_key_id=plan.cloud.kms_key_id)
    store.put_json("plan.json", plan.to_dict())
    store.put_json("state.json", state)
    class Session:
        def client(self, name):
            assert name == "s3"
            return s3
    monkeypatch.setattr(runtime, "_session", lambda region: Session())
    seen = {}
    def fake_drive(plan, state, store, session, output_dir):
        seen["kms"] = store.kms_key_id
        return object()
    monkeypatch.setattr(runtime, "_drive", fake_drive)
    runtime.resume_run(store.run_uri, tmp_path)
    assert seen["kms"] == plan.cloud.kms_key_id


def test_terminal_report_includes_registry_and_deletes_input_after_copy(tmp_path):
    from tabtune_baseline.cloud_artifacts import finalize_run
    plan = plan_sagemaker_baseline(frame(), BenchmarkConfig("id", "target", "date"), settings())
    state = initial_state(plan, "checksum")
    state["status"] = "terminal"
    for record in state["models"].values():
        record["status"] = "excluded"
        record["reason"] = "fixture"
    s3 = FakeS3()
    store = S3RunStore(s3, "s3://bucket/run/1/")
    data = tmp_path / "input.parquet"
    frame().to_parquet(data, index=False)
    store.upload_file("staged/input.parquet", data)
    assert store.acquire_lease()
    store.put_state(state)
    result = finalize_run(plan, state, store, tmp_path / "results")
    assert len(result.local_result.models) == len(plan.baseline.models)
    assert (tmp_path / "results" / plan.run_id / "report.html").is_file()
    assert store.key("staged/input.parquet") not in s3.objects
    assert store.key("report.html") in s3.objects


def test_finalize_adds_baseline_metrics_confidence_intervals_and_flags(tmp_path):
    import json
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    from tabtune_baseline.cloud_artifacts import finalize_run
    from test_baseline import wide_frame
    df = wide_frame(per_month=60)
    df["gbm"] = df["f0"] * 0.8 + np.random.default_rng(2).normal(size=len(df))
    config = BenchmarkConfig("id", "target", "date", seed=5, baseline_score_col="gbm", bootstrap_samples=50,
                             include_noncommercial=True)
    plan = plan_sagemaker_baseline(df, config, settings())
    state = initial_state(plan, "checksum")
    state["status"] = "terminal"
    name = next(m.name for m in plan.baseline.models if m.status == "ready" and not m.commercial_ok)
    for model, record in state["models"].items():
        if model != name:
            record["status"], record["reason"] = "excluded", "fixture"
    oot = df[df["date"] >= "2025-10-01"]
    score = (oot["f0"] + oot["f1"] * 0.5).to_numpy()
    probability = 1 / (1 + np.exp(-score))
    auc = float(roc_auc_score(oot["target"], probability))
    s3 = FakeS3()
    store = S3RunStore(s3, "s3://bucket/run/1/")
    data = tmp_path / "input.parquet"
    df.to_parquet(data, index=False)
    store.upload_file("staged/input.parquet", data)
    scores = tmp_path / "scores.parquet"
    pd.DataFrame({"id": oot["id"].to_numpy(), "target": oot["target"].to_numpy(),
                  "score_positive": probability}).to_parquet(scores, index=False)
    store.upload_file(f"attempts/{name}/1/scores.parquet", scores)
    record = state["models"][name]
    record["status"] = "completed"
    record["attempts"] = [{"number": 1, "job_name": "j"}]
    record["result"] = {"name": name, "status": "completed", "auc": auc, "gini": 2 * auc - 1,
                        "scored_rows": len(oot), "context_rows": 100, "feature_count": 6, "seconds": 1.0,
                        "commercial_ok": False, "prediction_batch_rows": 64, "model_params": {},
                        "memory": {"peak_vram_reserved_gib": 5.5, "peak_host_rss_gib": 3.0, "gpu_total_gib": 24.0}}
    assert store.acquire_lease()
    store.put_state(state)
    finalize_run(plan, state, store, tmp_path / "results")
    out = json.loads((tmp_path / "results" / plan.run_id / "results.json").read_text())
    model = next(m for m in out["models"] if m["name"] == name)
    assert model["gini_ci"][0] < model["gini"] < model["gini_ci"][1]
    assert model["delta_vs_baseline"]["ci"] and model["ks"] > 0 and model["monthly_gini"]
    assert out["baselines"][0]["name"] == "GBM (as provided)" and out["baselines"][0]["comparison_reference"]
    assert out["seed"] == 5 and out["baseline_error"] is None
    calibration = json.loads((tmp_path / "results" / plan.run_id / "calibration.json").read_text())
    assert calibration["records"][0]["model"] == name and calibration["records"][0]["peak_vram_reserved_gib"] == 5.5
    assert store.key("calibration.json") in s3.objects
    html = (tmp_path / "results" / plan.run_id / "report.html").read_text()
    assert "NOT FOR COMMERCIAL USE" in html and "GBM (as provided)" in html
