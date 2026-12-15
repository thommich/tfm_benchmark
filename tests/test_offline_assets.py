import json
import socket
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tabtune_baseline import offline_assets as oa
from tabtune_baseline.cloud_preflight import inspect_account
from tabtune_baseline.models import SageMakerConfig
from test_sagemaker_contracts import settings

IMAGE = ("763104351884.dkr.ecr.sa-east-1.amazonaws.com/pytorch-training:"
         "2.9.0-gpu-py312-cu130-ubuntu22.04-sagemaker-v2.2-2026-09-07-22-13-38")


def test_isolation_requires_offline_assets_prefix():
    with pytest.raises(ValueError, match="offline_assets_uri"):
        replace(settings(), offline_assets_uri=None)
    with pytest.raises(ValueError, match="not a bucket root"):
        replace(settings(), offline_assets_uri="s3://private-benchmark/")
    assert replace(settings(), network_isolation=False, offline_assets_uri=None).network_isolation is False


def test_image_tag_parsing():
    assert oa.image_python_tag(IMAGE) == "312"
    assert oa.image_torch_version(IMAGE) == "2.9.0"
    with pytest.raises(ValueError, match="Python version"):
        oa.image_python_tag("123456789012.dkr.ecr.sa-east-1.amazonaws.com/x:v1")
    assert oa._owned_by_image("nvidia-cudnn-cu13") and oa._owned_by_image("torch")
    assert not oa._owned_by_image("pandas")


def good_manifest(**changes):
    manifest = {"wheelhouse": {"python_tag": "312", "wheels": 10, "tabtune_baseline_requirements": ["pandas"]},
                "tabtune_version": "0.2.1", "models": {"TabPFN": {"status": "ok"},
                "Mitra": {"status": "failed", "phase": "offline", "reason": "URLError: no network"}}}
    manifest.update(changes)
    return manifest


def test_manifest_check_blocks_models_without_offline_path():
    problems, blocked = oa.check_manifest(good_manifest(), IMAGE, "0.2.1")
    assert problems == [] and list(blocked) == ["Mitra"] and "no network" in blocked["Mitra"]


@pytest.mark.parametrize("manifest, tabtune, text", [
    (None, "0.2.1", "run prepare_offline_assets"),
    (good_manifest(wheelhouse=None), "0.2.1", "wheelhouse has not been built"),
    (good_manifest(wheelhouse={"python_tag": "311", "tabtune_baseline_requirements": []}), "0.2.1", "CPython 311"),
    (good_manifest(), "0.3.0", "rebuild"),
    ({"wheelhouse": good_manifest()["wheelhouse"], "tabtune_version": "0.2.1"}, "0.2.1", "checkpoints have not been staged"),
])
def test_manifest_check_problems(manifest, tabtune, text):
    problems, _ = oa.check_manifest(manifest, IMAGE, tabtune)
    assert any(text in p for p in problems)


class FakeS3:
    def __init__(self, manifest):
        self.manifest = manifest

    def get_object(self, Bucket, Key):
        assert Key == "offline/offline_manifest.json"
        if self.manifest is None:
            error = Exception("missing")
            error.response = {"Error": {"Code": "NoSuchKey"}}
            raise error
        return {"Body": SimpleNamespace(read=lambda: json.dumps(self.manifest).encode())}

    def __getattr__(self, name):
        return lambda *a, **k: {"LocationConstraint": "sa-east-1"} if name == "get_bucket_location" else {}


def fake_session(manifest):
    class Client(FakeS3):
        def get_caller_identity(self):
            return {"Account": "123456789012"}

        def get_paginator(self, name):
            return self

        def paginate(self, **kwargs):
            return []

    return SimpleNamespace(client=lambda service: Client(manifest))


def test_preflight_uses_manifest(monkeypatch):
    monkeypatch.setattr("importlib.metadata.version", lambda name: "0.2.1")
    cloud = replace(settings(), image_uri=IMAGE.replace("763104351884", "123456789012"))
    result = inspect_account(cloud, session=fake_session(good_manifest()))
    assert set(result.offline_blocked) == {"Mitra"}
    with pytest.raises(RuntimeError, match="offline assets are not usable"):
        inspect_account(cloud, session=fake_session(None))


def test_blocked_model_is_not_submitted():
    from tabtune_baseline.cloud_preflight import AccountPreflight
    from tabtune_baseline.cloud_runtime import _preflight_models
    from tabtune_baseline import BenchmarkConfig, plan_sagemaker_baseline
    from test_baseline import frame
    plan = plan_sagemaker_baseline(frame(), BenchmarkConfig("id", "target", "date"), settings())
    ready = next(m.name for m in plan.models if m.candidates)
    state = {"models": {m.name: {"status": "pending"} for m in plan.models}}
    events = []
    account = AccountPreflight("123456789012", offline_blocked={ready: "No offline load path verified"})
    _preflight_models(plan, state, account, lambda kind, **f: events.append((kind, f)))
    assert state["models"][ready]["status"] == "blocked"
    assert "offline" in state["models"][ready]["reason"].lower()


def test_network_guard_blocks_external_but_not_loopback():
    code = ("import socket; from tabtune_baseline.offline_assets import block_network; block_network()\n"
            "s=socket.socket(); s.bind(('127.0.0.1',0)); s.listen(); c=socket.socket(); "
            "c.connect(s.getsockname()); print('loopback ok')\n"
            "try:\n socket.create_connection(('example.com',443),timeout=2)\nexcept OSError as e: print('blocked')")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert out.stdout.split() == ["loopback", "ok", "blocked"], out.stderr


def test_upload_tree_follows_symlinks_and_skips_blobs(tmp_path):
    (tmp_path / "hub/models--a/blobs").mkdir(parents=True)
    (tmp_path / "hub/models--a/snapshots/h").mkdir(parents=True)
    blob = tmp_path / "hub/models--a/blobs/abc"
    blob.write_bytes(b"weights")
    (tmp_path / "hub/models--a/snapshots/h/model.bin").symlink_to(blob)
    uploaded = {}
    s3 = SimpleNamespace(upload_file=lambda path, bucket, key, ExtraArgs: uploaded.update({key: ExtraArgs}))
    assert oa.upload_tree(s3, "s3://b/offline/checkpoints/", tmp_path) == 1
    assert list(uploaded) == ["offline/checkpoints/hub/models--a/snapshots/h/model.bin"]
    assert uploaded[next(iter(uploaded))] == {"ServerSideEncryption": "AES256"}


def test_warm_checkpoints_requires_offline_success(monkeypatch, tmp_path):
    calls = []

    def fake_run(model, cache, *, offline, timeout):
        calls.append((model, offline))
        if model == "Bad" and not offline:
            return {"status": "failed", "reason": "gated repo"}
        if model == "Net" and offline:
            return {"status": "failed", "reason": "URLError"}
        return {"status": "ok"}

    monkeypatch.setattr(oa, "_run_model", fake_run)
    result = oa.warm_checkpoints(tmp_path, ["Good", "Bad", "Net", "XRFM"], log=lambda m: None)
    assert [result[n]["status"] for n in ("Good", "Bad", "Net", "XRFM")] == ["ok", "failed", "failed", "skipped"]
    assert result["Net"]["phase"] == "offline" and result["Bad"]["phase"] == "online"
    assert ("Bad", True) not in calls and ("XRFM", False) not in calls


def test_entry_installs_from_wheelhouse_without_index(monkeypatch, tmp_path):
    import zipfile
    from tabtune_baseline import processing_entry
    code, wheelhouse = tmp_path / "code", tmp_path / "wheelhouse"
    code.mkdir(); wheelhouse.mkdir()
    with zipfile.ZipFile(code / "code.zip", "w") as z:
        z.writestr("requirements.txt", "pandas\n")
    commands = []
    monkeypatch.setattr(processing_entry.subprocess, "run", lambda cmd, **k: commands.append(cmd))
    monkeypatch.setattr(sys, "path", list(sys.path))
    processing_entry.bootstrap(code, tmp_path / "target", wheelhouse)
    install = commands[0]
    assert "--no-index" in install and install[install.index("--find-links") + 1] == str(wheelhouse)
    commands.clear()
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    processing_entry.bootstrap(code, tmp_path / "target2", tmp_path / "missing")
    assert "--no-index" not in commands[0]
