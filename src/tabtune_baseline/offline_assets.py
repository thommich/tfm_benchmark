"""Stage everything a network-isolated SageMaker job needs, from a machine that has internet access.

Jobs run with ``EnableNetworkIsolation=True``: no PyPI, no Hugging Face. Only S3 input channels
still work. ``prepare_offline_assets`` therefore builds, once per package/TabTune/image version:

* ``wheelhouse/``   every dependency as a wheel for the job image's Python and platform (the
                    image's own torch/CUDA stack is excluded; the job keeps using it);
* ``checkpoints/``  the model caches, filled by running each TabTune model once on a tiny
                    synthetic dataset, exactly as the job would load it;
* ``offline_manifest.json``  the outcome per model. After the online fill every model is run
                    again with the network blocked, and only a model that still works is ``ok``.
                    The others are blocked at launch with the recorded reason.

Run it from SageMaker Studio / a laptop / CI with internet access and an AWS profile that may write
to ``offline_assets_uri``. A GPU host gives the most faithful check, since some models need CUDA.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .offline_env import cache_env, configure_cache_env

MANIFEST_NAME = "offline_manifest.json"
PLATFORMS = ("manylinux_2_28_x86_64", "manylinux_2_27_x86_64", "manylinux_2_17_x86_64",
             "manylinux2014_x86_64", "manylinux_2_5_x86_64", "manylinux1_x86_64", "linux_x86_64")
# The job image already ships these; pip must never replace them (see processing_entry).
IMAGE_OWNED = {"torch", "torchvision", "torchaudio", "triton"}
# Never listed for offline staging: trained from scratch, there are no weights to stage.
NO_WEIGHTS = {"XRFM"}


def _owned_by_image(name: str) -> bool:
    name = name.lower().replace("_", "-")
    return name in IMAGE_OWNED or name.startswith("nvidia-")


def image_python_tag(image_uri: str) -> str:
    """'312' for a DLC tag such as ...-gpu-py312-cu130-..."""
    match = re.search(r"-py(\d)(\d+)(?:-|$)", image_uri)
    if not match:
        raise ValueError("Cannot read the Python version from image_uri (expected a DLC tag containing "
                         "'-py312-' or similar); pass python_version explicitly")
    return match.group(1) + match.group(2)


def image_torch_version(image_uri: str) -> str | None:
    match = re.search(r":(\d+\.\d+\.\d+)-", image_uri)
    return match.group(1) if match else None


# ----------------------------------------------------------------------------- wheelhouse

def _pip(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "pip", "--disable-pip-version-check", *args],
                          capture_output=True, text=True, check=False)


def _target_flags(python_tag: str) -> list[str]:
    flags = ["--only-binary=:all:", "--implementation", "cp", "--python-version", python_tag]
    for platform in PLATFORMS:
        flags += ["--platform", platform]
    return flags


def _host_matches_image(python_tag: str) -> bool:
    import platform
    return (platform.system() == "Linux" and platform.machine() in {"x86_64", "AMD64"}
            and f"{sys.version_info.major}{sys.version_info.minor}" == python_tag)


def build_wheelhouse(destination: Path, requirements: list[str], image_uri: str, *,
                     python_tag: str | None = None, log: Callable[[str], None] = print) -> list[str]:
    """Collect every dependency as a wheel for the job image's Python; return the wheel file names.

    On a linux x86_64 host with the image's Python version (e.g. a Studio JupyterLab space) pip
    resolves natively, so source-only packages (several TabTune dependencies have no wheel) are
    built into wheels. Any other host can only fetch ready-made binary wheels, which fails when a
    dependency has none. The image's own torch/CUDA stack is never collected.
    """
    from .cloud_code import runtime_requirements
    python_tag = python_tag or image_python_tag(image_uri)
    requirements = requirements or runtime_requirements()
    native = _host_matches_image(python_tag)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tabtune-wheelhouse-") as scratch:
        scratch = Path(scratch)
        (scratch / "requirements.txt").write_text("\n".join(requirements) + "\n", encoding="utf-8")
        constraints = scratch / "constraints.txt"
        torch_version = image_torch_version(image_uri)
        # Resolve against the image's torch so no dependency is chosen that needs a different one.
        constraints.write_text((f"torch=={torch_version}\n" if torch_version else ""), encoding="utf-8")
        report = scratch / "report.json"
        mode = "natively" if native else "for linux x86_64 from binary wheels only (use a linux x86_64 host with " \
                                         f"Python {python_tag[0]}.{python_tag[1:]} if this fails)"
        log(f"Resolving dependencies for CPython {python_tag} {mode} ...")
        flags = [] if native else [*_target_flags(python_tag), "--target", str(scratch / "target")]
        resolved = _pip("install", "--dry-run", "--ignore-installed", "--quiet", "--report", str(report),
                        "-c", str(constraints), "-r", str(scratch / "requirements.txt"), *flags)
        if resolved.returncode != 0:
            raise RuntimeError("Could not resolve the dependencies for the job image. Run prepare_offline_assets "
                               f"on a linux x86_64 host with Python {python_tag[0]}.{python_tag[1:]}.\n"
                               + resolved.stderr[-3000:])
        items = json.loads(report.read_text(encoding="utf-8"))["install"]
        pins = sorted({f"{i['metadata']['name']}=={i['metadata']['version']}" for i in items
                       if not _owned_by_image(i["metadata"]["name"])})
        log(f"Collecting {len(pins)} wheels (the image's torch/CUDA stack is excluded) ...")
        for start in range(0, len(pins), 25):
            part = (_pip("wheel", "--no-deps", "--quiet", "-w", str(destination), *pins[start:start + 25])
                    if native else
                    _pip("download", "--no-deps", "--quiet", "-d", str(destination),
                         *_target_flags(python_tag), *pins[start:start + 25]))
            if part.returncode != 0:
                raise RuntimeError("Wheel collection failed:\n" + part.stderr[-3000:])
    return sorted(p.name for p in destination.glob("*.whl"))


# ----------------------------------------------------------------------------- checkpoints

def _is_loopback(host: Any) -> bool:
    return isinstance(host, str) and (host in {"localhost", "::1", ""} or host.startswith("127."))


def block_network() -> None:
    """In-process guard: any non-loopback connection or DNS lookup raises, as it would in an isolated job."""
    real_connect, real_connect_ex, real_lookup = (socket.socket.connect, socket.socket.connect_ex,
                                                  socket.getaddrinfo)

    def _check(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6) and not _is_loopback(address[0]):
            raise OSError(f"network blocked (offline verification): {address[0]}")

    def connect(self, address):
        _check(self, address)
        return real_connect(self, address)

    def connect_ex(self, address):
        _check(self, address)
        return real_connect_ex(self, address)

    def lookup(host, *args, **kwargs):
        if not _is_loopback(host):
            raise socket.gaierror(f"network blocked (offline verification): {host}")
        return real_lookup(host, *args, **kwargs)

    socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo = connect, connect_ex, lookup


def _synthetic_frame():
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(0)
    n = 12 * 40
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"f{i}" for i in range(6)])
    y = (X["f0"] + 0.5 * X["f1"] + rng.normal(size=n) > 0.5).astype(int)
    months = np.repeat(pd.date_range("2025-01-01", periods=12, freq="MS"), 40)
    return X.assign(id=range(n), target=y, date=months)


def warm_model(model: str, cache_root: Path, *, offline: bool) -> dict[str, Any]:
    """Load ``model`` and score a tiny synthetic frame through the same code path as a job."""
    configure_cache_env(cache_root, offline=offline)
    if offline:
        block_network()
    try:
        from .cloud_planning import _remote_profile
        from .models import BenchmarkConfig
        from .planning import (_assemble_plan, _validate_config, resolve_seed, split_masks)
        from .worker import execute_model
        df = _synthetic_frame()
        config = resolve_seed(BenchmarkConfig("id", "target", "date", oot_months=2, seed=0,
                                              include_noncommercial=True))
        features, positive, negative = _validate_config(df, config)
        train, valid, source, cutoff = split_masks(df, config)
        profile = _remote_profile(df, features, train, valid)
        plan = _assemble_plan(df, config, features, positive, negative, train, valid, source, cutoff, profile)
        item = next((m for m in plan.models if m.name == model), None)
        if item is None:
            return {"status": "failed", "reason": "model is not in the TabTune registry"}
        if item.status != "ready":
            return {"status": "skipped", "reason": item.reason or item.status}
        import torch
        item.tuning_params = {"device": "cuda" if torch.cuda.is_available() else "cpu"}
        with tempfile.TemporaryDirectory() as scratch:
            execute_model(df, plan, item, Path(scratch) / "scores.parquet")
        return {"status": "ok", "device": item.tuning_params["device"]}
    except BaseException as exc:  # noqa: BLE001 - every failure mode must be recorded, not raised
        return {"status": "failed", "reason": f"{type(exc).__name__}: {str(exc)[:500]}",
                "traceback": traceback.format_exc()[-3000:]}


def _isolated(command: list[str]) -> list[str]:
    """Run inside an empty network namespace when the host allows it (also covers subprocesses)."""
    if shutil.which("unshare") and subprocess.run(["unshare", "--net", "--map-root-user", "true"],
                                                  capture_output=True).returncode == 0:
        quoted = " ".join(subprocess.list2cmdline([c]) if " " in c else c for c in command)
        return ["unshare", "--net", "--map-root-user", "sh", "-c",
                f"ip link set lo up >/dev/null 2>&1; exec {quoted}"]
    return command


def _run_model(model: str, cache_root: Path, *, offline: bool, timeout: int) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "result.json"
        command = [sys.executable, "-m", "tabtune_baseline.offline_assets", "warm-model",
                   "--model", model, "--cache", str(cache_root), "--out", str(out)]
        if offline:
            command = _isolated(command + ["--offline"])
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {"status": "failed", "reason": f"timed out after {timeout}s"}
        if out.exists():
            return json.loads(out.read_text(encoding="utf-8"))
        return {"status": "failed", "reason": "worker process died: " + (done.stderr or done.stdout)[-500:]}


def registry_models() -> list[str]:
    from tabtune.registry import list_models
    return [s.name for s in list_models(task="classification", strategy="inference")]


def warm_checkpoints(cache_root: Path, models: list[str] | None = None, *, timeout: int = 3600,
                     log: Callable[[str], None] = print) -> dict[str, dict[str, Any]]:
    """Fill ``cache_root`` online, then prove every model loads again with no network."""
    results: dict[str, dict[str, Any]] = {}
    for name in models or registry_models():
        if name in NO_WEIGHTS:
            results[name] = {"status": "skipped", "reason": "trains from scratch; no pretrained weights"}
            continue
        log(f"[{name}] downloading and loading (online) ...")
        online = _run_model(name, cache_root, offline=False, timeout=timeout)
        if online["status"] != "ok":
            results[name] = {**online, "phase": "online"}
            log(f"[{name}] {online['status']}: {online.get('reason')}")
            continue
        log(f"[{name}] verifying with the network blocked ...")
        offline = _run_model(name, cache_root, offline=True, timeout=timeout)
        results[name] = {**offline, "phase": "offline"}
        log(f"[{name}] {offline['status']}" + (f": {offline.get('reason')}" if offline["status"] != "ok" else ""))
    return results


# ----------------------------------------------------------------------------- S3

def _split(uri: str) -> tuple[str, str]:
    bucket, _, key = uri[5:].partition("/")
    return bucket, key.rstrip("/") + "/"


def upload_tree(s3, uri: str, root: Path, *, kms_key_id: str | None = None,
                skip_dirs: frozenset[str] = frozenset({"blobs", ".locks", ".no_exist"})) -> int:
    """Upload a directory. Symlinks are followed so HF snapshots become plain files (blobs are skipped)."""
    bucket, prefix = _split(uri)
    extra = ({"ServerSideEncryption": "aws:kms", "SSEKMSKeyId": kms_key_id} if kms_key_id
             else {"ServerSideEncryption": "AES256"})
    count = 0
    for folder, dirs, names in os.walk(root, followlinks=True):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for name in names:
            path = Path(folder) / name
            if path.is_file():
                s3.upload_file(str(path), bucket, prefix + path.relative_to(root).as_posix(), ExtraArgs=extra)
                count += 1
    return count


def load_manifest(s3, assets_uri: str) -> dict[str, Any] | None:
    bucket, prefix = _split(assets_uri)
    try:
        body = s3.get_object(Bucket=bucket, Key=prefix + MANIFEST_NAME)["Body"].read()
    except Exception as exc:
        if str(getattr(exc, "response", {}).get("Error", {}).get("Code", "")) in {"NoSuchKey", "404"}:
            return None
        raise
    return json.loads(body)


def check_manifest(manifest: dict[str, Any] | None, image_uri: str,
                   tabtune_version: str) -> tuple[list[str], dict[str, str]]:
    """(blocking problems, {model: reason it cannot run offline})."""
    if manifest is None:
        return (["offline_assets_uri has no offline_manifest.json: run prepare_offline_assets first"], {})
    problems: list[str] = []
    if not manifest.get("wheelhouse"):
        problems.append("the offline wheelhouse has not been built (prepare_offline_assets)")
    elif manifest["wheelhouse"].get("python_tag") != image_python_tag(image_uri):
        problems.append(f"the wheelhouse was built for CPython {manifest['wheelhouse'].get('python_tag')}, "
                        f"image_uri uses {image_python_tag(image_uri)}; rebuild it")
    elif manifest["wheelhouse"].get("tabtune_baseline_requirements") is None:
        problems.append("the wheelhouse manifest is incomplete; rebuild it")
    if manifest.get("tabtune_version") != tabtune_version:
        problems.append(f"offline assets were prepared with tabtune {manifest.get('tabtune_version')}, "
                        f"this environment has {tabtune_version}; rebuild them")
    if "models" not in manifest:
        problems.append("model checkpoints have not been staged (prepare_offline_assets)")
    blocked: dict[str, str] = {}
    for name, result in (manifest.get("models") or {}).items():
        if result.get("status") != "ok":
            blocked[name] = (f"No offline load path verified ({result.get('status')}, {result.get('phase', '-')}): "
                             f"{result.get('reason')}")
    return problems, blocked


def prepare_offline_assets(assets_uri: str, image_uri: str, *, models: list[str] | None = None,
                           wheelhouse: bool = True, checkpoints: bool = True,
                           workdir: str | Path | None = None, kms_key_id: str | None = None,
                           region: str = "sa-east-1", session=None, timeout: int = 3600,
                           log: Callable[[str], None] = print) -> dict[str, Any]:
    """Build the wheelhouse and checkpoint cache locally and upload them with a manifest.

    Needs internet access and (for the checkpoints) the ``tabtune`` environment. Safe to re-run;
    ``models`` limits the checkpoint step to some models and keeps the others' recorded results.
    """
    import importlib.metadata
    from .cloud_code import runtime_requirements
    if session is None:
        import boto3
        session = boto3.Session(region_name=region)
    s3 = session.client("s3")
    base = assets_uri.rstrip("/") + "/"
    manifest = load_manifest(s3, base) or {}
    work = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="tabtune-offline-"))
    if wheelhouse:
        requirements = runtime_requirements()
        wheels = build_wheelhouse(work / "wheelhouse", requirements, image_uri, log=log)
        log(f"Uploading {len(wheels)} wheels ...")
        upload_tree(s3, base + "wheelhouse/", work / "wheelhouse", kms_key_id=kms_key_id)
        manifest["wheelhouse"] = {"python_tag": image_python_tag(image_uri), "wheels": len(wheels),
                                  "tabtune_baseline_requirements": requirements}
    if checkpoints:
        cache = work / "checkpoints"
        cache.mkdir(parents=True, exist_ok=True)
        results = warm_checkpoints(cache, models, timeout=timeout, log=log)
        log("Uploading checkpoint cache ...")
        upload_tree(s3, base + "checkpoints/", cache, kms_key_id=kms_key_id)
        manifest["models"] = {**(manifest.get("models") or {}), **results}
    manifest.update({"tabtune_version": importlib.metadata.version("tabtune"), "image_uri": image_uri,
                     "created_utc": datetime.now(timezone.utc).isoformat()})
    bucket, prefix = _split(base)
    s3.put_object(Bucket=bucket, Key=prefix + MANIFEST_NAME, Body=json.dumps(manifest, indent=2).encode(),
                  ServerSideEncryption="aws:kms" if kms_key_id else "AES256",
                  **({"SSEKMSKeyId": kms_key_id} if kms_key_id else {}))
    log("Offline assets ready: " + base)
    for name, result in sorted((manifest.get("models") or {}).items()):
        if result.get("status") != "ok":
            log(f"  NOT AVAILABLE OFFLINE  {name}: {result.get('reason')}")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tabtune_baseline.offline_assets")
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="build and upload the wheelhouse and checkpoint cache")
    prep.add_argument("--assets-uri", required=True)
    prep.add_argument("--image-uri", required=True)
    prep.add_argument("--models", nargs="*")
    prep.add_argument("--skip-wheelhouse", action="store_true")
    prep.add_argument("--skip-checkpoints", action="store_true")
    prep.add_argument("--workdir")
    prep.add_argument("--kms-key-id")
    prep.add_argument("--region", default="sa-east-1")
    warm = sub.add_parser("warm-model", help="(internal) load one model on synthetic data")
    warm.add_argument("--model", required=True)
    warm.add_argument("--cache", required=True)
    warm.add_argument("--out", required=True)
    warm.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "warm-model":
        result = warm_model(args.model, Path(args.cache), offline=args.offline)
        Path(args.out).write_text(json.dumps(result), encoding="utf-8")
        return 0
    prepare_offline_assets(args.assets_uri, args.image_uri, models=args.models,
                           wheelhouse=not args.skip_wheelhouse, checkpoints=not args.skip_checkpoints,
                           workdir=args.workdir, kms_key_id=args.kms_key_id, region=args.region)
    return 0


if __name__ == "__main__":
    sys.exit(main())
