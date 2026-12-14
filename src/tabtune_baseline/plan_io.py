"""Editable plan files.

``save_plan`` writes the reviewed plan as JSON. ``load_plan`` accepts only a bounded set of
edits, re-estimates memory and instances for edited models, and re-seals the plan identity:

* per model: ``context_rows`` and ``prediction_batch_rows`` (never above the planned values),
  ``model_params`` (batch_size, n_estimators, kv_cache, offload_mode), for ``strategy: "peft"`` entries
  also ``tuning_params`` (learning_rate, support/query size, n_episodes, peft_config, epochs) and
  ``training`` (epoch_ladder, patience, es_eval_rows), and ``status``
  (a ready model may be set to ``"excluded"``; nothing excluded can become ready);
* per model in ``cloud``: ``pinned_instance`` (an instance type whose VRAM covers the estimate).

Everything else (data fingerprint, split, seed, features, licenses, weights, cloud settings) is
covered by a fixed digest; changing it is rejected, so re-plan instead.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .cloud_catalog import processing_catalog, suitable_candidates
from .cloud_estimate import estimate_for_item
from .models import BenchmarkConfig, ModelPlan, SageMakerPlan
from . import peft as peft_mod

FORMAT = "tabtune-plan/1"
EDITABLE_MODEL_FIELDS = ("context_rows", "prediction_batch_rows", "model_params", "status", "reason", "adaptations",
                         "tuning_params", "training")
EDITABLE_PARAM_KEYS = {"batch_size", "n_estimators", "kv_cache", "offload_mode"}
GUIDE = [
    "Edit only: baseline.models[*].context_rows / prediction_batch_rows / model_params / status (to 'excluded'),",
    "and models[*].pinned_instance. Values above the planned context or batch are rejected.",
    "Load with tabtune_baseline.load_plan(path): it re-estimates memory, refreshes instance choices and re-seals.",
    "Edit 'plan' only; 'planned' and 'fixed_digest' are the reference the edits are checked against.",
]


def _fixed_digest(plan: dict[str, Any]) -> str:
    data = copy.deepcopy(plan)
    data.pop("identity", None)
    data.pop("created_utc", None)
    for model in data["baseline"]["models"]:
        for key in EDITABLE_MODEL_FIELDS:
            model.pop(key, None)
    for model in data["models"]:
        for key in ("estimate", "candidates", "unavailable_reasons", "recommended_instance", "pinned_instance"):
            model.pop(key, None)
    data["baseline"]["profile"].pop("calibration", None)
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     default=str).encode()).hexdigest()


def save_plan(plan: SageMakerPlan, path: str | Path) -> Path:
    path = Path(path)
    data = plan.to_dict()
    planned = {m["name"]: {"status": m["status"], "context_rows": m["context_rows"],
                           "prediction_batch_rows": m["prediction_batch_rows"],
                           "tuning_params": m["tuning_params"], "training": m["training"]}
               for m in data["baseline"]["models"]}
    summary = [{"model": c.name, "recommended_instance": c.recommended_instance,
                "vram_gib_needed": c.estimate.get("vram_per_gpu_gib"),
                "basis": c.estimate.get("basis")} for c in plan.models if c.estimate]
    document = {"format": FORMAT, "saved_utc": datetime.now(timezone.utc).isoformat(), "how_to_edit": GUIDE,
                "summary": summary, "planned": planned, "fixed_digest": _fixed_digest(data), "plan": data}
    path.write_text(json.dumps(document, indent=2, default=str), encoding="utf-8")
    return path


def _validate_edits(document: dict[str, Any]) -> None:
    data = document["plan"]
    if _fixed_digest(data) != document["fixed_digest"]:
        raise ValueError("The plan was edited outside the editable fields; create a new plan instead")
    planned = document["planned"]
    train_rows = data["baseline"]["train_rows"]
    by_cloud = {m["name"]: m for m in data["models"]}
    for model in data["baseline"]["models"]:
        original = planned[model["name"]]
        name = model["name"]
        if model["status"] != original["status"]:
            if model["status"] != "excluded" or original["status"] != "ready":
                raise ValueError(f"{name}: status may only change from ready to excluded")
            model["reason"] = model.get("reason") or "Excluded by the user in the plan file"
            continue
        if model["status"] != "ready":
            continue
        if not 2 <= model["context_rows"] <= min(original["context_rows"], train_rows):
            raise ValueError(f"{name}: context_rows must be between 2 and the planned {original['context_rows']}")
        if not 1 <= model["prediction_batch_rows"] <= original["prediction_batch_rows"]:
            raise ValueError(f"{name}: prediction_batch_rows must be between 1 and the planned "
                             f"{original['prediction_batch_rows']}")
        extra = set(model["model_params"]) - EDITABLE_PARAM_KEYS - {"use_pretrained_weights"}
        if extra:
            raise ValueError(f"{name}: model_params {sorted(extra)} cannot be edited")
        if model["model_params"].get("use_pretrained_weights", True) is not True:
            raise ValueError(f"{name}: use_pretrained_weights must stay true (zero-shot comparison)")
        if model.get("strategy", "inference") == "peft":
            config = BenchmarkConfig(**data["baseline"]["config"])
            item = ModelPlan(**model)
            peft_mod.validate_peft_item(item, config, peft_mod.peft_support(item.registry_name, config))
            if item.training.get("es_eval_rows") and item.training["es_eval_rows"] > 1_000_000:
                raise ValueError(f"{name}: es_eval_rows is capped at 1,000,000")
        elif model["tuning_params"] != original["tuning_params"] or model["training"] != original["training"]:
            raise ValueError(f"{name}: tuning_params/training can only be edited for PEFT scenarios")
    for name, cloud in by_cloud.items():
        pin = cloud.get("pinned_instance")
        if pin and not isinstance(pin, str):
            raise ValueError(f"{name}: pinned_instance must be an instance type string")


def load_plan(path: str | Path, *, refresh_prices: bool = True) -> SageMakerPlan:
    path = Path(path)
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("format") != FORMAT:
        raise ValueError(f"Not a {FORMAT} plan file")
    _validate_edits(document)
    data = document["plan"]
    plan = _build_unsealed(data)
    _reestimate(plan, document["planned"], refresh_prices)
    plan.identity = plan.compute_identity()
    plan.validate_identity()
    return plan


def _build_unsealed(data: dict[str, Any]) -> SageMakerPlan:
    from .models import CloudModelPlan, InstanceCandidate, RunPlan, SageMakerConfig
    copy_ = dict(data)
    copy_["baseline"] = RunPlan.from_dict(copy_["baseline"])
    copy_["cloud"] = SageMakerConfig(**copy_["cloud"])
    copy_["models"] = [CloudModelPlan(**{**m, "candidates": [InstanceCandidate(**c) for c in m["candidates"]]})
                       for m in copy_["models"]]
    return SageMakerPlan(**copy_)


def _reestimate(plan: SageMakerPlan, planned: dict[str, Any], refresh_prices: bool) -> None:
    config = plan.baseline.config
    profile = plan.baseline.profile
    calibration = profile.get("calibration") or []
    catalog = source = priced_at = None
    base = {m.name: m for m in plan.baseline.models}
    for cloud in plan.models:
        item = base[cloud.name]
        if planned[cloud.name]["status"] == "ready" and item.status == "excluded":
            cloud.estimate, cloud.candidates, cloud.recommended_instance, cloud.pinned_instance = {}, [], None, None
            cloud.unavailable_reasons = [item.reason or "Excluded by the user"]
            continue
        if item.status != "ready":
            continue
        changed = (item.context_rows != planned[cloud.name]["context_rows"] or
                   item.prediction_batch_rows != planned[cloud.name]["prediction_batch_rows"] or
                   item.tuning_params != planned[cloud.name]["tuning_params"] or
                   item.training != planned[cloud.name]["training"] or
                   cloud.pinned_instance is not None)
        if not changed and cloud.estimate:
            continue
        if catalog is None:
            catalog, source, priced_at = processing_catalog(plan.cloud, use_live=refresh_prices)
        estimate = estimate_for_item(profile, item, config.memory_safety_factor, calibration)
        candidates = suitable_candidates(estimate, plan.cloud, catalog, source, priced_at)
        pin = cloud.pinned_instance
        if pin:
            row = next((r for r in catalog if r["type"] == pin), None)
            if row is None:
                raise ValueError(f"{cloud.name}: pinned_instance {pin!r} is not a priced sa-east-1 Processing GPU type")
            need = estimate["vram_per_gpu_gib"]
            if row["vram_per_gpu_gib"] < need:
                raise ValueError(
                    f"{cloud.name}: {pin} has {row['vram_per_gpu_gib']} GiB per GPU but about {need} GiB are "
                    "needed; lower context_rows/prediction_batch_rows or pin a larger type")
            if row["ram_gib"] - 2 < estimate["cpu_ram_gib"]:
                raise ValueError(f"{cloud.name}: {pin} has too little host RAM for this model")
            pinned = [c for c in candidates if c.instance_type == pin]
            if not pinned:
                raise ValueError(f"{cloud.name}: {pin} is not available (price or disk) for this model")
            candidates = pinned + [c for c in candidates if c.instance_type != pin]
        cloud.estimate, cloud.candidates = estimate, candidates
        cloud.recommended_instance = candidates[0].instance_type if candidates else None
        cloud.unavailable_reasons = ([] if candidates else
                                     ["No priced sa-east-1 Processing GPU meets estimated RAM, per-GPU VRAM and EBS needs"])
