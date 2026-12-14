"""Per-model GPU/host memory estimates, with measured-peak calibration.

The planner recommends the cheapest instance whose per-GPU VRAM, host RAM and disk cover
the estimate. A wrong (too small) estimate wastes money on OOM retries, so the estimate is
deliberately conservative: an analytic model (architecture-aware, uncalibrated) times a
safety factor, replaced by measured peaks from earlier real runs when available.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GIB = 1024 ** 3
CALIBRATED_MARGIN = 1.2
EXTRAPOLATION_LIMIT = 4.0
EXTRAPOLATION_MARGIN = 1.5
OFFLOAD_CONTEXT_TOKENS = 2_000_000
CHUNKED_CONTEXT_TOKENS = 4_000_000


@dataclass(frozen=True)
class Arch:
    """Coarse activation model: ``live`` tensors of ``dim`` per token, ``group`` features per token."""

    floor_gib: float     # weights + CUDA context + allocator slack
    dim: int
    live: int
    bytes_per: int = 2
    group: int = 1
    heads: int = 8


# Floors are kept from the first release (conservative); dims are public architecture sizes,
# `live` is a deliberately generous count of simultaneously live activation tensors.
PROFILES = {
    "TabPFN": Arch(floor_gib=8, dim=192, live=24, group=3),
    "TabICLv2": Arch(floor_gib=12, dim=128, live=6),
    "Mitra": Arch(floor_gib=12, dim=512, live=14),
    "MitraV2": Arch(floor_gib=12, dim=512, live=14),
}
DEFAULT_ARCH = Arch(floor_gib=10, dim=256, live=16)


def _ensemble(model_name: str, model_params: dict[str, Any]) -> int:
    if model_name == "TabICLv2":
        return max(1, min(int(model_params.get("batch_size", 8)), int(model_params.get("n_estimators", 8))))
    return 1


def analytic_vram_gib(model_name: str, ctx: int, feats: int, batch: int,
                      model_params: dict[str, Any] | None = None) -> tuple[float, dict[str, float]]:
    """Unscaled peak per-GPU VRAM (GiB) and its components."""
    params = model_params or {}
    arch = PROFILES.get(model_name, DEFAULT_ARCH)
    groups = math.ceil(feats / arch.group)
    ctx_tokens = ctx * groups
    if params.get("kv_cache") or params.get("offload_mode"):
        ctx_tokens = min(ctx_tokens, OFFLOAD_CONTEXT_TOKENS)  # the cache lives off-GPU
    elif model_name == "TabICLv2":
        ctx_tokens = min(ctx_tokens, CHUNKED_CONTEXT_TOKENS)  # column embedding is processed in chunks
    ens = _ensemble(model_name, params)
    activations = arch.live * arch.bytes_per * arch.dim * (ctx_tokens + batch * groups) * ens / GIB
    # Query-to-context attention scores, assuming fp32 and no fused kernel (worst case).
    attention = batch * ctx * arch.heads * 4 * ens / GIB
    return arch.floor_gib + activations + attention, {
        "floor_gib": arch.floor_gib, "activations_gib": round(activations, 3), "attention_gib": round(attention, 3)}


TRAIN_ACT_FACTOR = 3.0      # saved activations + gradients versus a forward-only pass
TRAIN_LAYERS = 12           # attention score maps kept for backward (generous)
TRAIN_FIXED_GIB = 0.75      # LoRA weights, Adam state, allocator slack


def analytic_training_vram_gib(arch_name: str, feats: int, tuning: dict[str, Any]) -> tuple[float, dict[str, float]]:
    """Unscaled extra VRAM of one PEFT episode (support + query rows), on top of the weights floor."""
    arch = PROFILES.get(arch_name, DEFAULT_ARCH)
    episode = int(tuning.get("support_size", 512)) + int(tuning.get("query_size", 256))
    groups = math.ceil(feats / arch.group)
    acts = TRAIN_ACT_FACTOR * arch.live * arch.bytes_per * arch.dim * episode * groups / GIB
    attention = TRAIN_LAYERS * episode * episode * arch.heads * 4 / GIB
    # The best-so-far pipeline stays resident while the next ladder rung trains: one more weights copy.
    extra = arch.floor_gib + TRAIN_FIXED_GIB
    return acts + attention + extra, {"training_activations_gib": round(acts, 3),
                                      "training_attention_gib": round(attention, 3),
                                      "training_extra_gib": round(extra, 3)}


def analytic_host_gib(profile: dict[str, Any], ctx: int, feats: int, model_name: str,
                      model_params: dict[str, Any] | None = None) -> float:
    row_bytes = max(1, profile["dataframe_bytes"] / profile["rows"])
    reference = max(row_bytes * ctx, ctx * feats * 8)
    validation = max(row_bytes * profile["validation_rows"], profile["validation_rows"] * feats * 8)
    host = 6 + (profile["dataframe_bytes"] * 4 + reference * 4 + validation * 2) / GIB
    params = model_params or {}
    if params.get("kv_cache") or params.get("offload_mode"):
        arch = PROFILES.get(model_name, DEFAULT_ARCH)
        host += ctx * math.ceil(feats / arch.group) * arch.dim * arch.bytes_per * 2 / GIB * 0.25
    return host


def load_calibration(source: Any) -> list[dict[str, Any]]:
    """Records from ``calibration.json`` (written next to every run's results) or a list."""
    if source is None:
        return []
    if isinstance(source, (str, Path)):
        source = json.loads(Path(source).read_text(encoding="utf-8"))
    if isinstance(source, dict):
        source = source.get("records", [])
    return [dict(r) for r in source if r.get("peak_vram_reserved_gib") or r.get("peak_ram_gib")]


def calibration_records_from_results(results: dict[str, Any], plan_attempts: dict[str, list[dict]],
                                     image_uri: str | None = None) -> list[dict[str, Any]]:
    """Turn a finished run's measured peaks into reusable calibration records."""
    records = []
    for model in results.get("models", []):
        memory = model.get("memory") or {}
        if model.get("status") != "completed" or not memory:
            continue
        attempts = plan_attempts.get(model["name"]) or [{}]
        params = {k: v for k, v in (model.get("model_params") or {}).items()
                  if k in {"batch_size", "n_estimators", "kv_cache", "offload_mode"}}
        tuning = {k: v for k, v in (model.get("tuning_params") or {}).items()
                  if k in {"support_size", "query_size", "n_episodes", "epochs"}}
        records.append({
            "model": model["name"], "context_rows": model["context_rows"], "features": model["feature_count"],
            "batch_rows": model.get("prediction_batch_rows"), "model_params": params,
            "strategy": model.get("strategy", "inference"), "tuning_params": tuning,
            "seconds": model.get("seconds"), "training_seconds": (model.get("training") or {}).get("train_seconds"),
            "train_steps": (model.get("training") or {}).get("total_steps"),
            "es_eval_rows": (model.get("training") or {}).get("es_eval_rows"),
            "scored_rows": model.get("scored_rows"),
            "peak_vram_reserved_gib": memory.get("peak_vram_reserved_gib"),
            "peak_vram_allocated_gib": memory.get("peak_vram_allocated_gib"),
            "peak_ram_gib": memory.get("peak_host_rss_gib"), "gpu_total_gib": memory.get("gpu_total_gib"),
            "instance_type": attempts[-1].get("instance_type"), "image_uri": image_uri})
    return records


def estimate_model_resources(profile: dict[str, Any], context_rows: int, feature_count: int,
                             batch_rows: int, model_name: str, *,
                             model_params: dict[str, Any] | None = None,
                             safety_factor: float = 1.5,
                             calibration: list[dict[str, Any]] | None = None,
                             training: dict[str, Any] | None = None,
                             strategy: str = "inference", base_model: str | None = None,
                             tuning_params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Conservative sizing for one attempt; measured peaks replace the formula when available."""
    params = model_params or {}
    arch_name = base_model or model_name
    vram, parts = analytic_vram_gib(arch_name, context_rows, feature_count, batch_rows, params)
    if strategy == "peft":
        train_vram, train_parts = analytic_training_vram_gib(arch_name, feature_count, tuning_params or {})
        # Peak is the larger of context inference and one training episode on top of the resident copies.
        vram = max(vram, train_vram)
        parts = {**parts, **train_parts}
    host = analytic_host_gib(profile, context_rows, feature_count, arch_name, params)
    row_bytes = max(1, profile["dataframe_bytes"] / profile["rows"])
    reference_bytes = max(row_bytes * context_rows, context_rows * feature_count * 8)
    validation_bytes = max(row_bytes * profile["validation_rows"], profile["validation_rows"] * feature_count * 8)
    scratch = 20 + (profile["dataframe_bytes"] * 3 + reference_bytes * 2 + validation_bytes) / GIB
    vram_final, host_final, basis, confidence = vram * safety_factor, host * 1.3, "analytic", "low"
    notes = ["Analytic estimate x safety factor: uncalibrated until a real run is measured"]
    matches = [r for r in (calibration or []) if r.get("model") == model_name and r.get("peak_vram_reserved_gib")]
    if matches:
        act_new = (parts["activations_gib"] + parts["attention_gib"] + parts.get("training_activations_gib", 0)
                   + parts.get("training_attention_gib", 0))
        best_vram, best_host, worst_ratio = 0.0, 0.0, 0.0
        for rec in matches:
            _, old_parts = analytic_vram_gib(arch_name, rec["context_rows"], rec["features"],
                                             rec.get("batch_rows") or batch_rows, rec.get("model_params"))
            act_old = old_parts["activations_gib"] + old_parts["attention_gib"]
            if strategy == "peft":
                _, old_train = analytic_training_vram_gib(arch_name, rec["features"], rec.get("tuning_params") or {})
                act_old += old_train["training_activations_gib"] + old_train["training_attention_gib"]
            act_old = max(act_old, 1e-6)
            ratio = act_new / act_old
            worst_ratio = max(worst_ratio, ratio)
            margin = EXTRAPOLATION_MARGIN if ratio > EXTRAPOLATION_LIMIT else CALIBRATED_MARGIN
            measured = rec["peak_vram_reserved_gib"]
            base = min(1.5, measured * 0.25)  # weights + CUDA context do not scale with the data
            best_vram = max(best_vram, (base + (measured - base) * max(ratio, 1.0)) * margin)
            if rec.get("peak_ram_gib"):
                old_host = analytic_host_gib(profile, rec["context_rows"], rec["features"], arch_name,
                                             rec.get("model_params"))
                best_host = max(best_host, rec["peak_ram_gib"] * max(host / old_host, 1.0) * margin)
        # Beyond 4x the measured size the formula is as trustworthy as the extrapolation: keep the larger.
        vram_final = best_vram if worst_ratio <= EXTRAPOLATION_LIMIT else max(best_vram, vram * safety_factor)
        host_final = best_host or host_final
        basis = "calibrated"
        confidence = "medium" if worst_ratio > EXTRAPOLATION_LIMIT else "high"
        notes = [f"Scaled from {len(matches)} measured run(s) of {model_name}; "
                 f"activation size {worst_ratio:.2f}x the measured configuration"]
    es_rows = int((profile.get("split") or {}).get("early_stop_rows") or 0)
    training_minutes = None
    if strategy == "peft" and training:
        from .peft import training_minutes as _tm
        training_minutes = round(_tm(training, tuning_params or {}, es_rows), 2)
    return {
        "strategy": strategy, "training_minutes": training_minutes,
        "cpu_ram_gib": round(host_final, 3), "vram_per_gpu_gib": round(vram_final, 3),
        "scratch_gib": round(scratch * 1.3, 3),
        "input_bytes": profile["dataframe_bytes"], "reference_rows": context_rows,
        "validation_rows": profile["validation_rows"], "features": feature_count,
        "prediction_batch_rows": batch_rows, "method": "architecture_formula_v2",
        "basis": basis, "confidence": confidence, "safety_factor": safety_factor,
        "components": parts, "notes": notes,
        "uncertainty": ("Measured peaks from earlier runs" if basis == "calibrated" else
                        "Uncalibrated checkpoint and transformer activations; run once and pass the "
                        "resulting calibration.json to the next plan"),
    }


def estimate_for_item(profile: dict[str, Any], item: Any, safety_factor: float,
                      calibration: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Estimate one plan entry, zero-shot or PEFT, from its own (possibly edited) settings."""
    return estimate_model_resources(
        profile, item.context_rows, len(item.feature_cols), item.prediction_batch_rows, item.name,
        model_params=item.model_params, safety_factor=safety_factor, calibration=calibration,
        training=item.training or None, strategy=item.strategy, base_model=item.base_model,
        tuning_params=item.tuning_params)
