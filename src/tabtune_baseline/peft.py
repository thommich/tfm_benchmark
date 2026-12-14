"""PEFT (LoRA) scenario planning: eligibility, proposed hyperparameters and cost model.

Everything here is CPU-only and deterministic. The numbers are *proposals*: they sit in the
editable plan, and the memory/time estimates are uncalibrated until a real run is measured.

Fairness contract for every PEFT scenario:
  * adapters are fitted on pre-early-stop months only (the same rows the GBM trains on);
  * the early-stop months pick the number of epochs and are never part of the context;
  * the OOT months are scored exactly once, with the selected epoch count.
"""

from __future__ import annotations

from typing import Any

from .models import BenchmarkConfig, ModelPlan

PEFT_SUFFIX = "+peft"
# TabTune documents full PEFT support (SFT and meta-learning) for these.
FULL_PEFT_MODELS = frozenset({"TabICL", "OrionMSP", "OrionBix", "TabDPT", "Mitra", "TabFM"})
# Experimental in TabTune: LoRA may be skipped or fall back to full fine-tuning.
EXPERIMENTAL_PEFT_MODELS = frozenset({"TabPFN", "ContextTab", "MitraV2", "OrionMSPv1.5"})

DEFAULT_LADDER = (1, 2, 4, 8)
DEFAULT_PEFT_CONFIG = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.05}
DEFAULT_LEARNING_RATE = 1e-4
DEFAULT_SUPPORT, DEFAULT_QUERY, DEFAULT_EPISODES = 512, 256, 200
ES_EVAL_ROWS = 100_000
MAX_EPOCHS, MAX_EPISODES = 32, 5_000
MIN_SUPPORT = 64
# Uncalibrated time model (seconds); replaced by measured values once calibration records exist.
SECONDS_PER_STEP = 1.0
ES_ROWS_PER_SECOND = 4_000.0
CONTEXT_REFIT_SECONDS = 120.0


def peft_name(base: str) -> str:
    return f"{base}{PEFT_SUFFIX}"


def is_peft_name(name: str) -> bool:
    return name.endswith(PEFT_SUFFIX)


def base_of(name: str) -> str:
    return name[: -len(PEFT_SUFFIX)] if is_peft_name(name) else name


def peft_support(spec_name: str, config: BenchmarkConfig) -> str | None:
    """'full', 'experimental' or None (not planned) for a registry model under this config."""
    if config.peft_models is not None and spec_name not in config.peft_models:
        return None
    if spec_name in FULL_PEFT_MODELS:
        return "full"
    if spec_name in EXPERIMENTAL_PEFT_MODELS and config.peft_experimental:
        return "experimental"
    return None


def propose_training(context_rows: int, ladder: tuple[int, ...] = DEFAULT_LADDER) -> tuple[dict, dict]:
    """Return ``(tuning_params, training)`` proposals for one PEFT scenario."""
    support = max(2, min(DEFAULT_SUPPORT, context_rows // 4))
    query = max(2, min(DEFAULT_QUERY, support // 2))
    tuning = {"learning_rate": DEFAULT_LEARNING_RATE, "epochs": max(ladder),
              "support_size": support, "query_size": query, "n_episodes": DEFAULT_EPISODES,
              "peft_config": dict(DEFAULT_PEFT_CONFIG), "show_progress": False}
    training = {"epoch_ladder": list(ladder), "patience": 1, "es_eval_rows": ES_EVAL_ROWS,
                "metric": "roc_auc", "context_source": "pre_early_stop_months"}
    return tuning, training


def training_steps(training: dict[str, Any], tuning: dict[str, Any]) -> int:
    """Worst-case optimizer steps: every ladder rung is trained from scratch."""
    return sum(training["epoch_ladder"]) * int(tuning.get("n_episodes", DEFAULT_EPISODES))


def training_minutes(training: dict[str, Any], tuning: dict[str, Any], es_rows: int) -> float:
    """Worst-case wall time of the epoch ladder (uncalibrated; refine from real runs)."""
    rungs = len(training["epoch_ladder"])
    seconds = (training_steps(training, tuning) * SECONDS_PER_STEP
               + rungs * (CONTEXT_REFIT_SECONDS
                          + min(es_rows, training.get("es_eval_rows", ES_EVAL_ROWS)) / ES_ROWS_PER_SECOND))
    return seconds / 60


def validate_peft_item(item: ModelPlan, config: BenchmarkConfig, supported: str | None) -> None:
    """Reject a hand-edited PEFT entry that would break the comparison."""
    if config.early_stop_months < 1:
        raise ValueError(f"{item.name}: PEFT needs early_stop_months >= 1 to select epochs without touching OOT")
    if supported is None:
        raise ValueError(f"{item.name}: {item.registry_name} is not eligible for PEFT under this configuration")
    if item.name != peft_name(item.registry_name) or item.base_model is None:
        raise ValueError(f"{item.name}: PEFT entries must be named '<base_model>+peft' with base_model set")
    t, tr = item.tuning_params, item.training
    cfg = t.get("peft_config")
    if not isinstance(cfg, dict) or not cfg:
        raise ValueError(f"{item.name}: peft_config is required")
    if {"save_checkpoint_path", "checkpoint_dir"}.intersection(t):
        raise ValueError(f"{item.name}: checkpoint paths are managed by the worker")
    ladder = tr.get("epoch_ladder")
    if (not isinstance(ladder, list) or not ladder or any(not isinstance(e, int) or e < 1 for e in ladder)
            or ladder != sorted(set(ladder))):
        raise ValueError(f"{item.name}: epoch_ladder must be strictly increasing positive integers")
    if t.get("epochs") != max(ladder):
        raise ValueError(f"{item.name}: tuning_params.epochs must equal the largest epoch_ladder rung")
    if tr.get("patience", 1) < 1 or tr.get("metric") != "roc_auc" or tr.get("es_eval_rows", 1) < 100:
        raise ValueError(f"{item.name}: invalid early-stopping settings")
    if tr.get("context_source") != "pre_early_stop_months":
        raise ValueError(f"{item.name}: PEFT context must come from the pre-early-stop months only")
    if max(ladder) > MAX_EPOCHS or int(t.get("n_episodes", 0)) > MAX_EPISODES:
        raise ValueError(f"{item.name}: epochs are capped at {MAX_EPOCHS} and n_episodes at {MAX_EPISODES}")
    if not (0 < float(t.get("learning_rate", 0)) <= 1e-2):
        raise ValueError(f"{item.name}: learning_rate must be in (0, 0.01]")
    for key in ("support_size", "query_size", "n_episodes"):
        if int(t.get(key, 0)) < 2:
            raise ValueError(f"{item.name}: {key} must be at least 2")


def peft_exclusion_reason(config: BenchmarkConfig) -> str | None:
    if config.early_stop_months < 1:
        return "PEFT needs early_stop_months >= 1: epochs are selected on the months before OOT"
    return None


def halve_episode(item: ModelPlan) -> bool:
    """Shrink training episodes (the VRAM lever for PEFT). Returns False at the floor."""
    support = int(item.tuning_params.get("support_size", DEFAULT_SUPPORT))
    if support <= MIN_SUPPORT:
        return False
    item.tuning_params["support_size"] = max(MIN_SUPPORT, support // 2)
    item.tuning_params["query_size"] = max(2, int(item.tuning_params.get("query_size", DEFAULT_QUERY)) // 2)
    item.adaptations.append(f"PEFT episode size -> {item.tuning_params['support_size']}+"
                            f"{item.tuning_params['query_size']} to fit GPU memory")
    return True


def trim_ladder_to_budget(item: ModelPlan, es_rows: int, max_minutes: float) -> None:
    """Drop the largest rungs until the worst-case ladder fits the runtime budget."""
    ladder = item.training["epoch_ladder"]
    while len(ladder) > 1 and training_minutes(item.training, item.tuning_params, es_rows) > max_minutes:
        dropped = ladder.pop()
        item.tuning_params["epochs"] = max(ladder)
        item.adaptations.append(f"Epoch ladder trimmed ({dropped} epochs dropped) to fit the runtime limit")
    if training_minutes(item.training, item.tuning_params, es_rows) > max_minutes:
        item.adaptations.append("WARNING: estimated PEFT time exceeds the runtime limit even with one rung; "
                                "lower n_episodes or raise max_runtime_seconds")


def n_trainable_summary(trainable: int, total: int) -> dict[str, Any]:
    return {"trainable_params": trainable, "total_params": total,
            "trainable_fraction": round(trainable / total, 6) if total else None,
            "adapters_applied": bool(total) and 0 < trainable < total * 0.5}

