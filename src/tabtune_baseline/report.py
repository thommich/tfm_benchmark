"""Self-contained HTML summary for a completed benchmark run."""

from __future__ import annotations

import json
from html import escape
from typing import Any

from .models import RunPlan


def _s(value: Any) -> str:
    return escape(str(value))


def _ci(interval: Any) -> str:
    return f"[{interval[0]:.3f}, {interval[1]:.3f}]" if interval else "—"


def _delta(delta: Any) -> str:
    if not delta:
        return "—"
    flag = " ●" if delta.get("significant") else ""
    return f"{delta['mean']:+.4f} {_ci(delta['ci'])}{flag}"


def render_report(plan: RunPlan, results: list[dict[str, Any]], run_id: str,
                  baselines: list[dict[str, Any]] | None = None,
                  baseline_error: str | None = None) -> str:
    baselines = baselines or []
    completed = sorted((r for r in results if r["status"] == "completed"), key=lambda r: r["gini"], reverse=True)
    entries = [{**r, "_kind": "model"} for r in completed] + [{**b, "_kind": "baseline"} for b in baselines]
    entries.sort(key=lambda r: r["gini"], reverse=True)
    rows = []
    for rank, result in enumerate(entries, 1):
        if result["_kind"] == "baseline":
            tag = " <span class='badge'>baseline · like-for-like reference</span>" if result.get("comparison_reference") else " <span class='badge'>baseline</span>"
            rows.append(
                f"<tr class='base'><td>{rank}</td><td><strong>{_s(result['name'])}</strong>{tag}</td>"
                f"<td class='num'>{result['gini']:.4f}</td><td class='num'>{_ci(result.get('gini_ci'))}</td>"
                f"<td class='num'>—</td><td class='num'>{result['ks']:.3f}</td><td class='num'>all</td>"
                f"<td class='num'>{result.get('feature_count') or '—'}</td><td>n/a</td>"
                f"<td>{_s('; '.join(result.get('notes', [])))}</td></tr>")
            continue
        license_text = _s(result.get("license") or "Unknown")
        if result.get("attribution_required"):
            license_text += " · attribution required"
        if (result.get("base_model") or result["name"]) == "TabPFN":
            license_text += " · Built with PriorLabs-TabPFN"
        noncommercial = result.get("commercial_ok") is False
        if noncommercial:
            license_text = ("<span class='warn'>NOT FOR COMMERCIAL USE · do not deploy</span><br>" + license_text)
        ks_text = f"{result['ks']:.3f}" if "ks" in result else "—"
        peft_tag = ""
        if result.get("strategy") == "peft":
            peft_tag = (f" <span class='badge'>PEFT · LoRA · {result['training']['selected_epochs']} epochs</span>")
        rows.append(
            f"<tr class='{'nc' if noncommercial else ''}'><td>{rank}</td><td><strong>{_s(result['name'])}</strong>{peft_tag}</td>"
            f"<td class='num'>{result['gini']:.4f}</td><td class='num'>{_ci(result.get('gini_ci'))}</td>"
            f"<td class='num'>{_delta(result.get('delta_vs_baseline'))}</td><td class='num'>{ks_text}</td>"
            f"<td class='num'>{result['context_rows']:,}</td><td class='num'>{result['feature_count']:,}</td>"
            f"<td>{license_text}</td>"
            f"<td>{_s('; '.join(result.get('adaptations', [])) or 'Full reference data')}</td></tr>")
    other = []
    for result in results:
        if result["status"] != "completed":
            other.append(f"<tr><td>{_s(result['name'])}</td><td><span class='badge'>{_s(result['status'])}</span></td>"
                         f"<td>{_s(result.get('reason') or result.get('error') or '')}</td></tr>")
    config_rows = []
    planned = {model.name: model for model in plan.models}
    for result in completed:
        item = planned[result["name"]]
        checkpoint = result.get("checkpoint", {})
        checkpoint_text = checkpoint.get("sha256") or checkpoint.get("reported_reference") or checkpoint.get("resolution", "unavailable")
        config_rows.append(
            f"<tr><td>{_s(result['name'])}</td><td><code>{_s(json.dumps(result.get('tuning_params', item.tuning_params), default=str))}</code></td>"
            f"<td><code>{_s(json.dumps(result.get('model_params', item.model_params), default=str))}</code></td>"
            f"<td>{_s(result.get('weights') or item.weights or '—')}<br><small>{_s(checkpoint_text)}</small></td></tr>"
        )
    peft_rows = []
    for result in completed:
        training = result.get("training")
        if result.get("strategy") != "peft" or not training:
            continue
        ladder = "<br>".join(f"{r['epochs']} epochs: early-stop AUC {r['es_auc']:.4f} ({r['train_seconds']:.0f}s)"
                             for r in training["rungs"])
        peft = training.get("peft") or {}
        fraction = peft.get("trainable_fraction")
        peft_rows.append(
            f"<tr><td>{_s(result['name'])}</td><td class='num'>{training['selected_epochs']}</td><td>{ladder}</td>"
            f"<td class='num'>{training['fit_rows']:,}</td><td class='num'>{training['early_stop_rows']:,}"
            f" ({training['es_eval_rows']:,} scored)</td>"
            f"<td class='num'>{'—' if fraction is None else format(fraction, '.2%')}</td>"
            f"<td class='num'>{training['train_seconds']/60:.1f} min</td></tr>")
    peft_section = ""
    if peft_rows:
        peft_section = ("<section><h2>PEFT (LoRA) scenarios</h2><p class='muted'>Adapters are fitted on the pre-early-stop "
                        "months only (the rows the GBM trains on); the early-stop months pick the epoch count; the OOT "
                        "months are scored once. Each ladder rung is a fresh fit with the same seed.</p>"
                        "<table><thead><tr><th>Scenario</th><th class='num'>Epochs chosen</th><th>Early-stop AUC by rung</th>"
                        "<th class='num'>Fit/context rows</th><th class='num'>Early-stop rows</th>"
                        "<th class='num'>Trainable</th><th class='num'>Training time</th></tr></thead><tbody>"
                        + "".join(peft_rows) + "</tbody></table></section>")
    months = sorted({m for e in entries for m in (e.get("monthly_gini") or {})})
    monthly_head = "".join(f"<th class='num'>{_s(m)}</th>" for m in months)
    monthly_rows = "".join(
        f"<tr><td>{_s(e['name'])}</td>" + "".join(
            f"<td class='num'>{'—' if (e.get('monthly_gini') or {}).get(m) is None else format(e['monthly_gini'][m], '.3f')}</td>"
            for m in months) + "</tr>" for e in entries if e.get("monthly_gini"))
    limit_rows = "".join(
        f"<tr><td>{_s(l['name'])}</td><td class='num'>{_s(l['max_features'] or '—')}</td>"
        f"<td class='num'>{_s(l['max_rows'] or '—')}</td><td class='num'>{l['usable_features']}</td>"
        f"<td class='num'>{l['usable_context_rows']:,}</td></tr>" for l in plan.profile.get("limits", []))
    best = f"{entries[0]['gini']:.4f}" if entries else "—"
    banner = ""
    if any(r.get("commercial_ok") is False for r in completed):
        banner = ("<div class='alert'>Models marked <strong>NOT FOR COMMERCIAL USE</strong> are shown for research "
                  "comparison only. Their weight licenses do not permit commercial use; do not use them in a deployed model.</div>")
    if baseline_error:
        banner += f"<div class='alert'>GBM baseline could not be evaluated: {_s(baseline_error)}</div>"
    if plan.config.limits_policy == "per_model":
        banner += ("<div class='alert'>limits_policy=per_model: models use different features and contexts, "
                   "so scores are <strong>not</strong> like-for-like.</div>")
    cfg = plan.config
    split = plan.profile.get("split", {})
    split_text = (f"Out-of-time: latest {cfg.oot_months} calendar month(s) from {_s(split.get('oot_start'))} "
                  f"({split.get('oot_rows', plan.validation_rows):,} rows); "
                  f"reference rows {plan.train_rows:,}" + (
                      f" (early-stopping months from {_s(split.get('early_stop_start'))}: GBM early stopping and PEFT epoch selection; "
                      f"zero-shot models use them as context)"
                      if split.get("early_stop_start") else ""))
    hardware = "Remote SageMaker Processing GPU instances; see manifest for per-model instance choices"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TabTune baseline · {_s(run_id)}</title>
<style>
:root {{ color-scheme: light; font-family: Inter, ui-sans-serif, system-ui, sans-serif; color:#17233a; background:#f3f6fb; }}
* {{ box-sizing:border-box }} body {{ margin:0; }} main {{ max-width:1240px; margin:40px auto; padding:0 24px 60px; }}
header {{ background:linear-gradient(120deg,#142a56,#395fba); color:white; border-radius:22px; padding:32px 38px; box-shadow:0 14px 35px #1a326329; }}
h1 {{ margin:4px 0 8px; font-size:2rem }} h2 {{ margin:0 0 18px; font-size:1.2rem }} p {{ line-height:1.5 }}
.eyebrow {{ text-transform:uppercase; letter-spacing:.13em; font-size:.72rem; opacity:.8 }}
.cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:14px; margin:20px 0; }}
.card, section {{ background:white; border:1px solid #e1e7f1; border-radius:16px; box-shadow:0 5px 18px #1a32630c; }}
.card {{ padding:18px 20px }} .card .label {{ color:#697991; font-size:.8rem }} .card .value {{ font-size:1.55rem; font-weight:750; margin-top:6px }}
section {{ padding:24px; margin-top:18px; overflow:auto }} table {{ width:100%; border-collapse:collapse; font-size:.9rem }}
th {{ text-align:left; color:#566782; font-weight:650; background:#f6f8fc }} td,th {{ padding:11px 12px; border-bottom:1px solid #e8edf5; vertical-align:top }}
tr:last-child td {{ border-bottom:0 }} .num {{ font-variant-numeric:tabular-nums; text-align:right; white-space:nowrap }}
.badge {{ display:inline-block; padding:3px 8px; border-radius:999px; background:#eef1f7; color:#465978; font-size:.78rem }}
.muted {{ color:#697991 }} .warn {{ color:#a4262c; font-weight:700 }} tr.nc td {{ background:#fff4f4 }} tr.base td {{ background:#f2f7ee }} .alert {{ margin:16px 0; padding:14px 18px; border-radius:12px; background:#fff1e0; border:1px solid #f0c48a }} code {{ background:#f0f3f8; padding:2px 5px; border-radius:4px; overflow-wrap:anywhere }}
</style></head><body><main>
<header><div class="eyebrow">Tabular foundation models vs GBM · out-of-time</div><h1>TFM benchmark</h1>
<div>Run {_s(run_id)} · Gini = 2 × ROC AUC − 1 · Positive class: {_s(plan.positive_label)} · Seed: {_s(cfg.seed)} · Limits policy: {_s(cfg.limits_policy)}</div></header>{banner}
<div class="cards"><div class="card"><div class="label">Best Gini</div><div class="value">{best}</div></div>
<div class="card"><div class="label">Models scored</div><div class="value">{len(completed)}</div></div>
<div class="card"><div class="label">Reference rows</div><div class="value">{plan.train_rows:,}</div></div>
<div class="card"><div class="label">OOT rows</div><div class="value">{plan.validation_rows:,}</div></div></div>
<section><h2>Leaderboard</h2><p class="muted">Every row is scored on the same complete OOT sample. CI = 95% bootstrap interval of Gini; Δ = paired Gini difference vs the like-for-like GBM (● = interval excludes 0).</p>
<table><thead><tr><th>#</th><th>Model</th><th class="num">Gini</th><th class="num">95% CI</th><th class="num">Δ vs GBM</th><th class="num">KS</th><th class="num">Context</th><th class="num">Features</th><th>Weights license</th><th>Adaptations / notes</th></tr></thead>
<tbody>{''.join(rows) if rows else '<tr><td colspan="10">No model completed successfully.</td></tr>'}</tbody></table></section>
<section><h2>Dataset and environment</h2><p><strong>Split:</strong> {split_text}<br>
<strong>Features supplied:</strong> {len(plan.feature_cols):,} · <strong>Missing cells:</strong> {plan.profile['missing_cells']:,}<br>
<strong>Reference labels:</strong> {_s(plan.profile.get('reference_target_counts'))} · <strong>OOT labels:</strong> {_s(plan.profile.get('validation_target_counts'))}<br>
<strong>Hardware:</strong> {hardware}<br><strong>TabTune:</strong> {_s(plan.profile.get('tabtune_version'))} · <strong>Policy:</strong> {_s(plan.policy_version)}</p></section>
{peft_section}<section><h2>Gini by OOT month</h2><table><thead><tr><th>Model</th>{monthly_head}</tr></thead><tbody>{monthly_rows or '<tr><td>No data</td></tr>'}</tbody></table></section>
<section><h2>Model limits and comparability</h2><p class="muted">Registry limits of eligible models and what each can use on this dataset. Policy <code>{_s(cfg.limits_policy)}</code> decided the features and context actually used.</p>
<table><thead><tr><th>Model</th><th class="num">Max features</th><th class="num">Max rows</th><th class="num">Usable features</th><th class="num">Usable context</th></tr></thead><tbody>{limit_rows or '<tr><td colspan="5">None</td></tr>'}</tbody></table></section>
<section><h2>Parameters and checkpoints</h2><table><thead><tr><th>Model</th><th>Tuning parameters</th><th>Model parameters</th><th>Checkpoint source and identity</th></tr></thead>
<tbody>{''.join(config_rows) if config_rows else '<tr><td colspan="4">No completed models.</td></tr>'}</tbody></table></section>
<section><h2>Excluded and unsuccessful models</h2><table><thead><tr><th>Model</th><th>Status</th><th>Reason</th></tr></thead>
<tbody>{''.join(other) if other else '<tr><td colspan="3">None</td></tr>'}</tbody></table></section>
<section><h2>Run files</h2><p class="muted">See <code>results.json</code> for metrics and attempts, <code>manifest.json</code> for configuration and model plans, <code>scores/</code> for row-level validation probabilities, and <code>events.jsonl</code> for structured run logs.</p></section>
</main></body></html>"""
