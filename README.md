# TFM benchmark: tabular foundation models vs your GBM

A tool for credit-risk teams to compare a production-ready **gradient-boosting model (GBM)** against the **zero-shot tabular foundation models** in the installed TabTune registry, on the same out-of-time (OOT) sample. It runs on **Amazon SageMaker only** (planning in a CPU Studio kernel, inference in GPU Processing jobs in `sa-east-1`). Every model is scored on every OOT row; metrics are Gini (`2 × ROC AUC − 1`) with 95% bootstrap intervals, the paired Gini difference versus the GBM, KS and per-month Gini.

You supply the data and **a baseline**: a trained LightGBM/XGBoost booster (`.pkl`, `.txt`, `.json`) or a column holding the GBM's score. The tool never trains a foundation model: weights are used as released (zero-shot, in-context). xRFM is excluded because it trains from scratch.

## Methodology

- **Time-aware splits only.** `oot_months` latest calendar months form the OOT sample. `early_stop_months` before it are used *only* to retrain the GBM (early stopping); foundation models use every pre-OOT row as reference data. Optional `cv_folds` run expanding-window CV for the GBM retrain. Random splits are not offered.
- **One seed.** `seed=None` draws a random seed at planning time; it is stored in the plan, manifest, results and report, and applied to context sampling, feature selection, Python, NumPy and PyTorch.
- **Reference data is bounded.** Foundation models cap their context (rows, features, cells). With ~1M training rows, the context is a seeded, class-aware sample. For very rare defaults, `context_positive_rate` enriches positives (ranking metrics are unaffected; probabilities shift). The plan warns when the context would hold fewer than 100 positives.
- **Comparability policy (`limits_policy`).** When a model cannot take all features or the target context:
  - `harmonize` (default): all models, and a **retrained GBM**, use the same smallest common feature subset and context. The subset is chosen by reference-only mutual information (identical binned estimator for all column types; high-cardinality columns are capped).
  - `exclude_limited`: models that cannot take all features / `target_context_rows` are excluded, everyone else keeps the full set.
  - `per_model`: every model uses its own limits; the report states that results are not like-for-like.
  - `exclude_models=[...]` drops specific models up front. The plan's *limits table* shows each model's registry limits and usable features/context so you can choose.
- **GBM baseline.** A provided booster is scored as is. If the policy reduces features it is **retrained on the reduced set using the booster's own retrievable parameters** (sklearn-API LightGBM/XGBoost or `lightgbm.Booster`); with only a score column, a default LightGBM retrain is run and labelled as such. The retrained GBM is the like-for-like reference for the "Δ vs GBM" column. Loading a `.pkl` executes code: use only trusted files. The baseline is evaluated in the Studio kernel (CPU), after the GPU jobs finish.
- **Licensing.** Models whose weights are not licensed for commercial use are excluded by default. With `include_noncommercial=True` they are scored and shown in the same report, clearly marked *not for commercial use, do not deploy*.

## SageMaker Processing

Use the [Studio notebook](notebooks/sagemaker_processing.ipynb) to plan on a CPU-only Python 3.11 Studio kernel. Planning does not load or download checkpoints. GPU Processing jobs run in an AWS-owned PyTorch GPU Deep Learning Container (no ECR repository or image build in your account) and the SageMaker Python SDK v2 `ScriptProcessor`; each job downloads its own checkpoint into ephemeral storage.

### Set up Studio and the GPU image

Install in an isolated Studio environment:

```bash
python3.11 -m venv .venv-cloud
.venv-cloud/bin/python -m pip install -e '.[cloud]'
```

There is no image to build. Pick an [AWS PyTorch training GPU DLC](https://github.com/aws/deep-learning-containers/blob/master/available_images.md) in `sa-east-1` (registry account `763104351884`, Python 3.10-3.12) and pass its tag as `image_uri`. At run start the tool uploads the package and its dependency list to the private run prefix (`staged/code/code.zip`); each job unpacks it and installs the dependencies with the DLC's own torch/CUDA packages pinned, so pip cannot replace them. The Processing role needs permission to pull the DLC. The exact installed versions are recorded in each model's `worker_runtime`. Run one real GPU Processing smoke before a production run.

### Network isolation (default)

Every job is created with `EnableNetworkIsolation=True`, as the company SageMaker policy requires: the container has **no internet** (no PyPI, no Hugging Face); S3 input and output channels still work. So everything a job downloads must be staged in S3 beforehand, once per tool/TabTune/image version, from a machine that **has internet** (a Studio JupyterLab space, a laptop, CI). It needs `.[cloud]` installed (so TabTune is importable), write access to the assets prefix and, for the most faithful check, a GPU:

```python
from tabtune_baseline import prepare_offline_assets
prepare_offline_assets("s3://your-private-bucket/tabtune-offline/", image_uri="763104351884...:<DLC tag>")
# or: python -m tabtune_baseline.offline_assets prepare --assets-uri s3://... --image-uri ...
```

It writes three things under that prefix:

* `wheelhouse/`: every dependency as a wheel for the image's Python (read from the DLC tag), without the image's torch/CUDA. Jobs run `pip install --no-index --find-links`. Use a linux x86_64 host with the image's Python version, so source-only dependencies can be built into wheels; on any other host only dependencies with ready binary wheels can be collected.
* `checkpoints/`: the model caches (`HF_HOME`, `TORCH_HOME`, `XDG_CACHE_HOME`, `TABPFN_MODEL_CACHE_DIR`, `ILTM_CKPT_DIR`), mounted into the job as an S3 channel. Jobs set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` and load weights from there. Gated repositories (TabPFN 2.5+, etc.) need `HF_TOKEN` and an accepted licence on the preparing machine only.
* `offline_manifest.json`: every TabTune model is loaded once online on tiny synthetic data, then **again with the network blocked** (a network namespace or a socket guard). Only models that pass are `ok`. At launch the tool reads the manifest; a model without a verified offline load path is shown as blocked with the recorded reason instead of failing in a job. A manifest built for another Python version or TabTune version stops the launch.

Set `SageMakerConfig(offline_assets_uri="s3://.../tabtune-offline/")`. `network_isolation=False` restores the old behaviour (jobs reach PyPI and Hugging Face) for accounts without the policy. The tool only submits Processing jobs, so there is no Training-job path to cover.

Use [the first-run validation record](SAGEMAKER_FIRST_RUN_VALIDATION.md) for the exact image, account, checkpoint, score, artifact, resume, and failure checks to complete in AWS.

The Studio caller needs permission to inspect the account, Processing quotas and active jobs, role, and to submit/describe jobs and read CloudWatch Processing logs. It needs read/write/delete access to one **private** S3 prefix in `sa-east-1`. The Processing role needs permission to pull the AWS DLC image, S3 input/output, CloudWatch logging, and read access to the offline assets prefix (no outbound access is needed with network isolation). The caller of `prepare_offline_assets` needs write access to it. If a KMS key is selected, both caller and job role need its S3 encryption permissions. Processing quotas may start at zero; request a per-type increase in Service Quotas. Quota availability does not reserve capacity.

### Plan, run, and resume

```python
from tabtune_baseline import (
    BenchmarkConfig, SageMakerConfig, plan_sagemaker_baseline,
    run_sagemaker_baseline, resume_sagemaker_baseline,
)

config = BenchmarkConfig(
    id_col="application_id", target_col="defaulted", time_col="application_date",
    oot_months=3, early_stop_months=2, limits_policy="harmonize",
    target_context_rows=50_000, baseline_model_path="gbm.pkl",   # or baseline_score_col="gbm_score"
)
cloud = SageMakerConfig(
    role_arn="arn:aws:iam::123456789012:role/your-processing-role",
    image_uri="763104351884.dkr.ecr.sa-east-1.amazonaws.com/pytorch-training:<DLC tag>",
    staging_uri="s3://your-private-bucket/tabtune-runs/",
    offline_assets_uri="s3://your-private-bucket/tabtune-offline/",   # filled by prepare_offline_assets
)
plan = plan_sagemaker_baseline(df, config, cloud)
print(plan.baseline.config.seed, plan.baseline.profile["limits"])     # limits table
for m, remote in zip(plan.baseline.models, plan.models):
    print(m.name, m.status, m.reason, m.context_rows, len(m.feature_cols), m.adaptations,
          [(c.instance_type, c.estimated_cost_usd) for c in remote.candidates[:1]])

# After reviewing the plan (re-plan with another limits_policy / exclude_models if needed):
result = run_sagemaker_baseline(df, plan, "./baseline-runs")
print(result.local_result.report_html)
```

If the Studio process restarts, resume with the printed run URI: `resume_sagemaker_baseline("<run URI>", "./baseline-runs")`.

### Edit the plan as a file

```python
from tabtune_baseline import save_plan, load_plan
save_plan(plan, "plan.json")        # review/edit, then:
plan = load_plan("plan.json")       # validates the edits, re-estimates memory, re-seals the identity
```

Only these fields may be edited: per model `context_rows` and `prediction_batch_rows` (never above the planned values), `model_params` (`batch_size`, `n_estimators`, `kv_cache`, `offload_mode`) and `status` (a ready model may be set to `"excluded"`), and per cloud model `pinned_instance`. A pinned instance is tried first and is rejected if its per-GPU VRAM or host RAM is below the estimate. Any other edit (data fingerprint, split, seed, features, licences, cloud settings) is rejected: re-plan instead. `load_plan` refreshes prices and the instance list of edited models and recomputes the plan identity; the data must still match at run time.

### Choosing the right instance the first time

The plan recommends one instance per model (`CloudModelPlan.recommended_instance`, the cheapest priced GPU whose per-GPU VRAM, host RAM and disk cover the estimate) so that no GPU time is wasted on OOM retries.

- **First plan (no measurements):** an architecture-aware formula (weights floor, activation tokens, ensemble members in flight, query-to-context attention, off-GPU KV cache) times `memory_safety_factor` (default 1.5). For TabICLv2 the planner first lowers the ensemble `batch_size` (results are unchanged) before it shrinks the context. This is conservative but **not measured**.
- **After any real run:** workers record peak GPU memory (allocated and reserved) and host RSS. Every finished run writes `calibration.json` next to `results.json`. Pass it to the next plan, `plan_sagemaker_baseline(df, config, cloud, calibration="calibration.json")`: measured peaks, scaled to the new context/features/batch, replace the formula (margin 1.2; 1.5 when extrapolating beyond 4x the measured size). Each estimate states its `basis` (`analytic` or `calibrated`) and `confidence`.
- Run the first-run smoke (`SAGEMAKER_FIRST_RUN_VALIDATION.md`) with a small dataset first to obtain calibration records for every model.

### Pricing, retries, and artifacts

Planning may query the public AWS Bulk Price List. It falls back to the bundled, dated São Paulo Processing price snapshot when pricing is unavailable. Candidates are ordered by on-demand USD/minute and filtered against estimated CPU RAM, **per-GPU** VRAM, and configured EBS; the cheapest type that covers the estimate is the model's **recommended instance** (see below). No spending cap is imposed. At most **four** jobs run at once (a hard cap, to protect Processing quotas); the moment a job reaches a terminal state its slot and per-type quota are released and the next queued model starts. Each model gets one initial started job plus up to four OOM retries per model. The notebook reports status every 60 seconds. Quota/capacity rejections fall through to the next suitable priced type without consuming an attempt. OOM adaptations and every failure appear in `events.jsonl`, `results.json`, and `manifest.json`; an unknown failure is not treated as OOM. Host-memory kills (SIGKILL / exit 137) count as OOM; transient checkpoint-download failures are retried unchanged up to three started attempts. Cost estimates use the job's own start and end times.

Each run keeps state, attempt outputs, final artifacts and scores under the private S3 run URI. The staged input is deleted only after the run is terminal and the final S3 artifacts have been copied into Studio. A crash or blocked copy retains staged input for `resume_sagemaker_baseline`. A second active notebook monitors without submitting duplicate jobs. The local result is available as `result.local_result` after completion; inspect its `report_html` and `leaderboard()`.

## Output files

Each run produces `report.html`, `results.json`, `manifest.json`, `events.jsonl`, and `scores/` Parquet files with the OOT ID, original target and positive-class probability for every completed model and for each baseline (`baseline-N.parquet`). The manifest records the dataframe fingerprint, seed, split, policy version, environment, model configuration, and attempts. Checkpoint identity is recorded when TabTune exposes a local file.

## Reading the report

Gini with a 95% bootstrap interval (shared resamples), the paired difference versus the like-for-like GBM (● = interval excludes zero), KS, per-month Gini, context/feature counts and every adaptation, the model limits table, and the exclusion reasons. A single OOT sample can only rank models: treat differences inside the intervals as ties.

## Tests

```bash
python3.11 -m pip install -e ".[test]" && python3.11 -m pytest -q
```

Unit tests use stub pipelines and fake S3; they download no checkpoints. `tests/test_real_smoke.py` is opt-in (`TABTUNE_REAL_SMOKE=1`) because it downloads weights.
