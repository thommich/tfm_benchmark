# First SageMaker Processing run: validation record

Use this checklist for the first real run in `sa-east-1`. Keep AWS account IDs,
bucket names, dataset contents, credentials, and checkpoint files out of this
repository. Record non-sensitive evidence (job name, image digest, versions,
counts, statuses, and links to private AWS logs) in your private run notes.

## 1. Image and account gate

- Choose the AWS PyTorch GPU DLC tag (`image_uri`). Confirm the job role can pull it,
  the job can reach PyPI, and the job log shows the code bundle install succeeding. Record
  the DLC tag/digest and the Python, torch, CUDA and TabTune versions from `worker_runtime`.
  A local development environment is not this test.
- In the Studio caller account, check the private staging bucket's Region,
  execution role ARN (including a possible `service-role/` path), 
  applied Processing quotas, and currently active Processing jobs. A caller
  without `iam:GetRole` may continue with a warning; job submission must still
  prove `iam:PassRole` and the execution role's actual permissions.
- Confirm at least one suitable GPU type has a nonzero applied Processing quota.
  Compare the planned USD/minute, price source and publication date with the
  current São Paulo Processing price. Note whether the live price list or the
  bundled snapshot supplied the rate and how long planning took.
- If `kms_key_id` is configured, verify caller and execution role access to the
  key. The Processing output and S3 state/lease/artifacts must use that key,
  including after resume. A local-NVMe instance must **not** request a volume
  KMS key; an EBS-only instance may. Check the submitted job description.

## 2. One-model, small-data smoke

Use a small, non-sensitive binary dataset with a time column (several months, both classes in the
reference and OOT months) and known positive label. Plan on a CPU-only Studio kernel. For this
first smoke, retain only `TabPFN` as ready and mark other ready registry entries
excluded with reason `First-run single-model smoke`, then recompute
`plan.identity = plan.compute_identity()` and inspect the resulting plan before
launch. All registry entries must still appear in the final report. Do not run
the full benchmark before the one-model result passes these checks.

- Verify the plan uses only reference labels for any feature selection and only
  reference rows for context reduction. Record reference rows, validation rows,
  selected features, prediction batch, candidate type, estimated RAM/VRAM/disk,
  estimated cost, and any adaptations. The resource estimates are uncalibrated;
  compare them with observed peak usage and runtime after the job.
- Submit one Processing job and record its deterministic job name, image digest,
  instance type, job status, runtime limit, input/output S3 URIs, and actual
  runtime/cost estimate. There should be no access to an unrelated SageMaker
  default bucket and no duplicate submission for that attempt.
- In CloudWatch, verify CUDA sees the expected GPU and the worker reaches
  snapshot validation, fit, predict, and completion. Verify outbound checkpoint
  access from the **job role/network**, not merely from Studio. Confirm TabPFN
  loads v2 classifier weights (`Prior-Labs/TabPFN-v2-clf`, described as
  `Prior-Labs/TabPFN-v2` in the registry), never v2.5, and records a local
  checkpoint SHA-256. If the checkpoint cannot be obtained, the job must fail;
  it must not report a completed result with random weights. The report must
  display the required `Built with PriorLabs-TabPFN` attribution.
- Check that TabPFN and ILTM cache paths, when used, resolve under
  `/opt/ml/processing/checkpoints`. On a later TabICLv2 run with KV cache,
  confirm disk offload uses `/opt/ml/processing/scratch/tabiclv2_kv`, does not
  enter the uploaded output directory, and has enough free space.
- Compare `scores.parquet` with the original validation IDs and targets in
  order. There must be exactly one finite probability in `[0, 1]` per validation
  row, no missing or extra rows, and recomputing ROC AUC and
  `Gini = 2 * AUC - 1` must reproduce `result.json` and the leaderboard.
- Confirm `results.json`, `manifest.json`, `report.html`, `events.jsonl`, and
  every successful score file exist both in the private S3 run prefix and the
  requested Studio output directory. Confirm the staged input is deleted only
  after final artifacts are copied. An interrupted or incomplete final copy
  must retain it for resume; a finalized terminal run, including one whose
  models failed, deletes it.

## 3. Resume and failure evidence

After the basic smoke succeeds, use a separate controlled run to exercise
restart behavior while a job is active. Stop the Studio process, then call
`resume_sagemaker_baseline(run_uri, output_dir)`; also try a second notebook
against the same run. Record the original and resumed job names.

- The second notebook should wait and print read-only status until it acquires
  the lease. It must not create another job for an existing attempt. Resume must
  preserve the KMS key and count only this run's jobs that are still active when
  subtracting from account quota. A job that finished during the restart must
  reconcile as terminal before new dispatch. Verify the lease renews during a
  slow preflight or scheduler step. Once ownership loss is detected, that
  scheduler must stop new submissions and state writes. An already in-flight
  AWS submission can still finish; the next scheduler must reconcile its
  deterministic job name and reject conflicting state versions before dispatch.
- For any natural failure, compare `error.json`, SageMaker `FailureReason`,
  `cloudwatch.log`, state, events, and the final report. The short failure class
  and message must describe the actual exception; routine Hugging Face or
  memory-estimation startup messages must not turn an unrelated exception into
  a checkpoint or OOM failure. A captured CloudWatch excerpt (up to 20 KB from
  at most 200 events per stream) should be retained under that attempt, not
  copied into state or HTML; consult CloudWatch for the complete log.
- If quota/capacity rejection occurs, verify the scheduler tries the next
  suitable priced type without consuming a started attempt and does not
  immediately retry a quota-rejected type on the next attempt. Time spent
  waiting for this run's own job should not consume the external-capacity timer.
- If an actual OOM occurs, record its phase, instance VRAM, batch/context sizes,
  selected next type, quota and every adaptation. A zero-quota larger GPU must
  never be selected for retry. Reference context must remain unchanged through
  started attempts 1–3; any reduction at attempt 4 or 5 needs a visible notice.
  If no permitted adaptation exists earlier, record the explicit terminal
  failure rather than claiming the full retry budget was used.

## Evidence to retain privately

| Gate | Pass/fail and evidence |
| --- | --- |
| DLC tag, code bundle install, versions | |
| Account, role path, quota, pricing, KMS | |
| One GPU job, CUDA, checkpoint version/SHA | |
| Complete validation scores and recomputed Gini | |
| S3 and Studio artifact parity, staged-input lifecycle | |
| Resume, lease, quota accounting | |
| Any failure/retry classification and adaptation | |

The image build and real GPU smoke are required gates. Unit tests and mocked
SDK requests do not substitute for them.


## Calibration (do this once per model set)

After the smoke run, keep `calibration.json` from the run directory and pass it to the next `plan_sagemaker_baseline(..., calibration=...)`. Record, per model, the measured `peak_vram_reserved_gib` against the planned `vram_per_gpu_gib` estimate; if any measured peak exceeds the estimate, raise `memory_safety_factor` and report it.

## PEFT scenarios (only when `include_peft=True`)

Run after the zero-shot smoke passes, with one model (for example `peft_models=["TabICL"]`) on a small dataset
with at least `early_stop_months=1`.

- Confirm the job log shows LoRA being applied and `results.json` has `training.peft` with a nonzero
  `lora_params` and a `trainable_fraction` well below 1. A run that reports full fine-tuning must fail, not complete.
- Compare `training.rungs[*].train_seconds` with the planned `training_minutes`, and the measured
  `peak_vram_reserved_gib` with the plan estimate; both are uncalibrated before this run. Feed `calibration.json` back in.
- Check that `selected_epochs` and the rung AUCs make sense and that OOT scores exist exactly once
  (`training.oot_scored_once`). The S3 prefix for the scenario contains a `+` in its name; confirm it uploads and resumes.
