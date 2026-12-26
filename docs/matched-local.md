# Matched local LAS

Use `python -m las_mbpp.cli.matrix` for the `las-text-only-v1.2-three-v1` comparison. The legacy MBPP YAML and direct demo CLIs still support their own budgets, test feedback and diagnostic gates. They do not identify a matched run.

`scripts/run_pilot.sh` retains the separate 12-track sampled pilot, its workbook checks and its legacy 4,096-token defaults. The matched CLI uses 14 tracks, requires the frozen selections, sends uncapped chat requests and has no workbook dependency. Both use the native debate assignments and share identical gate snapshots across cells within a run.

## Choose one gate per campaign

| Option | Gate | Recorded method |
|---|---|---|
| `--variant trained --gate "$GATE"` (default variant) | The original strictly verified LAS checkpoint | `trained-las-text-only` |
| `--variant untrained --gate-seed 1234` | Pretrained DistilBERT with freshly initialized pre-classifier and classifier layers | `untrained-las-text-only` |

Both variants use the same frozen task order, worker placements, uncapped requests, 512-token classifier input window, native threshold, scheduler, retry limits and scoring policies. The untrained variant is a separate ablation. It does no training and reads no trained LAS checkpoint. A missing trained checkpoint never triggers a switch to untrained.

For the untrained variant cache the tokenizer and base model at `distilbert-base-uncased` revision `12040accade4e8a0f71eabdb258fecc2e7e948be` before going offline. The head seed defaults to the comparison block `--seed` (1234 by default). Set `--gate-seed` to vary initialization independently. The campaign records the seed, base revision, tokenizer hash and initialized tensor hash. The native per-cell weight snapshot has a separate file hash. Keep the entire campaign directory together when moving or backing it up.

## Setup

Use Python 3.12 and a prepared copy of the pinned releases, including the two PRM800K files. The following commands assume the directory layout used during development. Point the two paths to equivalent read-only copies on another host.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[local,gate,math,evalplus,dev]'
export R="$PWD/../feature-requirements/Unified-SOTA/Requirements"
export BENCHMARK_DATA_ROOT="$PWD/../feature-requirements/Unified-SOTA/Audit/cache/las"
export LAS_REQUIREMENTS="$R" LAS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export LAS_LOCAL_ONLY=1 LAS_WORKER_MODE=local LAS_WORKER_ATTEMPTS=3 LAS_WORKER_TIMEOUT=300
export GATE="$PWD/artifacts/gate/best_model_state.pt"
umask 077
```

For the trained variant, provide the full gate payload separately if the checkout has only the pointer. Set `GATE` to that file. Its required length is 267,862,925 bytes and SHA-256 is `048d96c3f550deae2f3b1ce2a65fa9129de361ac16ab8877eb8ac6fef6c4024d`. Cache the tokenizer and two-label base model for `distilbert-base-uncased` before offline use. Preflight checks the digest, strict load, forward pass and native threshold decision. It uses a local fixture if the gate requests a scheduler decision. Training overlap and transfer to each non-code track remain unknown.

The [upstream Git LFS file](https://github.com/YoshuaDavy/LLM-as-Scheduler/blob/2cb8183c4f0688758859384e8cda0f652f17b010/artifacts/gate/best_model_state.pt) has the same pinned object ID. If the fork lacks the object, use the upstream file download during asset preparation. Store the payload outside version control and keep the pointer intact. The tested base and tokenizer revision was `12040accade4e8a0f71eabdb258fecc2e7e948be`. Set `HF_HOME` to the prepared cache if it is outside the default location.

Run the following offline control with `GATE` pointing to the payload. It verifies the pin before loading weights, exercises both sides of the native threshold and traces early exit and continued debate. The classifier is real. Local fixtures supply the worker replies and scheduler actions. No code is executed by the grader in this control.

```bash
LAS_TEST_TRAINED_GATE="$GATE" python -m pytest -q tests/test_matched.py::test_trained_gate_routes
```

### Isolated Python grading

Use the same backend for setup, preflight and the campaign. By default `LAS_GRADER_BACKEND=auto` selects Docker when `LAS_EVALPLUS_IMAGE` is set or `/var/run/docker.sock` exists. Otherwise it selects Bubblewrap. A failed probe blocks grading. No candidate runs directly in the runner, and there is no retry on another backend.

**Docker.** Use the native daemon on `/var/run/docker.sock`. The following one-time setup can download the pinned Python base and build the EvalPlus image. If both images are already prepared, set `LAS_EVALPLUS_IMAGE` to the local EvalPlus image ID (`sha256:` followed by 64 lowercase hex digits) and skip the build. Offline checks never build or pull.

```bash
export LAS_GRADER_BACKEND=docker
image=$(env -u LAS_OFFLINE -u LAS_EVALPLUS_IMAGE python -c 'from las_mbpp.evaluation import probe_grader; probe_grader(); print(probe_grader(True))')
export LAS_EVALPLUS_IMAGE="$image"
```

**Bubblewrap.** On Linux, install the distribution's `bubblewrap` package with support for unprivileged user namespaces and `--disable-userns` (tested with 0.11.1). Use the Python 3.12 environment above with the pinned EvalPlus packages. Keep credentials, datasets and run directories outside the Python installation and virtual environment. The sandbox mounts system libraries and the two Python prefixes read-only. It clears inherited environment variables and uses a private process namespace, network and scratch storage.

```bash
export LAS_GRADER_BACKEND=bwrap
```

Both backends check UID and GID 65534, zero effective capabilities, no new privileges, a read-only root and loopback-only networking before reading a submission. Each grade gets fresh scratch space. Docker limits the container to one CPU, 4 GiB and 128 processes. Bubblewrap uses Linux resource limits of 4 GiB address space and 180 CPU seconds per process, a 128-process limit per real UID, 1 GiB per file and no core dumps. Use Docker when you require aggregate container limits. The runner bounds output to 1 MiB and gives each EvalPlus grade 180 seconds of wall time.

Run these checks in the chosen environment. The probe verifies the pinned evaluator source and package versions. The full tests use the prepared releases and the external gate.

```bash
python -c 'from las_mbpp.evaluation import grader_metadata; print(grader_metadata(False)); print(grader_metadata(True))'
LAS_TEST_TRAINED_GATE="$GATE" python -m pytest -q
```

### Model deployments

Use the Git-ignored `.env` file or exported variables for private addresses and optional `_API_KEY` values. Each base URL needs a private or loopback IP literal and the API prefix, usually `/v1`. Existing shell values take precedence over `.env`.

| Tier | Exact served model | Environment variable |
|---|---|---|
| 0 | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8` | `NEMOTRON_NANO_BASE_URL` |
| 0 | `openai/gpt-oss-20b` | `GPT_OSS_20B_BASE_URL` |
| 0 | `Qwen/Qwen3.5-35B-A3B-FP8` | `QWEN_35B_BASE_URL` |
| 1 | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8` | `NEMOTRON_SUPER_BASE_URL` |
| 1 | `openai/gpt-oss-120b` | `GPT_OSS_120B_BASE_URL` |
| 1 | `Qwen/Qwen3.5-122B-A10B-FP8` | `QWEN_122B_BASE_URL` |

Original uses the 20B worker. The 120B scheduler stays fixed across all eight placement conditions.

Alternatively set `LAS_WORKERS` to a protected JSON file mapping six unique aliases to objects with `model` (the exact full ID), `base_url` (private IP literal including the API prefix), and optionally `api_key_env`, `revision`, `template_sha256`, `precision`, `context`, `enforced_limit` and `load` (a description of concurrent server load). Never put keys in URLs. The deployment ID hashes the endpoint, model and declared metadata. Model echo checks cannot authenticate a server's weights.

## Offline preparation

```bash
# Bash. Select one configuration for the commands below.
gate=(--variant untrained --gate-seed 1234)
# For the trained reference instead, use the following assignment.
# gate=(--variant trained --gate "$GATE")

out=$(mktemp -d)
mkdir -p results
root=$(mktemp -d "$PWD/results/las.XXXXXXXX")
for cohort in pilot study; do
  python -m las_mbpp.cli.matrix plan --requirements "$R" --cohort "$cohort" "${gate[@]}" > "$out/$cohort-plan.json"
  python -m las_mbpp.cli.matrix preflight --requirements "$R" --cohort "$cohort" "${gate[@]}" --root "$root" > "$out/$cohort-check.json"
done
```

Preflight exits 1 with a JSON report when cells are blocked. Set `--root` to the intended storage location. Preflight creates the root if needed and verifies writing, syncing and exclusive locking in a temporary child. It also checks each child configuration, loads the selected release once per track, checks synthetic graders and runs local gate checks. These commands make no endpoint requests.

Each variant has 112 cells with 224 pilot or 39,072 study keys. The five exposed study IDs remain primary. Paired sensitivity excludes Meeting 2 and 4, Trip 0 and 1 and TravelPlanner test 1, giving 4,879 per condition at complete coverage.

The contract and the two selection files are externally pinned. `las_mbpp/projections.json` is an additional local regression fixture derived from verified native bytes for both ordered maps. It binds the typed source and native IDs, split, release hash, exact public text, ordered options, owner observations, entry point, roster and protected reference digest. The five supplied normalized prompt hashes and study quotas are verified separately. Native source file pins and cross-project asset-manifest digests use different encodings. Never rebuild these checks by resampling. Inspect differences against the original release before versioning a change.

## Only after separate live authorization

For deployment checks without task admission, add `--authorize-local` to preflight. This contacts all six configured deployments even if an independent grader or gate check failed. Pilot, study and resume always repeat these probes before benchmark work. Each deployment receives a short identity check and, if successful, a prompt containing 4,096 filler words between two random codes. The reply must reproduce both codes in order. An unsuccessful probe blocks admission. Probe logs retain model IDs, deployment identity, declared context, effective timeout, prompt size and reported usage separately from scored requests. Missing metadata stays unknown. Successful boundary recall tests one prompt size and cannot establish the maximum server context.

The following pilot command probes each local deployment, then dispatches the frozen two IDs per track and condition. It creates a unique protected UTC campaign directory. A track-specific setup failure excludes only the blocked cells and produces a partial campaign. A common gate or pool failure blocks the whole pilot. Do not run this command during offline development.

```bash
python -m las_mbpp.cli.matrix pilot --requirements "$R" "${gate[@]}" --root "$root" --authorize-local
```

### Full study

Run this separate action only when ready to dispatch the 39,072 study keys for the chosen variant. Review the pilot first, including missing outcomes, incorrect assignments, unreconciled work and usage coverage. A study requires all 112 cells to pass setup. Any blocked cell stops study dispatch before probes. A pilot cannot be promoted to a study by changing `--cohort`.

```bash
python -m las_mbpp.cli.matrix study --requirements "$R" "${gate[@]}" --root "$root" --authorize-local
```

### Resume either cohort

Set `campaign` to the printed campaign directory containing `campaign.json`. Resume restores the cohort, variant, seed block, gate initialization or trained checkpoint path, operating point and declared HiddenBench limits. It rechecks source, deployment fingerprints, assets and ordered cell definitions before contacting servers. A conflicting variant, seed or cohort is rejected. Use the same checkout and assets. Run a new campaign to change these settings.

```bash
campaign=/absolute/path/to/the/printed/campaign
```

After interruption, use the original campaign path and settings. Resume repeats setup probes and can send new requests. Completed tasks are skipped. The writer repairs torn journal tails and retains the discarded bytes. A bare reservation, a lost reply, a write timeout or a remote protocol failure leaves delivery uncertain. Inspect `pending_work` in the offline export and the original `work_reserved` and `http_result` events. Check the server's request records. If execution occurred or remains unknown, keep the operation paused. Never infer non-execution from a missing reply.

Only after an operator verifies non-execution, save a protected JSON receipt. Copy `run_id`, `call_id`, `work_id` and `wire_sha256` exactly from the reservation. Set `decision` to `not_executed` and `evidence` to a nonempty reference to the server evidence. The offline command checks the receipt against an outstanding attempt and appends its SHA-256 digest under the writer locks. It cannot authenticate the operator's evidence. Retain the original receipt. Reconciliation consumes the original ordinal and never sends a request.

```bash
python -m las_mbpp.cli.matrix reconcile --campaign "$campaign" --receipt "$protected_receipt"
```

Resume with the remaining allowance. A confirmed non-execution at ordinal three ends in failure with no fourth send.

```bash
python -m las_mbpp.cli.matrix resume --authorize-local --requirements "$R" --campaign "$campaign"
```

Regrade and rebuild locally without inference. Replay preserves previous versions by digest. Supply the original pinned assets and data root. A changed score alone can use replay. Check the public validation history before using regraded results in a comparison.

```bash
python -m las_mbpp.cli.matrix regrade --campaign "$campaign"
python -m las_mbpp.cli.matrix aggregate --campaign "$campaign"
```

### Replaying earlier campaigns

Matched MATH-500, MBPP+ and HumanEval+ use [C11 math and code v2](matched-evidence.md#matched-math-and-code-v2). The manifest, attempt, grade and task export carry `math_code_policy`. Replays also identify `original_math_code_policy`. Older HumanEval+ records may have an empty `prompt_stub`. Replay can recover it from the pinned public release only when the exact prompt is already in the archived question and the original task identity still matches.

For these three tracks, any changed retry path, changed gate input or missing history withholds **all pairs in the affected cell**, including unchanged siblings. An affected original cell also loses its use as a reference. If a response would have stopped earlier, `diagnostic_grade` and `diagnostic_ordinal` identify the first reachable terminal answer. The later repair stays in the original journal. If another reply would have been needed, its content is unknown. Both cases need fresh authorized execution for comparison. A change on the third attempt can be scored offline if it would leave the route and next send unchanged.

Matched MMLU, MedXpertQA Text and both HiddenBench tracks use [the shared C11 policy](matched-evidence.md#common-choice-policy-after-pr-9). The run settings, grade and exported task carry `choice_policy`. For replays, `original_choice_policy` records the source policy. A null value means the original record predates this field. Retain its code hash. Do not assign the current policy to the source journal.

Replay checks the raw producer response and each reachable voter response against their recorded digests. It rebuilds the ballot labels on a copy. Interpret these fields together.

| Field | Meaning for a matched comparison |
|---|---|
| `public_decision_changed` | A public validation result or extraction changed. A change on an exhausted attempt alone cannot create a fourth send. |
| `retry_path_changed` | The old and new policies disagree about whether the operation would send again. The primary estimate is withheld. The task export calls this `retry_policy_changed`. |
| `suppressed_repair` | A response now ends the operation earlier. Its historical successor stays in the journal and receives no credit in the new comparison. |
| `gate_path_changed` | A validator input or pass signal seen by the gate changed. The recorded route cannot establish what the scheduler would now do. |
| `requires_fresh_inference` | A new send or an affected gate path needs fresh evidence. Replay never performs that send. |
| `missing_evidence` | A required historical input is unavailable. Review the source run. Leave the estimate unresolved. |

Keep the original campaign and its preflight metadata together. A replay checks the native dataset, release, grader method, selection, submission journal and original grades before writing a new version. The replay scorer can differ from the original. If the public parser would have requested a repair, or a malformed response previously ended an operation with attempts left, replay marks the task `requires_fresh_inference`. The diagnostic score cannot complete the comparison. Regrading and aggregation never send model requests.

For new runs, `run_config.json.settings.release_hash` identifies the native release. For older runs the aggregate uses the track's preflight release hash. The task export uses that native hash and typed source ID in `reference_ref`. The separate `assets_sha256` identifies the comparison manifest. Keep both hashes. If a grade or replay disagrees with the sealed evidence, restore the corresponding original records before rebuilding. Never edit the expected identity to make an export pass.

## Scope and timing

* The subset seed 412907 and reference selection seed 20260906 are provenance only. The default comparison block is 1234, the operating point is `native`, order follows the frozen arrays, generation is provider-managed, and routing uses evaluation mode and accumulated history. Use `--seed` and `--operating-point` consistently across plan, preflight and execution.
* Original uses the native `openai/gpt-oss-20b` worker for each slot. Full-heterogeneous preserves first distinct choices and fills duplicates in catalog order. Homogeneous 0–5 bind exactly the six contract IDs in order. Consensus, reflection, verification and correction use slot A. LAS always uses `openai/gpt-oss-120b`. Temperature is 0.7 for workers, 1 for ballots and 0 for LAS. A full roster is planned, then native stopping determines participation. Hidden pre-votes precede the graph. Missing mandatory post-voters fail the strict rule.
* The original gate weights, 512-token classifier window, threshold 0.803, 2,000-character LAS preview and native actions remain in place. Code Plus tracks use public syntax and entry point signals in place of executed tests in the graph. This affects history, agreement inputs, consensus fallback and feedback. Other matched tracks validate the complete submission without the legacy short last-line fallback. Use fresh evidence for this variant. The classifier and scheduler see public artifacts. The grader alone receives private tests after sealing.
* One task runs at a time. Final debate retains native parallelism. Client read timeout and answer acceptance cutoff are 300 seconds per send with no extra grace. The response is consumed before acceptance, so a streaming or delayed body can finish later and still contribute usage. This is not a hard wall-clock cancellation. MASRouter uses 120-second reads except 300 for Scheduling. EvoRouter uses a 300-second deadline and 30-second drain. No cross-client latency or reliability ranking follows.
* A fully received successful HTTP response with invalid JSON, an empty choices array or a malformed message uses the same transport operation and identical request. Every send retains its own usage and consumes one of three attempts, including across restarts. A lost reply still needs reconciliation. A wrong model or clipped prompt stops recovery.
* A valid envelope containing an empty public answer or invalid syntax uses the submitting role's public-format repair path. The two additional format attempts have distinct call IDs. An exhausted transport never triggers a format retry. Native LAS testing and correction remain algorithm steps. Unknown server work, conflicting counters and absent prices prevent completeness claims.
* MMLU and MedXpertQA accept one legal label. A declaration repeating that label confirms the choice. For example, `Final answer: C` followed by `I choose option C.` is valid and still graded against the private key. With a designated B, the same second line is a terminal conflict. Seal it with zero credit and move on without a format repair. Ordinary ballots use the same rule per voter. Rationale such as `C is wrong.` can accompany a designated B. Other malformed syntax retains the bounded repair path. Replay flags changes to repair eligibility, even if both grades are zero.
* The matched wire schema allows model, text messages, temperature and the Qwen thinking flag. Unknown generation extensions are rejected before dispatch. A reported clipped prompt is an input failure. A length finish is an output truncation. A normal stop with empty public content goes through the submitting role's syntax check.

## Native records and reference mapping

Keep the whole campaign protected, including logs, snapshots, raw bodies, prompts, predictions and grades. Each cell is under `las/<track>/<condition>`. Rebuild `analysis/` from the native journals. The aggregate never reads credentials, calls the models or sums a wrapper and its children.

Aggregation rejects missing or inconsistent physical attempts, even when another send survives for the same logical call. It also rejects missing terminal tasks in a finished campaign. If aggregation fails, treat any previous exports as stale. Rebuild from intact journals.

For the committed attempt, aggregation checks gate and routing events against the saved stages and scheduler calls. Each passing gate must link to its own LAS node and completed call or a documented reuse. A skipped gate has no scheduler call. Earlier interrupted attempts retain their classifier measurements, even when the scheduler never returned. Reusing a completed call adds no new send.

For each MBPP+ and HumanEval+ cell, see the [paired pass@1 reports](results.md#comparing-mbpp-and-humaneval-scores) in the cell directory. The augmented score remains primary.

`failure_rate` counts terminal execution failures and timeouts per submitted task. `invalid_output_rate` counts invalid sealed answers separately. `retries` counts extra sends. `retry_recovery_rate` divides recovered operations by distinct retried operations, with separate transport and public-format counts. A format repair can succeed even if the answer is wrong. A transport retry within a repair belongs to a separate transport operation. Empty denominators yield null.

| Grain | Native evidence and join | Offline view |
|---|---|---|
| Campaign and cell | `campaign.json`, `run_config.json.settings.matched`, native summary metadata and checkpoint, joined by experiment ID and run ID | `analysis/summary.json` and `summary.csv` report each track and condition separately |
| Task attempt | `experiment.events.jsonl` event `task_started`, `task_attempt`, `previous_attempt_id`, `evaluation_index`, then the selected `experiment.tasks.jsonl` row | `tasks.jsonl` carries typed `source_id`, admission, terminal status, roster, timing, pair key and selected attempt |
| Actor and classifier | `llm_call_started.call.execution_id` joins node span ID. `gate_result` joins `router_decision` by span ID. `history_update`, `transition`, `skipped_slot`, `peer_message` and `finalization` describe the decisions | `actors.jsonl` and separate `classifier.jsonl` |
| Generation and send | `llm_call.call.call_id`, then `work_reserved` and `http_result` joined by `work_id`. Wrapper spans record headers. `send_seconds` includes the body or failure | `requests.jsonl` and `rollups.jsonl` grouped from distinct sends |
| Submission and grade | `experiment.tasks.jsonl.output_attempts[-1]` with `prediction`, `votes`, producer call and artifact hash. `experiment.grades.jsonl.score` contains private components and parsed prediction, or use the linked version in `experiment.replay.json.grades[]` | `tasks.jsonl` links protected predictions, components and references and records primary score and grading time |

The task key distinguishes cohort, method variant and head seed. The pair key uses release revision, track, typed source ID, resolved condition, seed block and operating point. MASRouter-v2's untrained pilot calls Original `heterogeneous` and reserves a distinct FinalRefer in its fully heterogeneous arm. Trained EvoRouter uses `heterogeneous` for distinct placement and keeps its coordinator outside that intervention. Match slot and controller scope before comparing. A different history or topology is a whole-system contrast.

| Source | Physical ID | Input | Raw output | Raw total |
|---|---|---|---|---|
| LAS `experiment.events.jsonl`, `event=http_result` | `work_id` | `raw_usage.prompt_tokens` | `raw_usage.completion_tokens` | `raw_usage.total_tokens` |
| [MASRouter-v2 study/requests.jsonl](https://github.com/bipinbohara/masrouter-v2/blob/cff057da2336d9e45e065ec65e1c6629707a6e4b/MAR/Experiment/study.py) | `work_id` from `attempt_id` | `usage.prompt_tokens` | `usage.completion_tokens` | `usage.total_tokens` |
| [EvoRouter metering/invocations.jsonl](https://github.com/bipinbohara/evorouter/blob/4aa99973e411fcd3619ab5f8f7c81260346335af/evorouter/metering.py) | `work_id` | `input_tokens` | `output_tokens` | `total_tokens` |
| Canonical `analysis/requests.jsonl` | `work_id` | `input_tokens` | `raw_output_tokens` | `raw_total_tokens` |

MASRouter `study/tasks.jsonl` is the task join. EvoRouter `metering/task-usage.jsonl` and `agent-usage.jsonl` provide task and agent aggregates. Do not add those aggregates to invocation usage. Preserve missing sends, including the two unmetered reference attempts. LAS retains full parsed response bodies in protected events and its normalized native triple under `provider_usage`.

A redacted example follows. Each line represents the same send in a different schema.

```jsonl
{"work_id":"w1","raw_usage":{"prompt_tokens":100,"completion_tokens":30,"total_tokens":130}}
{"work_id":"w1","usage":{"prompt_tokens":100,"completion_tokens":30,"total_tokens":130}}
{"work_id":"w1","input_tokens":100,"output_tokens":30,"total_tokens":130}
{"work_id":"w1","input_tokens":100,"raw_output_tokens":30,"raw_total_tokens":130}
```

With an additional unmetered send the known total is 130, coverage is 1/2 and complete total is null. Reasoning already included in output stays there. A reported total with a missing component is usable only if it is at least the known component. Triple coverage stays incomplete. No classifier tokens are included.

Each new HTTP result and each rebuilt `analysis/requests.jsonl` row records three diagnostics.

| Field | Meaning |
|---|---|
| `reported_total_tokens` | Provider's integer total, preserved even if inconsistent |
| `computed_total_tokens` | Sum of independently valid input and raw output measurements |
| `total_tokens_difference` | Reported minus computed, or null when either side is unavailable |

For 100 input, 30 output and 131 reported, the diagnostics are 131, 130 and +1. Keep both components, set `usage_source` to `conflict` and withhold the canonical `raw_total_tokens` and token-based cost. A missing report permits an exact derived sum. Conflicting aliases invalidate the affected component and total. The diagnostics never add to usage. Rollups count conflicts and numeric mismatches separately. Call coverage requires every attempt for that field, including failed sends. Rebuild from raw HTTP records to apply these rules to older campaigns.

## Offline valuation

For a user-supplied linear tariff, pass `--rates /absolute/path/rates.json` to aggregate. Supply `version`, `unit`, `classifier_per_second` and a `models` map keyed by exact served ID with `deployment_id`, `per_input_token` and `per_raw_output_token` per model. The report binds the file contents by digest. Missing measurements or prices leave the affected cost unknown. Each work record includes the unit and any missing-cost reason.

Use `analysis/summary.json` to find `cost_issues` for the campaign or a cell. Each reason counts affected physical operations. One operation can have several reasons, so use `cost.missing` for the number of unpriced operations at campaign level. Inspect `requests.jsonl` and `classifier.jsonl` for the affected work IDs and exact inputs, such as `missing per_raw_output_token` or `missing classifier_per_second`. The known subtotal stays visible when the complete total is withheld.

An optional `shared_charges` array in the same file assigns exclusive batch charges. Each entry has a unique `charge_id`, a single `deployment_id`, a nonnegative `amount` and a `shares` object mapping recorded chat work IDs to fractions totaling one. These charges replace individual token fees for the listed sends. Unknown work, deployment mismatches, duplicate charges and overlapping assignments fail aggregation. Chat rollups and classifier work remain separate. Task and campaign costs include both. Other valuation formulas and GPU attribution need separate evidence.

To predeclare inclusive Hidden limits, pass `--hidden-limits /absolute/path/limits.json` when starting a pilot or study with `seconds`, `cost`, `unit` and `version`. Incomplete latency, valuation or grades withhold constrained accuracy.
