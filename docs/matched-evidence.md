# LAS matched profile evidence

## Matched math and code v2

The matched profile uses [`c11-math-code-v2.0.0`](../las_mbpp/math_code_policy.py) for three tracks. The public grammar is vendored from the shared v2 specification. The native loader supplies HumanEval+ with the released public stub. The graph still uses the existing worker prompts, model placement, gate configuration and scheduler. A valid but wrong result ends the operation. Only a public syntax failure allows the submitting actor to repair the format, with three total answer attempts including any before a restart.

| Check | Before at `64909ba` | Acceptance target |
|---|---:|---:|
| Synthetic MATH-500, MBPP+, HumanEval+ | 48/61, 37/43, 28/43 | 61/61, 43/43, 43/43 |
| Frozen public forms in selection order | 491/495, 373/373, 159/159 | 495/495, 373/373, 159/159 |
| Synthetic and flagged PRM grades | 13/17, 0/4 | 17/17, 4/4 |
| Scripted math repairs | 2/4 | 4/4 |
| Isolated EvalPlus controls | 7/8 | 8/8 |
| [Native v2 workflows](../tests/c11_v2_driver.py) | No v2 driver | 65/65 |

The selected MATH-500 release uses PRM800K `7ecc794703b2877f63226f2477a49b34f9b25163` in a bounded subprocess. Positions 313, 320, 466 and 470 exercise currency and matrices. The standard acceptance run screens all frozen forms and privately checks these four flagged positions. Use `--full-math` to grade all selected references.

The [isolated grader](matched-local.md#isolated-python-grading) uses EvalPlus 0.3.1 with sanitized MBPP+ v0.2.0 and HumanEval+ v0.1.10. The public check compiles syntax without execution. It preserves a complete module or joins a HumanEval+ body to the public stub once. A base-only pass earns zero on the primary metric. The base and augmented reports share one sealed attempt. A missing suite or failed checker leaves the grade unresolved. The released empty extra suite counts as satisfied after base success. HumanEval/32's pinned canonical candidate passes base and fails extra. Separate synthetic roots check the guarded progress correction.

The authoritative task journal contains the producer's UTF-8 response, identical validator input, artifact, individual SHA-256 digests, operation owner, predecessor, remaining budget and retry decision. The checker runs after verification of the durable seal. A valid program's grade includes `executed_sha256` and both suite statuses and counts. The settings and replay record the checker version and sandbox limits. See [historical comparisons](matched-local.md#replaying-earlier-campaigns) for cases where only a diagnostic grade is possible.

The [CI job](../.github/workflows/c11.yml) runs all 147 synthetic public controls without model or release dependencies. The local fixture keeps the inputs and parsing expectations from the shared public panel. For complete verification use the [prepared offline environment](matched-local.md#setup), set `KIT` to the shared v2 kit and `RELEASE` to its pinned data directory. Keep the native `BENCHMARK_DATA_ROOT` and `LAS_TEST_TRAINED_GATE` paths configured for repository tests.

```bash
export LAS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH="$PWD"
export LAS_GRADER_BACKEND=bwrap
out=$(mktemp -d)
export C11_V2_EVIDENCE="$out/native-index.jsonl"
python -B -m unittest discover -s tests -p test_c11_policy.py
python -B "$KIT/accept.py" --project LLM-as-Scheduler --repo "$PWD" --release "$RELEASE" --out "$out/after"
python -B -m pytest -p no:cacheprovider -q
git diff --check
```

The driver blocks live requests and uses temporary native campaigns. The optional index records request hashes, public decisions, send and seal order, execution hashes and offline results. Verify all five stages in `after/summary.json`. These checks measure conformance with scripted inference. They do not estimate model accuracy.

## Common choice policy after PR #9

The shared policy is `c11-choice-v1.0.0`. The [production parser](../las_mbpp/choice_policy.py) uses the kit's pure decision functions. Private scoring, strict post-vote tallying, retry ownership, submission sealing and replay use the Scheduler implementation. Non-matched profiles retain their previous answer and ballot grammar. The cohort and release pins are unchanged.

| Shared suite | `run-local` at `69452c6` | Required result |
|---|---:|---:|
| 177 raw answers and ballots across two option sets | 332/354 | 354/354 |
| Additional grammar and boundary cases | 17/28 | 28/28 |
| Complete post-voter rosters and strict majority | 11/12 | 12/12 |
| Native workflow scenarios | No native driver | 31/31 |

The original discrepancies were examples 8, 29, 48, 62, 67, 71, 73, 76, 116, 117 and 119 on both tracks, guards G01, G04, G06, G10–13, G19, G22 and G25–26, and roster `conflicting`. Examples 29 and 48 now stop immediately as conflicts. A malformed field can be repaired only within the owner's remaining allowance of three total attempts. One legal answer ends the operation even when it is wrong. Only ballot parsing accepts the bounded reasoning and answer wrappers in examples 43–45.

Run from the checkout root in the [offline environment](matched-local.md#setup). The [local test kit](../tests/c11/) contains the unmodified fixtures, adapter and runners. The verifier checks the SHA-256 pins before scoring. The frozen `choices.json` digest is `9dfe6c0cfff1089b0efd0632a98485f43856fb7b43838fa1067427f8827829ca`.

```bash
out=$(mktemp -d)
python -B tests/c11/verify.py --project LLM-as-Scheduler --repo "$PWD" --json "$out/panel.json"
python -B tests/c11/workflow.py --driver tests/c11_driver.py --json "$out/workflow.json"
LAS_TEST_TRAINED_GATE="$GATE" python -m pytest -q
```

The [driver](../tests/c11_driver.py) intercepts HTTP requests and prohibits live socket connections. Its 17 submission scenarios run the LAS graph with scripted workers, a fixture gate and temporary native journals. Restart scenarios interrupt after a durable decision and reopen the run. Eight historical events use the production replay decision function. Three regrades cover repeatability, tampering and evaluator recovery. Three summaries exercise native admission and conditional accuracy. These controls measure conformance. Model accuracy requires separate inference runs.

The matched tests also check validator changes after exhaustion, unavailable history, a previously successful repair that is no longer reachable, post-vote selection for Hidden and Full, and the difference between connection timeouts and uncertain delivery. See [historical comparisons](matched-local.md#replaying-earlier-campaigns) before combining evidence across versions.

## Trained gate, answer agreement and token coverage after PR #8

| Control | Regression cases | Acceptance evidence |
|---|---|---|
| C05 | `test_trained_gate_routes` | With the [verified external checkpoint](matched-local.md#setup) and cached tokenizer, use the actual classifier to enter and skip scheduling. Supply scripted scheduler actions and verify early exit and continued debate separately. |
| C11 | `test_agreement_depends_on_the_label_not_the_key`, `test_conflicting_choices_stop_without_reference_feedback`, `test_conflict_stops_repair_and_ballot_retries` | Distinct declarations terminate a submission or ballot without another attempt. Agreeing declarations preserve a single legal label. A wrong label stays wrong. |
| C11 | `test_native_grade_is_disposable`, `test_sandbox_unavailable_fails_closed`, `test_pinned_image_never_falls_back`, `test_docker_grade_boundary_and_timeout_cleanup` | Check host file and environment isolation, loopback, read-only root and scratch disposal. Reject missing runtimes, unexpected probe responses and malformed image pins. Inspect the Docker arguments and forced cleanup with a simulated CLI. |
| C11 | `test_polynomial_oracle_and_augmented_failure`, `test_isolated_empty_augmentation`, `test_isolated_candidate_timeout_and_exception`, `test_release_through_native_runner` | Distinguish failed additional checks from an empty suite on Mbpp/793. Verify the candidate alarm and ordinary exceptions score zero with distinct statuses. Grade and replay one canonical solution from each pinned Plus release without additional model calls. |
| C11, C18 | `test_sealed_conflict_and_replay`, `test_grade_and_replay_provenance` | Regrade twice without sends or changes to the original records. Detect conflicting extraction, completion, grade-change and diagnostic flags. |
| C16 | `test_usage_reconciliation`, `test_conflicting_retry_usage_rebuilt_from_raw_attempts` | Preserve independent token measurements and signed differences. Exclude impossible totals from coverage, rollups and token-based valuation across retries and rebuilds. |

The [isolated grader](matched-local.md#isolated-python-grading) follows the read-only runtime approach in [EvoRouter](https://github.com/bipinbohara/evorouter/blob/c2361c09e7b8ef34fc8fafbf9597a5722896d5c2/evorouter/isolated_evalplus.py) and the unprivileged Docker and local sandbox checks in [MasRouter-v2](https://github.com/bipinbohara/masrouter-v2/blob/78f7c5eee5ce973a7f69a825dfb11c2dae3bb2e8/MAR/Tools/coding/sandbox.py). Both backends use the same hash-checked EvalPlus 0.3.1 worker. It corrects the successful `find_zero` counter and retains per-input timeout status when EvalPlus catches the alarm. The latter leaves pass@1 unchanged.

All eight tests previously blocked by the missing Docker runtime passed with Bubblewrap on Linux. Both pilot and study preflight passed controls for all 14 graders. A live Docker daemon, the six model deployments and the gate's training corpus were unavailable for verification. The following sections record results from earlier revisions.

## Recovery, choice parsing and grade identity after PR #7

| Requirement | Regression cases | Acceptance evidence |
|---|---|---|
| C08 | `test_broken_success_body_retries_same_request`, `test_malformed_envelope_budget_and_usage`, `test_bad_envelope_does_not_override_permanent_failure` | Keep a single operation and request across malformed replies. Charge every attempt, resume with the remaining budget and issue no fourth send after the third durable failure. Preserve permanent errors and the receipt requirement for uncertain delivery. |
| C11 | `test_single_choice_rejects_competing_declarations`, `test_single_choice_allows_rationale_and_an_item_specific_key` | Public checks, ballot parsing and private scoring reject conflicting labels. The current terminal conflict policy supersedes the earlier repair behavior. |
| C18 | `test_grade_and_replay_provenance` | Export and replay reject foreign original grade metadata. Export also checks replay counts, dataset, release, grader, version, metric, run, item and sealed attempt. The contract asset digest and native release digest remain distinct. |

These checks use scripted local responses. They do not require the trained gate or execute generated programs.

## Scoring and reconciliation after PR #6

These offline tests exercise synthetic inputs. The checkpoint and grading fixtures establish the reporting behavior only. Actual trained decisions, isolated code scores and the researcher's local tariff still need validation.

| Control | Regression case | Expected evidence |
|---|---|---|
| C11 | `test_paired_plus_reports`, `test_matched_plus_reports_by_condition`, `test_paired_plus_denominators` | The same sealed program passes the base suite and fails the additional suite. Both files agree on the submission hash. Rebuilding requires no inference or grading. Unresolved estimates remain null. |
| C17 | `test_exclusive_batch_charge`, `test_partial_cost_and_quality` | The 20-credit shared charge and two 1-credit workers total 22. Removing one worker's output rate leaves 21 known, identifies the exact rate and withholds the total. Removing the classifier rate leaves the paid sends visible. |
| C18 | `test_reject_inconsistent_gate_and_scheduler`, `test_skipped_gate_has_no_scheduler`, `test_reused_scheduler_does_not_duplicate_send` | Reject missing, duplicate or changed gates and invalid scheduler references. Preserve legitimate skips and count an earlier attempt's completed scheduler call once. |

## Recovery and preflight changes after PR #5

The earlier table below records the original implementation. The following cases supersede its coverage for five controls. Run `python -m pytest -q tests/test_matched.py` with the frozen files and data root from the [runbook](matched-local.md). The new cases use synthetic responses and disposable journals.

| Control | Regression case | Required outcome |
|---|---|---|
| C06 | `test_offline_output_preflight`, `test_deployment_probes_before_admission` | Report an invalid output root alongside missing assets. Block admission on a failed long-prompt check. |
| C07 | `test_wire_extensions_fail_closed`, `test_clipped_prompt_is_not_a_length_stop` | Reject top-level and nested limits before a send. Distinguish clipped inputs from output length stops. |
| C08 | `test_pre_send_timeouts_may_retry`, `test_repair_recovery_is_an_operation` | Retry known pre-send failures with backoff. Give empty public answers the same bounded syntax repair as malformed answers. |
| C09 | `test_uncertain_dispatch_requires_receipt`, `test_last_uncertain_attempt_cannot_reopen_budget` | Pause on uncertain execution. Preserve the attempt across restart. Refuse stale evidence and prevent a fourth send. |
| C18 | `test_export_rejects_missing_success_and_tampering`, `test_distinct_terminal_rates`, `test_transport_and_format_recovery_have_distinct_owners` | Reject a missing successful retry and changed usage. Separate failures from invalid outputs. Measure recovery per retried operation. |

Real server context behavior, trained gate decisions and isolated code grading still require their corresponding deployments and assets. A change to retry eligibility requires fresh inference for affected comparisons.

## Original PR #5 scope

The target remote is `https://github.com/bipinbohara/llm-scheduler.git`. The initial fetch matched the audited SHA `232d1fe5fcde445ed9e838eff37777aa22469523`. Before opening the PR, a second fetch showed that `origin/run-local` had advanced by two commits to `1669068f2bfd9be9548d46f015a5e4496f5090d2`. The implementation on `codex/matched-local` was rebased onto that tip. Only the target repository changed. The read-only requirements files verified against the following SHA-256 values.

| Input | Digest |
|---|---|
| contract.json | `bbdb229ade24c481bd10a1fe49f83f913e628144865d5ab8ad689a6d611f4181` |
| pilot-selection.json | `be7ccbaa3f73096a97758aec0a20ea5d388ea24052ca1f083649cbe9f83f469a` |
| study-selection.json | `da116366b3745371993afa130c8bfd3f75ac33a5e5a1d5cf9ae0922de4d46a19` |
| Ordered study map | `7ff5795e03177919778a23d5ab7ed5c171b9970e2135b80f42a2de6a82d04b39` |

The effective profile is recorded separately in the plan, campaign and child settings. Its three total transport attempts override the historical contract's four. Validation used synthetic outputs and offline graders only. No live pilot, study, external model request or training took place.

### Compatibility with the sampled pilot

PR #4 added a 12-track sampled pilot. The matched path reuses its `distinct_workers` helper, `debate_models` assignments and shared gate snapshots. Matched tasks still bind the exact frozen IDs and reject `--model_assignment` overrides. The seven focused regression checks passed, including the sampled pilot's loopback test of assignments, votes, logs and resume. Its two-sample dry run retained 96 cells and 192 submissions.

## Verification by control

“Implemented and verified” below describes the specified offline behavior. It carries no live eligibility. Paths are relative to `las_mbpp/` unless shown otherwise. The tests are in `tests/test_matched.py`, `tests/test_run_local.py`, `tests/test_benchmarks.py` and `tests/test_experiment_logging.py`. The [runbook](matched-local.md) gives the field map and commands.

| Control | Priority | Status | Path and native mapping | Test and observed result | Remaining blocker or limit |
|---|---|---|---|---|---|
| C01 | P1 | Implemented and verified | `cli/matrix.py`, `run_artifacts.py` map UTC campaign to cell run ID, settings, checkpoint and file locks | `test_frozen_cells`, `test_writer_collision` produced separate roots and refused a concurrent writer | Clean implementation commit and final host inventory must be recorded for collection |
| C02 | P0 | Implemented and verified | `matched.py`, `benchmarks.py`, `releases.py`, `projections.json` bind typed IDs, release bytes, observations and quotas after native selection | `test_all_post_loader_pins` checked 28 and 4,884 ordered IDs, rejected drift. Five normalized prompt digests matched. All 200 Scheduling cases matched the reference | Local projection hashes are additional checks, independent of the external reference asset-manifest encoding |
| C03 | P0 | Implemented but unverified | `local_models.py`, `matched.py` map aliases to local endpoints, deployment fingerprints, wire model and response echo | `test_injected_cap_or_swapped_model` and `test_aliases_retry_identity_and_redirect` rejected collisions, substitution, redirects and wrong echoes | Six actual deployments and their identity evidence are unavailable |
| C04 | P0 | Implemented and verified | `workflows/submission.py`, `workflows/mbpp_las_distilbert.py` use ordered roster, per-slot worker and separate LAS | `test_native_grid_no_private_feedback` exercised all 112 scripted combinations. `test_original_decisions_unchanged` preserved exits and action order | Later histories can differ with real workers |
| C05 | P0 | Blocked | `checkpoints.py`, `cli/matrix.gate_probe`, native `DistilBertPassrateScorer` and `evaluate_gate_and_las` require pinned bytes, strict state and forward pass | `test_gate_strict_plumbing_and_window` verified a small diagnostic classifier, 512-token window and native routing probe. Scripted threshold checks passed below, at and above 0.803 | Tracked file is a 134-byte LFS pointer. Need real weights, cached tokenizer/base and training lineage. All 12 non-code domains have unverified transfer |
| C06 | P0 | Implemented but unverified | `cli/matrix.py`, `controls.py`, `evaluation.py` separate offline checks and authorized probes | Both preflights loaded all tracks. Twelve non-code positive, negative and malformed control sets passed. All 112 cells were visibly blocked | Gate and endpoints block all cells. Docker and pinned EvalPlus image additionally block 16 code cells |
| C07 | P0 | Implemented and verified | `benchmarks.generation_args`, `local_models.inspect_wire`, `configs/mbpp_local_las.yaml` omit matched output ceilings, preserve preview and body separately | `test_all_public_roles_transport_recovery`, `test_injected_cap_or_swapped_model`, `test_native_journals_replay_and_export` caught a nested cap and preserved the long tail | Server capacity and real length finishes remain unknown |
| C08 | P0 | Implemented and verified | `local_models.py`, `workflows/submission.py`, `journals.py` link send ordinals, public format repairs and native revisions | `test_matched_transport`, `test_format_exhaustion_preserves_single_graph`, `test_ballot_and_final_owners` verified attempts 1–3, no fourth, 409/500, permanent 400 and isolated retries | Remote ambiguous work requires reconciliation outside this client |
| C09 | P1 | Implemented and verified | `journals.interrupted_calls`, `run_artifacts.TracedClient` and native commit/grade journals retain the old call, work IDs and remaining budget | `test_interrupted_retry_resumes_remaining_budget`, `test_repair_resume_uses_saved_decision`, `test_interrupted_after_seal`, `test_no_resend_with_unknown_dispatch` preserved work and blocked unknown dispatch | No exactly-once server claim. Cross-restart elapsed time stays unknown |
| C10 | P0 | Implemented and verified | `workflows/submission.py` allowlists public fields. `prompts.evidence` and the gate receive only their respective inputs. Plus graph testing uses public checks | `test_native_grid_no_private_feedback` checked label, checker, test and owner canaries across workers, scheduler and ballots | Real model disclosures need review during the authorized pilot |
| C11 | P0 | Partially implemented | `scoring.py`, `planning.py`, `math_grader.py`, `evaluation.py` and the existing guarded `code_grader.py` grade sealed artifacts | `test_noncode_controls`, `test_suite_components_without_execution`, `test_evalplus_oracle_pin` passed, including real PRM and TravelPlanner checks, mocked code components and local oracle source verification | Actual isolated base and augmented code execution could not run on this host |
| C12 | P0 | Implemented and verified | `run_artifacts.replay` reconstructs sealed predictions and ballots, archives grade versions and compares public decisions | `test_sealed_replay_marks_parser_drift` and `test_native_journals_replay_and_export` detected drift and made zero additional inference requests | Replaying Plus submissions needs the grader image |
| C13 | P1 | Implemented and verified | `telemetry.py`, `analysis.physical` join actor spans, gates, stage history, roster, skips and selected producer | `test_original_decisions_unchanged` and `test_permanent_failed_votes_missing_roster_and_late_reply` preserved dormant slots and incomplete ballots. `test_gate_measured_before_interrupted_scheduler` retained completed classifier work | Allocation conclusions await real task histories |
| C14 | P1 | Implemented and verified | `telemetry.http_request`, `observe_http_result` and `analysis.py` distinguish logical calls and physical work | `test_native_journals_replay_and_export` reconstructed four calls, five sends, one failed 503, one retry and one recovery across two cells | Unknown reservations are reported separately |
| C15 | P1 | Implemented and verified | `telemetry.py`, `analysis.intervals`, `experiment_report.distribution` use monotonic spans, body timing and linear percentiles | `test_matched_physical_coverage` produced eight cumulative, six occupied and two overlapping seconds. A late answer was discarded with usage preserved | P0 for ranking. Match cutoffs, concurrency, queues and warm-up before comparing |
| C16 | P1 | Implemented and verified | `analysis.counters`, `experiment_report.call_metrics` use physical triples only | `test_matched_physical_coverage` reconciled all three schemas, 100 + 30 = 130, measured zero, conflicting and missing usage. Two-cell journal total was 650 | Real provider coverage unknown |
| C17 | P1 | Implemented and verified | `analysis.cost`, `analysis.shared_charges`, `analysis.export` retain billing inputs, optional local linear tariff, exclusive batch shares and declared inclusive Hidden limits | `test_partial_cost_and_quality` verified missing prices and zero after admission. `test_exclusive_batch_charge` split a synthetic charge of 20 into 5 and 15, reconciled 22 overall and rejected double allocation | P0 for real cost. No user tariff, batch records or GPU measurements supplied. Only the documented valuation formulas are supported |
| C18 | P1 | Implemented and verified | `analysis.export` rebuilds task, actor, send, classifier and grouped JSONL plus JSON and CSV summaries | `test_native_journals_replay_and_export` reconciled Original and a controlled cell. Duplicate and stale evidence was rejected | Synthetic cross-schema equivalence only. No cross-method quality or resource conclusion |

## Run record

Commands ran from the repository root using an existing Python 3.12 environment with the native dependency extras. The first sandboxed loopback run was blocked by socket permissions. The rerun used loopback access and a writable temporary directory. Initial regression tests demonstrated missing Calendar support, ambiguous math acceptance and absent matched placement before implementation.

```bash
git remote -v
git fetch origin run-local
git rev-parse origin/run-local
git switch -c codex/matched-local origin/run-local
# After committing the implementation and fetching the updated base
git fetch origin run-local
git rebase origin/run-local
# Resolved five file conflicts, staged the resolutions and continued the rebase
git rebase --continue
git merge-base --is-ancestor origin/run-local HEAD
export PATH="/tmp/mrtest/bin:$PATH"
mkdir -p results/devtmp
export TMPDIR="$PWD/results/devtmp" XDG_CACHE_HOME="$PWD/results/devtmp/cache"
export LAS_OFFLINE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export R=../feature-requirements/Unified-SOTA/Requirements
export BENCHMARK_DATA_ROOT="$PWD/../feature-requirements/Unified-SOTA/Audit/cache/las"
sha256sum "$R"/*.json
bash scripts/run_pilot.sh --dry-run --samples 2
python -m pytest -q --tb=short
out=$(mktemp -d "$PWD/results/devtmp/verified.XXXXXXXX")
for cohort in pilot study; do
  python -m las_mbpp.cli.matrix plan --requirements "$R" --cohort "$cohort" > "$out/$cohort-plan.json"
  python -m las_mbpp.cli.matrix preflight --requirements "$R" --cohort "$cohort" > "$out/$cohort-check.json"
done
git diff --check origin/run-local...HEAD
/tmp/slr/env/bin/ruff check --no-cache --select E9,F las_mbpp tests
```

The rebased implementation at `1917e4a` produced the Python source digest `6188713ead3723ea1e6f0b6855d5f45374ac80bb6cbd1cddc816ade9af179fab` in both reports. Both plans exited 0 and produced 112 distinct cells. The pilot uses 28 IDs and 224 submissions. The study uses 4,884 per condition and 39,072 overall, with 4,879 per condition in the sensitivity cohort. Both preflights exited 1 for the reported asset and deployment blockers. A separate read-only comparison against `evorouter.masbench.scheduling_tasks` at `4aa99973e411fcd3619ab5f8f7c81260346335af` matched all 1,000 owner texts and all 200 solution sets using the same verified raw calendars. The comparison used only the reference adapter and no model.

The rebased offline suite finished with **121 passed, 8 failed and 1 warning** in 99.31 seconds. The same eight tests failed before the rebase. Five failures reported a missing Docker executable. Three reported that `LAS_EVALPLUS_IMAGE` was unset. All eight stopped at the isolated grading prerequisite. The warning concerns Python 3.12 forking in a multithreaded lock test. The final diff whitespace check and Ruff checks for E9 and F passed. The tests used loopback servers or scripted transports. No candidate was executed on the host to bypass isolation.

## Decision and smallest rerun

The branch preserves the native learned-gate formula and action semantics. The new protocol changes public projections, placement, syntax recovery, strict ballot scoring and the code graph's permitted feedback. Scripted invariance covers equal inputs and replies. It does not establish agreement with an actual trained checkpoint. Treat changes to inputs, gate signals, placement, eligibility or stopping as a new comparison requiring fresh affected cells. Replay a pure scorer change on the same sealed answers.

Recheck the eight Docker-dependent tests on a host with the pinned images. Run the gate preflight with the full state and all six bindings, then review the per-domain applicability and deployment evidence. After separate authorization, the new shared profile requires 224 distinct submitted keys, complete reconciliation and no unresolved grader errors or unauthorized observations. No study should start on the strength of these checks. Real quality, latency, reliability, usage completeness and cost all remain unestablished.

After the [runbook setup](matched-local.md#setup), the focused rerun is

```bash
python -m pytest -q --tb=short \
  tests/test_benchmarks.py::test_polynomial_oracle_and_augmented_failure \
  tests/test_core_utils.py::test_evaluate_code_passes_simple_task \
  tests/test_run_local.py::test_baseline_config_resumes_after_interruption \
  tests/test_run_local.py::test_las_config_uses_separate_router_and_strict_checkpoint \
  tests/test_run_local.py::test_gate_pointer_and_native_timeout \
  'tests/test_run_local.py::test_release_through_native_runner[mbpp-plus]' \
  'tests/test_run_local.py::test_release_through_native_runner[humaneval-plus]' \
  tests/test_run_local.py::test_private_test_failure_does_not_return_hidden_assertions
python -m las_mbpp.cli.matrix preflight --requirements "$R" --gate "$GATE" --cohort pilot
```

MASRouter-v2, EvoRouter and MASRubric require no source edits or automatic reruns for this change. Compare the untrained MASRouter-v2 pilot and trained EvoRouter pilot as separate variants, resolve their worker policies and controller scopes, and keep missing measurements. MASRubric's separate controller and retrieval lineage remain its own prerequisites. Recollect only sibling cells whose actual comparison inputs or policies must change.
