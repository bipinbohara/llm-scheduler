"""Shared selection, preflight and submission policy for both native workflows."""

from __future__ import annotations

import hashlib
import json
import time
from importlib.metadata import version

from las_mbpp import choice_policy, math_code_policy
from las_mbpp.benchmarks import PLUS_NAMES, SELECTED_GRADES, SIZES, load_tasks
from las_mbpp.evaluation import grader_metadata, matched_grader
from las_mbpp.experiment_report import call_metrics
from las_mbpp.local_models import LocalChatClient, get_local_model
from las_mbpp.prompts import evidence, worker_system
from las_mbpp.scoring import CHOICE_CONFLICT, ballot_result, grade, stage_check, subprocess_grade
from las_mbpp.telemetry import CURRENT, event, model_node
from las_mbpp.validation_history import submitting_worker


def select_tasks(args, splits, native_loader):
    ids = None
    if args.task_ids is not None:
        raw = args.task_ids.strip()
        ids = json.loads(raw) if raw.startswith("[") else [part.strip() for part in raw.split(",")]
        if (not isinstance(ids, list) or not ids or any(type(k) not in (str, int) or not str(k).strip() for k in ids)
                or len(set(map(str, ids))) != len(ids)):
            raise ValueError("Expected nonempty, distinct task IDs")
        if args.dataset == "mbpp":
            ids = list(map(int, ids))
    if args.balanced_mmlu and args.dataset != "mmlu":
        raise ValueError("--balanced_mmlu requires MMLU")
    if args.vote_mode != "decision" and (not args.dataset.startswith("hiddenbench-") or args.llm_api != "local"):
        raise ValueError("Ballots require HiddenBench and the OpenAI-compatible worker client")
    if args.format_retries and args.dataset not in SIZES:
        raise ValueError("No format retry contract for native workloads")
    if args.math_grader == "prm800k" and args.dataset != "math500":
        raise ValueError("PRM800K requires MATH-500")
    if "test" in splits and len(splits) > 1 and args.dataset.startswith("masbench-"):
        raise ValueError("Cannot combine all difficulties with a subset")
    if getattr(args, "matched", None):
        from las_mbpp.matched import bind_tasks, digest
        if digest(ids) != args.matched["selection_sha256"] or splits != ["test"]:
            raise ValueError("Wrong typed IDs or split")
    batches = [load_tasks(args.dataset, split, limit=args.limit_per_split, task_ids=ids, native_loader=native_loader,
                       balanced=args.balanced_mmlu, vote_mode=args.vote_mode, math_grader=args.math_grader)
            for split in splits]
    if getattr(args, "matched", None):
        bind_tasks(args, batches[0])
    return batches


def probe_models(*pairs):
    seen = set()
    for client, model in pairs:
        if isinstance(client, LocalChatClient) and model not in seen:
            result = client.probe(model)
            print(f"{model} -> {result['reported_model']} ({result['finish_reason']})")
            seen.add(model)
    if not seen:
        raise ValueError("--probe requires a configured OpenAI-compatible model")


def configure_benchmark(run, args, settings, tasks, worker, router=None):
    for client, prefix in ((worker, ""), (router, "las_")):
        if isinstance(client, LocalChatClient):
            model = settings[prefix + "model"]
            binding = get_local_model(model, client.registry)
            config = binding.manifest()
            if getattr(args, "matched", None):
                config.pop("endpoint")
            settings[prefix + "binding"] = {**config, "timeout": client.timeout,
                                            "transport_attempts": client.attempts}
    dataset = args.dataset
    if getattr(args, "matched", None) and dataset in choice_policy.TRACKS:
        settings["choice_policy"] = choice_policy.POLICY
    v2 = bool(getattr(args, "matched", None) and dataset in math_code_policy.TRACKS)
    if v2:
        math_code_policy.validate_tasks(dataset, tasks)
        if dataset == "math500" and (args.math_grader != "prm800k" or any(not t.get("checker") for t in tasks)):
            raise ValueError("Matched MATH-500 requires PRM800K")
    if dataset in SIZES:
        settings.update(format_retries=args.format_retries, vote_mode=args.vote_mode,
                        balanced_mmlu=args.balanced_mmlu, adapter_sha256=run.provenance["code_sha256"])
        if dataset == "math500":
            settings["math_grader"] = args.math_grader
            if not subprocess_grade("math", tasks[0].get("checker"), "1", "1"):
                raise RuntimeError("MATH-500 preflight failed")
        elif dataset == "travelplanner-sole":
            subprocess_grade("travel", tasks[0]["checker"])
    if dataset in PLUS_NAMES and not v2:
        from evalplus.sanitize import sanitize

        if version("evalplus") != "0.3.1" or not callable(sanitize):
            raise RuntimeError("Expected EvalPlus 0.3.1 sanitizer")
    if dataset in PLUS_NAMES or dataset in ("mbpp", "humaneval"):
        settings.update(grader_metadata(dataset in PLUS_NAMES))
    if v2:
        settings.update(math_code_policy=math_code_policy.VERSION, **matched_grader(dataset, settings))
    run.configure(settings, tasks)


def collect_votes(task, client, model, rows=None):
    phase = "pre" if rows is None else "post"
    votes = []
    for agent in task["agents"]:
        name = f"debate_agent_{agent}"
        prior = None
        if rows is not None:
            prior = next((r for r in reversed(rows) if r["agent_name"] == name), None)
            if not prior:
                continue  # A native early exit may leave part of the roster dormant.
        prompt = prior["agent_input"] if prior else task["description"] + evidence(task, agent, 0)
        previous = None
        attempts = []
        for ordinal in range(1, CURRENT.get().run.settings["format_retries"] + 2):
            instruction = "For the ballot, reply with exactly one listed choice label and no explanation."
            if previous:
                instruction += " The prior format was invalid. Submit just the letter."
            CURRENT.get().repair_of = previous
            result = model_node(
                client, f"vote_{phase}", name, model=task.get("debate_models", {}).get(agent, model),
                system_prompt=worker_system(task) + "\n\n" + instruction,
                user_prompt=prompt, ballot=prior["agent_output"] if prior else "",
            )
            CURRENT.get().repair_of = None
            eligible = result["ok"] and result["finish_reason"] not in ("length", "max_tokens", "max_output_tokens")
            label, conflict = ballot_result(
                result["output_text"], task["options"], matched=bool(task.get("matched"))
            ) if eligible else (None, False)
            previous = result.get("_trace_call_id")
            attempts.append(dict(ordinal=ordinal, call_id=previous, label=label,
                                 retry_reason="invalid_ballot" if eligible and not label and not conflict else None,
                                 conflicting_choices=conflict))
            retry = bool(eligible and not label and not conflict and ordinal <= CURRENT.get().run.settings["format_retries"])
            if task.get("matched"):
                attempts[-1].update(retry_scheduled=retry, finish_reason=result["finish_reason"],
                                    response_sha256=hashlib.sha256(result["output_text"].encode()).hexdigest())
                event("ballot_attempt", phase=phase, agent=agent, **attempts[-1])
            if not retry:
                break
        votes.append(dict(agent=agent, label=label, attempts=attempts, error=result["error"], call_id=previous,
                          timed_out=result.get("failure_category") == "timeout",
                          prior_call_id=prior["workflow_call_id"] if prior else None))
    return votes


def run_submission(pipeline, *, task, client, model, **kwargs):
    if "dataset" not in task:
        rows, final, code = pipeline(task=task, client=client, model=model, **kwargs)
        return rows, final, code, {}
    # The execution graph never receives labels, test cases, checker paths or feasibility rules.
    public = {k: task[k] for k in (
        "dataset", "description", "function_name", "prompt_stub", "task_id", "split", "agents", "facts",
        "options", "vote_mode", "evalplus", "days", "matched", "debate_models",
    ) if k in task}
    public["tests"] = []
    trace = CURRENT.get()
    if assignments := trace.run.settings.get("debate_models"):
        public["debate_models"] = {agent: assignments[agent] for agent in task.get("agents", "ABC")}
    if "debate_models" in public:
        mode = (trace.run.settings.get("matched") or {}).get("condition") or trace.run.settings.get("model_assignment")
        event("worker_assignment", output_attempt=1, planned_model=model,
              mode=mode, assigned=public["debate_models"])
    retries = trace.run.settings["format_retries"]
    trace.output_attempt = 1
    started = time.perf_counter()
    attempts, votes = [], {}
    voters = task.get("vote_mode") in ("measure", "strict")
    if voters:
        votes["pre"] = collect_votes(public, client, model)
    rows, final, artifact = pipeline(task=public, client=client, model=model, **kwargs)
    if voters:
        votes["post"] = collect_votes(public, client, model, rows)
    for row in rows:
        row["output_attempt"] = 1
    if task.get("matched"):
        for row in rows:
            event("transition", stage=row["stage_name"], stage_index=row["stage_index"],
                  action=row.get("route_action"), agent=row["agent_name"])
        for row in rows:
            if row["stage_name"] == "debate_initial" and any(r["stage_name"] == "debate_final" for r in rows):
                event("peer_message", message_id=row["workflow_call_id"], sender=row["agent_name"],
                      recipients=[r["agent_name"] for r in rows if r["stage_name"] == "debate_final"
                                  and r["agent_name"] != row["agent_name"]],
                      content_ref=[row["stage_index"], "output_code"])
    active = {r["agent_name"] for r in rows if r["stage_name"].startswith("debate_")}
    for slot in task.get("agents", "ABC"):
        if f"debate_agent_{slot}" not in active:
            event("skipped_slot", slot_id=slot, reason="native_route", action=rows[-1].get("route_action"))
    source = submitting_worker(rows)
    producer = source["workflow_call_id"]
    v2 = math_code_policy.active(public)
    operation = producer
    matched_choice = task.get("matched") and task["dataset"] in choice_policy.TRACKS
    if matched_choice and task["dataset"] in choice_policy.ANSWERS:
        # Routing may reuse an intermediate worker. Validate its entire response.
        final = stage_check(public, source["agent_output"], "submission")
        artifact = final["code"]
    for index in range(retries + 1):
        trace.output_attempt = index + 1
        if index:
            started = time.perf_counter()
            trace.repair_of = producer
            response = model_node(
                client, "format_repair", source["agent_name"], model=source["model"],
                system_prompt=source["system_prompt"],
                user_prompt=source["agent_input"] + "\nThe submission format was invalid. "
                            "Return only the requested answer in the original public format.",
            )
            trace.repair_of = None
            producer = response["_trace_call_id"]
            final = stage_check(public, response["output_text"], "format_repair")
            artifact = final["code"]
        if v2 and task["dataset"] == "math500":
            artifact = final["expression"]
        reason = final.get("output_format_error") if task.get("vote_mode") != "strict" else None
        calls = [call for backend in (client, kwargs.get("las_client")) if backend
                 for call in backend.calls if call.get("output_attempt") == index + 1]
        vote_errors = sum(bool(v["error"]) for group in votes.values() for v in group)
        failed = (any(not c["ok"] and c["stage_name"] not in ("vote_pre", "vote_post") for c in calls)
                  or any(row.get("api_error") for row in rows))
        retry = bool(reason and reason != CHOICE_CONFLICT and index < retries and not failed)
        snapshot = dict(index=index + 1, prediction=artifact, output_format_error=reason, retry_scheduled=retry,
                        producer_call_id=producer, elapsed_seconds=time.perf_counter() - started,
                        votes=votes, execution_error=failed, vote_errors=vote_errors, usage=call_metrics(calls),
                        call_ids=[c["call_id"] for c in calls])
        if v2:
            # The native route reuses the selected worker's public evaluation.
            # Never feed its assembled code back through the completion parser.
            call = next(c for c in calls if c["call_id"] == producer)
            snapshot.update(
                math_code_policy=math_code_policy.VERSION, operation_id=operation,
                predecessor=call["repair_of"], remaining_allowance=retries - index,
                cause=attempts[-1]["output_format_error"] if attempts else "initial",
                retry_eligible=bool(reason and not failed),
                response_sha256=call["response_sha256"], validator_input=call["response"],
                validator_input_sha256=call["response_sha256"], finish_reason=call["finish_reason"],
                artifact_kind=final.get("artifact_kind"), public_valid=not reason,
                artifact_sha256=hashlib.sha256(artifact.encode()).hexdigest() if not reason else None,
            )
        if matched_choice:
            call = next(c for c in calls if c["call_id"] == producer)
            snapshot.update(choice_policy=choice_policy.POLICY, option_labels=list(task["options"]),
                            response_sha256=call["response_sha256"], finish_reason=call["finish_reason"])
        attempts.append(snapshot)
        event("output_attempt", **snapshot)
        if not retry:
            break
    event("finalization", selected_call=producer, output_attempt=len(attempts), terminal_stage=rows[-1]["stage_name"],
          reason="provider_error" if failed else reason or rows[-1].get("route_action") or "completed")
    if failed:
        failure = "timeout" if any(c.get("failure_category") == "timeout" for c in calls) else "provider_error"
        score = dict(correct=None, valid_answer=None, execution_error=failure)
    elif task.get("matched") or task["dataset"] in PLUS_NAMES or task["dataset"] in SELECTED_GRADES:
        score = dict(correct=None, valid_answer=None, evaluation_status="pending")
    else:
        score = grade(task, artifact, votes)
    return rows, final, artifact, {"output_attempts": attempts, "score": score}
