"""Shared selection, preflight and submission policy for both native workflows."""

from __future__ import annotations

import json
import time
from importlib.metadata import version

from las_mbpp.benchmarks import PLUS_NAMES, SELECTED_GRADES, SIZES, load_tasks
from las_mbpp.evaluation import probe_grader
from las_mbpp.experiment_report import call_metrics
from las_mbpp.local_models import LocalChatClient, get_local_model
from las_mbpp.prompts import evidence, worker_system
from las_mbpp.scoring import ballot, grade, subprocess_grade, tally
from las_mbpp.telemetry import CURRENT, event, model_node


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
    return [load_tasks(args.dataset, split, limit=args.limit_per_split, task_ids=ids, native_loader=native_loader,
                       balanced=args.balanced_mmlu, vote_mode=args.vote_mode, math_grader=args.math_grader)
            for split in splits]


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
            settings[prefix + "binding"] = {**binding.manifest(), "timeout": client.timeout,
                                            "transport_attempts": client.attempts}
    dataset = args.dataset
    if dataset in SIZES:
        settings.update(format_retries=args.format_retries, vote_mode=args.vote_mode,
                        balanced_mmlu=args.balanced_mmlu, adapter_sha256=run.provenance["code_sha256"])
        if dataset == "math500":
            settings["math_grader"] = args.math_grader
            if not subprocess_grade("math", tasks[0].get("checker"), "1", "1"):
                raise RuntimeError("MATH-500 preflight failed")
        elif dataset == "travelplanner-sole":
            subprocess_grade("travel", tasks[0]["checker"])
    if dataset in PLUS_NAMES:
        from evalplus.sanitize import sanitize

        if version("evalplus") != "0.3.1" or not callable(sanitize):
            raise RuntimeError("Expected EvalPlus 0.3.1 sanitizer")
    if dataset in PLUS_NAMES or dataset in ("mbpp", "humaneval"):
        settings["grader_image"] = probe_grader(dataset in PLUS_NAMES)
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
        result = model_node(
            client, f"vote_{phase}", name, model=task.get("debate_models", {}).get(agent, model),
            system_prompt=worker_system(task) + "\n\nFor the ballot, reply with exactly one listed choice label and no explanation.",
            user_prompt=prompt, ballot=prior["agent_output"] if prior else "",
        )
        eligible = result["ok"] and result["finish_reason"] != "length"
        votes.append(dict(agent=agent, label=ballot(result["output_text"], task["options"]) if eligible else None,
                          error=result["error"], call_id=result.get("_trace_call_id"),
                          timed_out=result.get("failure_category") == "timeout",
                          prior_call_id=prior["workflow_call_id"] if prior else None))
    return votes


def run_submission(pipeline, *, task, client, model, **kwargs):
    if "dataset" not in task:
        rows, final, code = pipeline(task=task, client=client, model=model, **kwargs)
        return rows, final, code, {}
    # The execution graph never receives labels, test cases, checker paths or feasibility rules.
    public = {key: value for key, value in task.items() if key not in ("private", "checker")}
    trace = CURRENT.get()
    if assignments := trace.run.settings.get("debate_models"):
        public["debate_models"] = {agent: assignments[agent] for agent in task.get("agents", "ABC")}
    retries = trace.run.settings["format_retries"]
    attempts, all_rows = [], []
    voters = task.get("vote_mode") in ("measure", "strict")
    for index in range(retries + 1):
        trace.output_attempt = index + 1
        started = time.perf_counter()
        if "debate_models" in public:
            event("worker_assignment", output_attempt=index + 1, planned_model=model,
                  mode=trace.run.settings["model_assignment"], assigned=public["debate_models"])
        votes = {}
        if voters:
            votes["pre"] = collect_votes(public, client, model)
        rows, final, artifact = pipeline(task=public, client=client, model=model, **kwargs)
        reason = final.get("output_format_error")
        if voters:
            votes["post"] = collect_votes(public, client, model, rows)
            if task["vote_mode"] == "strict":
                post = votes["post"]
                # A dormant LAS slot or a failed send cannot be fixed by regenerating the answer.
                eligible = len(post) == len(task["agents"]) and not any(v["error"] for v in post)
                reason = "incomplete_post_ballot" if eligible and not tally(task["agents"], post)["complete"] else None
        for row in rows:
            row["output_attempt"] = index + 1
        all_rows.extend(rows)
        calls = [call for backend in (client, kwargs.get("las_client")) if backend
                 for call in backend.calls if call.get("output_attempt") == index + 1]
        vote_errors = sum(bool(v["error"]) for group in votes.values() for v in group)
        failed = (any(not c["ok"] and c["stage_name"] not in ("vote_pre", "vote_post") for c in calls)
                  or any(row.get("api_error") for row in rows))
        retry = bool(reason and index < retries and not failed)
        snapshot = dict(index=index + 1, prediction=artifact, output_format_error=reason, retry_scheduled=retry,
                        elapsed_seconds=time.perf_counter() - started, votes=votes, execution_error=failed,
                        vote_errors=vote_errors, usage=call_metrics(calls), call_ids=[c["call_id"] for c in calls])
        attempts.append(snapshot)
        event("output_attempt", **snapshot)
        if not retry:
            break
    if failed:
        score = dict(correct=None, valid_answer=None, execution_error="provider_error")
    elif task["dataset"] in PLUS_NAMES or task["dataset"] in SELECTED_GRADES:
        score = dict(correct=None, valid_answer=None, evaluation_status="pending")
    else:
        score = grade(task, artifact, votes)
    return all_rows, final, artifact, {"output_attempts": attempts, "score": score}
