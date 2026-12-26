"""Derived reports for committed evaluation task records."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from statistics import fmean, pstdev, stdev

import pandas as pd

from las_mbpp.usage import reported_usage


def distribution(values):
    values = sorted(value for value in values if type(value) in (int, float) and math.isfinite(value))
    if not values:
        return {"count": 0, **dict.fromkeys(("sum", "mean", "std", "min", "max", "p50", "p90", "p95", "p99"))}

    def percentile(fraction):
        index = (len(values) - 1) * fraction
        lower = int(index)
        return values[lower] + (values[math.ceil(index)] - values[lower]) * (index - lower)

    return {
        "count": len(values), "sum": sum(values), "mean": fmean(values), "std": pstdev(values),
        "min": values[0], "max": values[-1],
        **{f"p{p}": percentile(p / 100) for p in (50, 90, 95, 99)},
    }


def coverage(calls, field, getter):
    values = [value for call in calls if type(value := getter(call)) in (int, float) and math.isfinite(value) and value >= 0]
    return {field: sum(values) if values else None, f"{field}_covered_calls": len(values)}


def call_metrics(calls):
    attempts = []
    covered_calls = Counter()
    seen = set()
    fields_to_count = ("input_tokens", "output_tokens", "total_tokens")
    for call in calls:
        sends = call.get("http_attempts") or [{}]
        start = len(attempts)
        for index, send in enumerate(sends):
            fields = send.get("attributes", {})
            work_id = fields.get("work_id") or fields.get("attempt_id")
            if work_id is not None:
                if work_id in seen:
                    raise ValueError("Duplicate physical work in usage report")
                seen.add(work_id)
            # An SDK reply represents its last request only. Never apply that usage to a failed retry.
            fallback = call.get("provider_usage") if index == len(sends) - 1 else None
            raw = fields.get("raw_usage", fields.get("provider_usage", fallback))
            attempts.append(reported_usage(raw))
        for field in fields_to_count:
            covered_calls[field] += all(field in a for a in attempts[start:])
    usage = {
        "usage_conflict_attempts": sum(a.get("usage_source") == "conflict" for a in attempts),
        "complete_triples": sum(all(k in a for k in fields_to_count) for a in attempts),
    }
    for field in fields_to_count:
        counts = [attempt.get(field) for attempt in attempts]
        known = [value for value in counts if type(value) is int and value >= 0]
        usage[f"known_{field}"] = sum(known) if known or not attempts else None
        usage[f"known_{field}_covered_attempts"] = len(known)
        usage[f"known_{field}_covered_calls"] = covered_calls[field]
        usage[f"missing_{field}_attempts"] = len(attempts) - len(known)
        usage[f"measured_{field}"] = sum(known) if len(attempts) == len(known) else None
    return {
        **usage,
        "provider_retry_seconds": sum(sum(c.get("retry_waits", [])) for c in calls),
        "logical_calls": len(calls), "failed_calls": sum(call.get("ok") is False for call in calls),
        "http_attempts": sum(len(call.get("http_attempts", [])) for call in calls),
        "http_status_counts": dict(Counter(
            str(send.get("attributes", {}).get("status_code", "unavailable"))
            for call in calls for send in call.get("http_attempts", [])
        )),
        "http_covered_calls": sum(bool(call.get("http_attempts")) for call in calls),
        "http_retries": sum(max(0, len(call.get("http_attempts", [])) - 1) for call in calls),
        "finish_reason_covered_calls": sum(bool(call.get("finish_reason")) for call in calls),
        "finish_reasons": dict(Counter(call["finish_reason"] for call in calls if call.get("finish_reason"))),
        "failure_categories": dict(Counter(call["failure_category"] for call in calls if call.get("failure_category"))),
        **coverage(calls, "known_api_fees", lambda call: call.get("api_fee")),
        "call_seconds": distribution(call.get("wall_sec") for call in calls),
    }


def uncommitted_work(events, committed):
    """Recover interrupted calls by ID without counting completed task events a second time."""
    attempts, calls, sends = set(), {}, {}
    for row in events:
        task = row.get("task_attempt")
        if not task or task in committed:
            continue
        attempts.add(task)
        event = row["event"]
        if event in {"llm_call_started", "llm_call"}:
            calls[row["call_id"]] = dict(row["call"])
        elif event == "provider_retry" and row.get("call_id") in calls:
            call = calls[row["call_id"]]
            call["retry_waits"] = [*call.get("retry_waits", []), row["seconds"]]
        elif event == "http_result" or (event in {"span_started", "span_finished"} and row["kind"] == "http_attempt"):
            fields = row if event == "http_result" else row["attributes"]
            sends.setdefault(fields["call_id"], {})[fields["attempt_id"]] = {"attributes": fields}
    for key, call in calls.items():
        if not call.get("http_attempts") and key in sends:
            call["http_attempts"] = list(sends[key].values())
    return {"task_attempts": len(attempts), "unfinished_calls": sum("ok" not in c for c in calls.values()),
            **call_metrics(list(calls.values()))}


def summarize(records, planned):
    calls = [call for task in records for call in task["calls"]]
    samples = [task["summary"] for task in records]
    by_model, by_role, by_function = defaultdict(list), defaultdict(list), defaultdict(list)
    for task in records:
        for call in task["calls"]:
            by_model[call.get("reported_model") or call.get("served_model") or call["request"]["model"]].append((task, call))
            by_role[call.get("agent_name") or call.get("attribution") or "unattributed"].append((task, call))
        for span in task.get("spans", []):
            by_function[span["name"]].append(span)

    def aggregate(groups):
        output = {}
        for name, pairs in groups.items():
            used = {(task["item"]["split"], task["item"]["task_id"]): task for task, _ in pairs}
            output[name] = {
                "tasks_used": len(used),
                "tasks_correct_when_used": sum(task["summary"]["final_is_correct"] is True for task in used.values()),
                **call_metrics([call for _, call in pairs]),
            }
        return output

    correct = sum(row["final_is_correct"] is True for row in samples)
    scored = sum(type(row["final_is_correct"]) is bool for row in samples)
    sample_times = distribution(row.get("sample_wall_seconds", row.get("task_wall_sec")) for row in samples)
    summary = {
        "planned_tasks": planned, "completed_tasks": len(samples), "correct_tasks": correct,
        "failed_tasks": scored - correct, "outcomes": dict(Counter(row["outcome"] for row in samples)),
        "invalid_tasks": sum(row["outcome"] == "invalid" for row in samples),
        "accuracy": correct / scored if scored else None,
        "scored_tasks": scored, "score_coverage": scored / planned if planned else None,
        "accuracy_over_submitted": (correct / len(samples) if scored and not any(
            row["outcome"] in ("evaluation_error", "pending") for row in samples) else None),
        "sample_coverage": len(samples) / planned if planned else None,
        "observed_samples_per_second": sample_times["count"] / sample_times["sum"] if sample_times["sum"] else None,
        "extraction_status": dict(Counter(row.get("extraction_status", "unknown") for row in samples)),
        "calls_by_phase": dict(Counter(call.get("attribution", "unattributed") for call in calls)),
        "answer_reuse_count": sum(row.get("answer_reuse_count", 0) for row in samples),
        "node_failures": sum(row.get("node_failures", 0) for row in samples),
        **call_metrics(calls),
        "model_metrics": aggregate(by_model), "role_metrics": aggregate(by_role),
        "function_metrics": {
            name: {
                "status_counts": dict(Counter(span["status"] for span in spans)),
                "inclusive_seconds": distribution(span.get("inclusive_seconds") for span in spans),
                "exclusive_seconds": distribution(span.get("exclusive_seconds") for span in spans),
            }
            for name, spans in by_function.items()
        },
        "latency_metrics": {
            "sample_wall_seconds": sample_times,
            **{key: distribution(row.get(key) for row in samples) for key in (
                "task_seconds", "graph_seconds", "scoring_seconds", "process_cpu_seconds", "event_sink_seconds",
            )},
            "completion_tokens_per_call_second": distribution(call.get("completion_tokens_per_call_second") for call in calls),
            "http_response_headers_seconds": distribution(
                span.get("inclusive_seconds") for call in calls for span in call.get("http_attempts", [])
            ),
        },
    }
    if records and "output_attempts" in records[0]:
        summary["benchmark_scores"] = benchmark_metrics(records, planned)
    return summary


def plus_reports(run_id, settings, items, records, source_sha256, grades, replay=None):
    """Base and augmented pass@1 on the same selected keys and committed programs."""
    profile = settings.get("matched") or {}
    checkpoint = settings.get("checkpoint") or {}
    runtime = replay if replay is not None else settings
    metadata = dict(
        run_id=run_id, dataset=settings["dataset"], workflow=settings["workflow"],
        model=settings["model"], las_model=settings.get("las_model"),
        method_variant=profile.get("method_variant"), condition=profile.get("condition", settings.get("model_assignment")),
        seed=profile.get("seed"), operating_point=profile.get("operating_point"),
        revision=profile.get("rule", {}).get("revision"),
        parser_version=runtime.get("code_sha256", settings.get("adapter_sha256")),
        math_code_policy=runtime.get("math_code_policy"), original_math_code_policy=settings.get("math_code_policy"),
        grader_version=runtime.get("grader_version"), sandbox=runtime.get("sandbox"),
        cohort=profile.get("cohort"),
        checkpoint={k: checkpoint[k] for k in (
            "condition", "seed", "sha256", "state_sha256", "tokenizer_sha256", "base_revision", "load_outcome",
        ) if k in checkpoint},
        source_sha256=source_sha256, grade_source="replay" if replay is not None else "original",
        original_grader_image=settings.get("grader_image"),
        original_grader_backend=settings.get("grader_backend"),
        original_grader_runtime=settings.get("grader_runtime", settings.get("grader_image")),
        grader_backend=runtime.get("grader_backend"),
        grader_runtime=runtime.get("grader_runtime", runtime.get("grader_image")),
    )
    regraded = {(r["item"]["split"], r["item"]["task_id"]): r for r in replay["grades"]} if replay else {}
    rows = {"base": [], "augmented": []}
    for item in items:
        key = item["split"], item["task_id"]
        record = records.get(key, {})
        grade = grades.get(key, {})
        entry = regraded[key] if replay and record else {}
        score = entry.get("grade", grade.get("score", record.get("grade", {})))
        common = dict(item=item, task_attempt=record.get("task_attempt"), artifact_hash=record.get("artifact_hash"),
                      scorer_version=replay["code_sha256"] if replay else grade.get("scorer_version"),
                      valid_answer=score.get("valid_answer"))
        base = augmented = None
        if not record:
            status = "missing"
        elif entry.get("missing_evidence"):
            status = "missing_evidence"
        elif entry.get("requires_fresh_inference") or entry.get("retry_path_changed"):
            status = "requires_fresh_inference"
        elif score.get("execution_error"):
            status = score["execution_error"]
            base = augmented = False
        elif score.get("correct") is None:
            status = score.get("evaluation_error") or "pending"
        else:
            status = "graded" if score["valid_answer"] else "invalid"
            suites = score["suites"]
            base = suites["base"]["status"] == "pass"
            augmented = base and suites["plus"]["status"] == "pass"
            if (score["evalplus_base_correct"] is not base or score["evalplus_plus_correct"] is not augmented
                    or score["correct"] is not augmented):
                raise ValueError("Inconsistent EvalPlus components")
        suites = score.get("suites", {})
        common.update(status=status, base=suites.get("base"), executed_sha256=score.get("executed_sha256"),
                      raw_sha256=(record.get("output_attempts") or [{}])[-1].get("response_sha256"))
        rows["base"].append(dict(common, passed=base))
        rows["augmented"].append(dict(common, additional=suites.get("plus"), passed=augmented))

    reports = {}
    for name, tasks in rows.items():
        passed = sum(row["passed"] is True for row in tasks)
        unresolved = sum(row["passed"] is None for row in tasks)
        reports[name] = dict(
            **metadata, metric="plus_pass_at_1" if name == "augmented" else "base_pass_at_1", primary=name == "augmented",
            selected=len(items), committed=len(records), passed=passed, unresolved=unresolved,
            pass_at_1=passed / len(items) if items and not unresolved else None, tasks=tasks,
        )
    return reports


def benchmark_metrics(records, planned):
    dataset = records[0]["summary"]["dataset"]
    grades = [r["grade"] for r in records]
    v2 = records[0]["summary"].get("math_code_policy")
    if v2:
        # The operation was admitted. A provider failure is a terminal zero,
        # while checker outages and incompatible histories remain unresolved.
        grades = [dict(g, correct=False, valid_answer=False, evalplus_base_correct=False,
                       suites={s: {"status": "not_run"} for s in ("base", "plus")})
                  if g.get("execution_error") else g for g in grades]
    n = len(grades)
    ready = all(type(g.get("correct")) is bool for g in grades)
    valid = [g for g in grades if g.get("valid_answer")]
    retries = [r["summary"].get("format_retries", 0) for r in records]
    result = {"denominator": n, "planned": planned, "valid": len(valid),
              "completion_rate": len(valid) / n if ready else None, "format_retries": sum(retries),
              "unresolved": sum(g.get("correct") is None for g in grades)}

    def mean(key):
        return fmean(g[key] for g in grades) if ready else None

    key = {"mmlu": "generated_choice_accuracy", "gsm8k": "exact_decimal_accuracy",
           "masbench-reasoning": "all_task_f1", "masbench-scheduling": "reference_slot_success",
           "natural-plan-calendar": "released_slot_accuracy", "natural-plan-trip": "released_itinerary_accuracy",
           "natural-plan-meeting": "strict_valid_plan_rate", "medxpertqa-text": "answer_key_accuracy",
           "travelplanner-sole": "final_pass_rate", "mbpp-plus": "plus_pass_at_1",
           "humaneval-plus": "plus_pass_at_1"}.get(dataset)
    if dataset == "math500":
        key = "prm800k_accuracy" if records[0]["summary"]["grader_method"] == "prm800k" else "math_verify_accuracy"
    if dataset.startswith("hiddenbench"):
        key = "coordinator_accuracy"
        if records[0]["summary"].get("vote_mode") == "strict":
            key = "post_strict_majority_accuracy" if dataset.endswith("hidden") else "full_information_strict_majority"
    score = "f1" if dataset == "masbench-reasoning" else "correct"
    result[key] = mean(score)
    result["primary_metric"] = key
    complete = n == planned and all(row.get("method_status", "submitted") == "submitted"
                                    or v2 and row["grade"].get("execution_error") for row in records)
    result["complete_score"] = result[key] if complete else None
    if not ready:
        return result
    result["first_score"] = sum(g[score] for g, count in zip(grades, retries, strict=True) if not count) / n
    result["first_accuracy"] = sum(g["correct"] for g, count in zip(grades, retries, strict=True) if not count) / n
    result["first_completion"] = sum(g["valid_answer"] for g, count in zip(grades, retries, strict=True) if not count) / n
    if dataset in ("mmlu", "medxpertqa-text"):
        group = "subject" if dataset == "mmlu" else "question_type"
        buckets = defaultdict(list)
        for g in grades:
            buckets[g.get(group) or "unknown"].append(g)
        result["by_" + group] = {
            name: {"count": len(rows), "valid": sum(g["valid_answer"] for g in rows),
                   "correct": sum(g["correct"] for g in rows), "accuracy": fmean(g["correct"] for g in rows)}
            for name, rows in buckets.items()
        }
        if dataset == "mmlu":
            result["macro_accuracy"] = fmean(item["accuracy"] for item in result["by_subject"].values())
    elif dataset.endswith("-plus"):
        result["base_pass_at_1"] = mean("evalplus_base_correct")
        for name in ("base", "plus"):
            result[name + "_statuses"] = dict(Counter(g["suites"][name]["status"] for g in grades))
    elif dataset == "masbench-reasoning":
        result.update(answered_f1=fmean(g["f1"] for g in valid) if valid else None, exact_match=mean("correct"))
    elif dataset == "masbench-scheduling":
        result.update(reference_match=mean("reference_slot_correct"), feasibility=mean("calendar_feasible"))
    elif dataset in ("natural-plan-calendar", "natural-plan-trip"):
        result["strict_valid_rate"] = mean("strict_valid")
        result["exact_plan_match"] = mean("exact_plan_match")
    elif dataset == "natural-plan-meeting":
        result.update(released_count_match=mean("released_count_match"),
                      above_reference=sum(g["exceeds_reference"] for g in grades))
    elif dataset == "travelplanner-sole":
        result["delivery_rate"] = mean("delivered")
        checks = {}
        for name in grades[0]["constraints"]:
            rows = [g["constraints"][name] for g in grades if g["constraints"][name]["applicable"]]
            checked = sum(r["checked"] for r in rows)
            passed = sum(r["passed"] is True for r in rows)
            checks[name] = dict(applicable=len(rows), evaluated=checked, passed=passed, failed=checked - passed,
                                not_checked=len(rows) - checked, pass_rate=passed / checked if checked else None)
        result["constraints"] = checks
    elif dataset.startswith("hiddenbench") and grades[0]["vote_outcomes"]:
        result["coordinator_accuracy"] = mean("coordinator_correct")
        for phase in ("pre", "post"):
            votes = [g["vote_outcomes"][phase] for g in grades]
            scores = [v["fraction"] for v in votes]
            result[phase] = dict(mean=fmean(scores), pooled=sum(v["correct_votes"] for v in votes) /
                                 sum(v["required"] for v in votes), valid=fmean(v["valid_fraction"] for v in votes),
                                 sem=stdev(scores) / math.sqrt(n) if n > 1 else None,
                                 strict_majority=fmean(v["strict_majority"] for v in votes),
                                 timeouts=sum(v["timeouts"] for v in votes),
                                 invocation_errors=sum(v["invocation_errors"] for v in votes),
                                 ties=sum(v["tie"] for v in votes))
        result["improvement"] = result["post"]["mean"] - result["pre"]["mean"]
    return result


def compare_profiles(first, second):
    """Compare Full pre-votes with Hidden post-votes for common, measured scenarios only."""
    profiles = {row["dataset"]: row for row in (first, second)}
    if (profiles.keys() != {"hiddenbench-hidden", "hiddenbench-full"}
            or not first.get("release_hash") or first["release_hash"] != second.get("release_hash")):
        raise ValueError("Expected opposite HiddenBench profiles from the same release")

    def observations(profile, phase):
        values = {}
        for row in profiles[profile]["grades"]:
            key = row["item"]["task_id"]
            if type(key) not in (str, int) or key in values:
                raise ValueError("Duplicate or invalid scenario ID")
            phase_result = row["grade"].get("vote_outcomes", {}).get(phase, {})
            value = phase_result.get("fraction")
            if value is not None and (type(value) not in (float, int) or not 0 <= value <= 1):
                raise ValueError("Invalid vote fraction")
            values[key] = value if row["submitted"] else None
        return values

    hidden = observations("hiddenbench-hidden", "post")
    full = observations("hiddenbench-full", "pre")
    pairs = []
    for key, post in hidden.items():
        if key in full:
            pre = full[key]
            gap = pre - post if post is not None and pre is not None else None
            pairs.append({"task_id": key, "hidden_post": post, "full_pre": pre, "difference": gap})
    measured = [pair["difference"] for pair in pairs if pair["difference"] is not None]
    return {"pairs": pairs, "measured_pairs": len(measured), "mean_difference": fmean(measured) if measured else None}


def chrome_trace(spans, **metadata):
    events = []
    for span in spans:
        at = datetime.fromisoformat(span["started_at"]).timestamp() * 1e6
        event = {
            "name": span["name"], "cat": span["kind"], "pid": span["pid"], "tid": span["thread_id"],
            "ts": at, "args": {
                "span_id": span["span_id"], "parent_span_id": span["parent_span_id"],
                "trace_id": span["trace_id"], "task_attempt": span["task_attempt"], "task_id": span["task_id"],
                "status": span.get("status", "incomplete"), **span["attributes"],
            },
        }
        duration = span.get("inclusive_seconds")
        if duration is None:
            event.update(ph="i", s="t")
            event["args"]["observed_seconds"] = span.get("observed_seconds")
        else:
            event.update(ph="X", dur=duration * 1e6)
        events.append(event)
    return {"traceEvents": sorted(events, key=lambda event: event["ts"]), "displayTimeUnit": "ms", "metadata": metadata}


def flatten(record, prefix=""):
    for name, value in record.items():
        key = prefix + name
        if isinstance(value, dict):
            yield from flatten(value, key + ".")
        else:
            yield key, value


def excel_cell(value):
    if isinstance(value, (dict, list, tuple)):
        value = json.dumps(value, ensure_ascii=False)
    if not isinstance(value, str):
        return value
    value = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", value)
    if value.lstrip().startswith(("=", "+", "-", "@")):
        value = "'" + value
    return value[:32767]


def workbook(path, report):
    tasks = report["tasks"]
    summary = report["summary"]
    tables = {name: [] for name in ("tasks", "agents", "calls", "events", "rounds", "spans", "http_attempts")}
    for task in tasks:
        keys = {key: task.get(key) for key in ("task_attempt", "trace_id", "evaluation_index")}
        keys.update(split=task["item"]["split"], task_id=task["item"]["task_id"], run_id=report["metadata"]["run_id"])
        tables["tasks"].append({
            **keys, **task["summary"], "query": task["task_description"], "reference_answer": task.get("reference_answer"),
            "raw_response": task.get("raw_response"), "extracted_answer": task["summary"]["final_code"],
        })
        names = sorted(set(task["execution"]["observed_nodes"]) | {f"debate_agent_{name}" for name in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:task["execution"]["allocated_workers"]]})
        for agent in names:
            assigned_calls = [call for call in task["calls"] if call.get("agent_name") == agent]
            model = task["execution"]["observed_nodes"].get(agent)
            if model is None and agent.startswith("debate_agent_"):
                model = report["metadata"]["settings"].get("model")
            execution = task["execution"]
            final_agent = "final_output_unit" if execution["final_node"] == "final_output_unit" else execution["final_source_agent"]
            tables["agents"].append({
                **keys, "agent": agent, "model": model, "final_node": final_agent == agent,
                "executions": sum(span["kind"] == "node" and span["attributes"].get("agent") == agent for span in task.get("spans", [])),
                **dict(flatten(call_metrics(assigned_calls))),
            })
        for call in task["calls"]:
            tables["calls"].append({**keys, **dict(flatten({key: v for key, v in call.items() if key != "http_attempts"}))})
            for attempt in call.get("http_attempts", []):
                tables["http_attempts"].append({**keys, **dict(flatten(attempt))})
        for event in task.get("events", []):
            tables["events"].append({**keys, **dict(flatten(event))})
            if event["event"] == "round":
                tables["rounds"].append({**keys, **event})
        for span in task.get("spans", []):
            tables["spans"].append({**keys, **dict(flatten(span))})
    for name in ("model_metrics", "role_metrics", "function_metrics", "latency_metrics"):
        tables[name] = [{"name": key, **dict(flatten(values))} for key, values in summary[name].items()]
    tables["run_summary"] = [
        {"field": name, "value": value}
        for name, value in flatten({key: value for key, value in report.items() if key != "tasks"})
    ]
    rollovers = {"calls", "events", "rounds", "spans", "http_attempts"}
    max_rows = 1_048_575
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, rows in tables.items():
            if name not in rollovers:
                pd.DataFrame([{key: excel_cell(val) for key, val in row.items()} for row in rows]).to_excel(writer, sheet_name=name, index=False)
                continue
            for idx, offset in enumerate(range(0, max(len(rows), 1), max_rows), 1):
                chunk = rows[offset:offset + max_rows]
                pd.DataFrame([{key: excel_cell(val) for key, val in row.items()} for row in chunk]).to_excel(writer, sheet_name=f"{name}_{idx}", index=False)
