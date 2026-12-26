"""Offline reconstruction from native journals. Only HTTP result rows carry chat usage."""

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from las_mbpp import choice_policy, journals, math_code_policy
from las_mbpp.benchmarks import SELECTED_GRADES, dataset_name
from las_mbpp.experiment_report import distribution
from las_mbpp.local_models import unique_object
from las_mbpp.matched import check_campaign, digest
from las_mbpp.releases import sha256
from las_mbpp.run_artifacts import (
    atomic_write, check_grade_binding, grade_binding, run_signature, validate_saved_grade, write_json,
)
from las_mbpp.usage import reconcile_usage

TOKENS = ("input_tokens", "raw_output_tokens", "raw_total_tokens")


def counters(row, schema="las"):
    raw = {"las": row.get("raw_usage"), "masrouter": row.get("usage"), "evorouter": row}[schema] or {}
    return reconcile_usage(raw)


def measure(values, unit):
    observations = [v for v in values if v is not None]
    missing = len(values) - len(observations)
    stats = distribution(observations)
    return dict(
        unit=unit,
        expected=len(values),
        observed=len(observations),
        missing=missing,
        known=stats["sum"],
        total=stats["sum"] if not missing else None,
        reason="missing measurement" if missing else None,
        median=stats["p50"],
        p95=stats["p95"],
    )


def totals(work):
    result = {k: measure([r.get(k) for r in work], "tokens") for k in TOKENS}
    result["elapsed_s"] = measure([r.get("elapsed_s") for r in work], "seconds")
    result["complete_triples"] = sum(bool(r.get("usage_complete")) for r in work)
    result["usage_conflicts"] = sum(r.get("usage_source") == "conflict" for r in work)
    result["total_mismatches"] = sum(r.get("total_tokens_difference") not in (None, 0) for r in work)
    return result


def intervals(spans, parent=None):
    duration = occupied = 0
    cursor = -math.inf
    for start, end in sorted(spans):
        if end < start:
            raise ValueError("Negative interval")
        if parent:
            start, end = max(start, parent[0]), min(end, parent[1])
        duration += max(0, end - start)
        occupied += max(0, end - max(cursor, start))
        cursor = max(cursor, end)
    result = dict(cumulative_s=duration, occupied_s=occupied, overlap_s=duration - occupied)
    if parent:
        result["exclusive_s"] = parent[1] - parent[0] - occupied
    return result


def valuation(work, rates):
    """Return the charge and the exact inputs preventing valuation, if any."""
    if not rates:
        return None, ["missing versioned tariff"]
    issues = [f"missing tariff {k}" for k in ("version", "unit") if not rates.get(k)]
    if work["kind"] == "classifier":
        if rates.get("classifier_per_second") is None:
            issues.append("missing classifier_per_second")
        if work.get("elapsed_s") is None:
            issues.append("missing classifier elapsed_s")
        if issues:
            return None, issues
        return work["elapsed_s"] * rates["classifier_per_second"], []

    if not work.get("served_model"):
        issues.append("missing served_model")
    elif work["served_model"] != work["requested_model"]:
        issues.append("served_model differs from requested_model")
    else:
        price = rates.get("models", {}).get(work["served_model"])
        if price is None:
            issues.append("missing tariff for served_model")
        else:
            if not work.get("deployment_id"):
                issues.append("missing work deployment_id")
            if not price.get("deployment_id"):
                issues.append("missing tariff deployment_id")
            elif work.get("deployment_id") and work["deployment_id"] != price["deployment_id"]:
                issues.append("deployment_id differs from tariff")
            issues.extend(f"missing {k}" for k in ("per_input_token", "per_raw_output_token") if price.get(k) is None)
    if work.get("usage_source") == "conflict":
        issues.append("conflicting usage")
    elif not work["usage_complete"]:
        missing = [f"missing {k}" for k in TOKENS if work.get(k) is None]
        issues.extend(missing or ["incomplete usage"])
    if issues:
        return None, issues
    amount = (work["input_tokens"] * price["per_input_token"]
              + work["raw_output_tokens"] * price["per_raw_output_token"])
    return amount, []


def cost(work, rates):
    return valuation(work, rates)[0]


def missing_cost_reason(work, rates):
    if work["cost"] is not None:
        return None
    issues = work["cost_issues"] if "cost_issues" in work else valuation(work, rates)[1]
    return ", ".join(issues) or None


def shared_charges(rates):
    """Index exclusive shares of user-supplied charges. Never infer a share from usage."""
    seen, allocations = set(), {}
    for batch in (rates or {}).get("shared_charges", []):
        key, amount, shares = batch.get("charge_id"), batch.get("amount"), batch.get("shares")
        if (
            not rates.get("unit")
            or not rates.get("version")
            or not isinstance(key, str)
            or not key
            or key in seen
            or not batch.get("deployment_id")
            or type(amount) not in (float, int)
            or not math.isfinite(amount)
            or amount < 0
            or not isinstance(shares, dict)
            or any(type(v) not in (float, int) or not 0 <= v <= 1 for v in shares.values())
            or not math.isclose(math.fsum(shares.values()), 1, rel_tol=0, abs_tol=1e-12)
            or shares.keys() & allocations.keys()
        ):
            raise ValueError("Invalid or duplicate shared charge")
        seen.add(key)
        for wid, share in shares.items():
            allocations[wid] = (batch["deployment_id"], key, share, amount * share)
    return allocations


def cost_issues(work):
    """Count affected physical operations per reason, independent of charge totals."""
    return dict(Counter(reason for w in work for reason in w["cost_issues"]))


def read_rows(path):
    rows, tail = journals.recover(path)
    if tail:
        raise ValueError(f"Torn journal {path}, resume before analysis")
    return rows


def is_scheduler(call):
    markers = (call["role_class"] == "scheduler", call["component"] == "router",
               call["stage_name"] == "router_decision", call["agent_name"] == "las_router",
               call["slot_id"] == "LAS")
    if any(markers) and not all(markers):
        raise ValueError("Inconsistent scheduler role or slot")
    return all(markers)


def check_gate(e):
    for key in ("classifier_elapsed_s", "gate_elapsed_s", "classifier", "score", "threshold"):
        value = e.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid gate measurement {key}")
    expected = "passed_threshold_call_las" if e["score"] >= e["threshold"] else "below_threshold_skip_las"
    if not e.get("span_id") or e["gate_decision"] != expected:
        raise ValueError("Invalid gate span or threshold decision")


def routing_event(e):
    return (e["event"] in ("gate_result", "router_decision", "reused_call")
            or e["event"] in ("span_started", "span_finished") and e["name"] == "router_decision"
            or e["event"] == "span_finished" and e["name"] == "router.forward")


def check_committed_routing(record, events):
    """The sealed graph describes the selected attempt, never its abandoned predecessors."""
    attempt = record["task_attempt"]
    saved = [e for e in record["events"] if routing_event(e)]
    logged = [e for e in events if e["task_attempt"] == attempt and routing_event(e)]
    if len(saved) != len(logged):
        raise ValueError("Missing or extra committed routing events")
    for expected, actual in zip(saved, logged):
        if expected != actual:
            changed = sorted(k for k in expected.keys() | actual.keys()
                             if k not in expected or k not in actual or expected[k] != actual[k])
            raise ValueError(f"Committed routing event {expected['event']} differs in {changed}")
    stages = [s for s in record["stages"] if s.get("gate_decision")]
    decisions = [e for e in saved if e["event"] == "router_decision"]
    calls = {c["call_id"]: c for c in record["calls"] if is_scheduler(c)}
    if len(stages) != len(decisions) or len(stages) != sum(e["event"] == "gate_result" for e in saved):
        raise ValueError("Missing or extra committed gate or routing decision")
    for stage, decision in zip(stages, decisions):
        expected = dict(
            stage_index=stage["stage_index"], stage=stage["stage_name"], source_agent=stage["agent_name"],
            classifier=stage["distilbert_score"], score=stage["gate_score"], threshold=stage["gate_threshold"],
            classifier_elapsed_s=stage["gate_distilbert_latency_sec"], gate_elapsed_s=stage["gate_latency_sec"],
            gate_decision=stage["gate_decision"], call_id=stage["router_call_id"], action=stage["las_action"] or None,
        )
        if any(decision.get(k) != v for k, v in expected.items()) or bool(decision["call_id"]) != stage["las_called"]:
            raise ValueError("Committed gate differs from stage")
        if stage["las_called"]:
            call = calls.pop(decision["call_id"], {})
            if (call.get("stage_index"), call.get("source_stage"), call.get("source_agent")) != (
                decision["stage_index"], decision["stage"], decision["source_agent"]
            ):
                raise ValueError("Missing or mismatched committed scheduler call")
    if calls:
        raise ValueError("Unmatched committed scheduler call")


def physical(events, deployments):
    """Join calls and reservations even if no task was committed. Do not count wrapper spans."""
    calls, pending, sends, actors, gates = {}, {}, [], {}, {}
    starts, executions, completed = {}, defaultdict(list), set()
    seen, ordinal = set(), defaultdict(list)
    gate_events, scheduler_nodes, scheduled = {}, {}, {}
    attempt = None
    for e in journals.delivery_events(events):
        kind = e["event"]
        if kind == "task_started":
            attempt = e["task_attempt"]
        if kind in ("gate_result", "router_decision", "reused_call", "llm_call_started", "llm_call"):
            if not attempt or e["task_attempt"] != attempt:
                raise ValueError("Foreign routing or call attempt")
        if kind == "span_started" and e["name"] == "router_decision":
            parent = e["parent_span_id"]
            gate = gates.get(parent)
            if (not gate or gate["task_attempt_id"] != e["task_attempt"]
                    or gate["decision"] != "passed_threshold_call_las" or e["span_id"] in scheduler_nodes):
                raise ValueError("Scheduler node without matching gate")
            scheduler_nodes[e["span_id"]] = parent
        if kind in ("llm_call_started", "llm_call", "reused_call"):
            reuse = kind == "reused_call"
            cid = e["call_id"]
            call = calls.get(cid) if reuse else e["call"]
            if (not call or call["call_id"] != cid
                    or call["task_attempt_id"] != (e["original_attempt"] if reuse else attempt)
                    or reuse and (cid not in completed or e["original_attempt"] == attempt)):
                raise ValueError("Invalid call attempt or reuse")
            node = e["span_id"] if reuse else call["execution_id"]
            parent = scheduler_nodes.get(node)
            if is_scheduler(call) != bool(parent):
                raise ValueError("Unmatched scheduler execution")
            if parent:
                if gates[parent]["task_attempt_id"] != attempt:
                    raise ValueError("Foreign scheduler execution")
                if kind == "llm_call":
                    if scheduled.get(parent) != cid:
                        raise ValueError("Mismatched scheduler completion")
                elif parent in scheduled:
                    raise ValueError("Duplicate scheduler execution for gate")
                else:
                    scheduled[parent] = cid
        if kind in ("llm_call_started", "llm_call"):
            c = e["call"]
            calls[c["call_id"]] = c
            if kind == "llm_call_started":
                if c["execution_id"] in actors or c["call_id"] in completed:
                    raise ValueError("Duplicate execution or reopened call")
                starts.setdefault(c["call_id"], c["started_utc"])
                executions[c["call_id"]].append(c["execution_id"])
                actors[c["execution_id"]] = dict(
                    execution_id=c["execution_id"],
                    task_attempt_id=e["task_attempt"],
                    role=c["stage_name"],
                    agent_id=c["agent_name"],
                    role_class=c["role_class"],
                    slot_id=c["slot_id"],
                    phase=c["attribution"],
                    order=e["event_index"],
                    start=c["started_utc"],
                    outcome="interrupted",
                    end=None,
                    elapsed_s=None,
                    call_id=c["call_id"],
                    repair_of=c.get("repair_of"),
                    execution_attempt=len(executions[c["call_id"]]),
                    output_attempt=c["output_attempt"],
                    configured_model=c["configured_model"],
                    planned_model=c["planned_model"],
                    assigned_model=c["assigned_model"],
                    round={"debate_initial": 1, "debate_final": 2}.get(c["stage_name"]),
                )
            else:
                if "response" in c:
                    completed.add(c["call_id"])
                actors[c["execution_id"]].update(
                    end=c["finished_utc"],
                    elapsed_s=c["wall_sec"],
                    outcome="ok" if c["ok"] else c.get("failure_category"),
                    parent=e.get("span_id"),
                )
        elif kind == "span_finished" and e["kind"] == "node" and e["span_id"] in actors:
            actors[e["span_id"]].update(
                parent=e["parent_span_id"],
                start=e["started_at"],
                end=e["finished_at"],
                elapsed_s=e["inclusive_seconds"],
            )
        elif kind == "gate_result":
            check_gate(e)
            if e["span_id"] in gates:
                raise ValueError("Duplicate gate result")
            gate_events[e["span_id"]] = e
            gates[e["span_id"]] = dict(
                kind="classifier",
                task_attempt_id=e["task_attempt"],
                agent_id=e["source_agent"],
                work_id=f"{e['task_attempt']}/gate/{e['span_id']}",
                phase=e["stage"],
                started_at=e["started_at"],
                ended_at=e["ended_at"],
                decision=e["gate_decision"],
                action=None,
                classifier_score=e["classifier"],
                score=e["score"],
                threshold=e["threshold"],
                elapsed_s=e["classifier_elapsed_s"],
                routing_s=e["gate_elapsed_s"],
                preview_clipped=None,
            )
        elif kind == "router_decision":
            sid = e["span_id"]
            gate = gates.get(sid)
            fields = ("task_attempt", "stage_index", "stage", "source_agent", "gate_decision",
                      "classifier_elapsed_s", "gate_elapsed_s", "classifier", "score", "threshold")
            if (not gate or "scheduler_call_id" in gate
                    or any(e.get(k) != gate_events[sid][k] for k in fields)):
                raise ValueError("Duplicate or inconsistent routing decision")
            if gate["decision"] == "passed_threshold_call_las":
                if scheduled.get(sid) != e["call_id"] or e["call_id"] not in completed:
                    raise ValueError("Missing or mismatched scheduler call")
            elif e["call_id"] is not None or e["action"] is not None:
                raise ValueError("Skipped gate has scheduler activity")
            gate.update(action=e["action"], scheduler_call_id=e["call_id"], preview_clipped=e["preview_clipped"])
        elif kind == "span_finished" and e["name"] == "router.forward" and e["status"] == "ok":
            if "scheduler_call_id" not in gates.get(e["span_id"], {}):
                raise ValueError("Completed routing span without decision")
        elif kind == "work_reserved":
            key, cid = e["work_id"], e["call_id"]
            prior = ordinal[cid]
            if (
                key in seen
                or cid not in calls
                or e["attempt_id"] != key
                or e["operation_id"] != cid
                or e["task_attempt"] != calls[cid]["task_attempt_id"]
                or e["ordinal"] != len(prior) + 1
                or len(prior) >= 3
                or e["predecessor"] != (prior[-1] if prior else None)
                or e["requested_model"] != calls[cid]["assigned_model"]
                or e["cap_flags"]
            ):
                raise ValueError("Duplicate, orphaned or invalid reservation")
            pending[key] = (cid, calls[cid]["execution_id"])
            prior.append(key)
            seen.add(key)
        elif kind == "http_result":
            link = pending.pop(e["work_id"], None)
            if not link or link[0] != e["call_id"]:
                raise ValueError("Orphaned or duplicate work")
            cid, execution = link
            c = calls[cid]
            if e.get("delivery_unknown"):
                pending[e["work_id"]] = link
            fields = (
                "call_id",
                "operation_id",
                "attempt_id",
                "work_id",
                "ordinal",
                "owner",
                "predecessor",
                "requested_model",
                "served_model",
                "status",
                "error_class",
                "finish_reason",
                "fallback_of",
                "retry_wait_s",
                "started_at",
                "ended_at",
                "timeout_s",
                "wire_sha256",
                "cap_flags",
                "parameters",
                "prompt_clipped",
                "delivery_unknown",
                "reconciled",
                "evidence_sha256",
                "remaining",
                "input_sha256",
                "status_code",
                "channel",
                "truncated",
                "late",
                "start_monotonic",
                "retryable",
            )
            info = deployments.get(e["requested_model"], {})
            sends.append(
                dict(
                    {k: e.get(k) for k in fields},
                    **counters(e),
                    task_attempt_id=e["task_attempt"],
                    execution_id=execution,
                    kind="chat",
                    agent_id=c["agent_name"],
                    role=c["stage_name"],
                    role_class=c["role_class"],
                    slot_id=c["slot_id"],
                    repair_of=c.get("repair_of"),
                    deployment_id=c["deployment_id"],
                    revision=info.get("revision"),
                    billing=None,
                    elapsed_s=e["send_seconds"],
                )
            )
    for row in sends:
        cid = row["call_id"]
        c = calls[cid]
        row.update(
            logical_start=starts[cid],
            logical_end=c.get("finished_utc"),
            logical_elapsed_s=c.get("wall_sec") if len(executions[cid]) == 1 else None,
            recovered=row["ordinal"] > 1 and row["status"] == "ok",
            exhausted=row["retryable"] and row["ordinal"] == 3,
        )
    return sends, list(actors.values()), list(gates.values()), list(pending)


def check_committed_work(record, sends, pending):
    """Reconcile identities and outcomes, including work done before a restart."""
    by_call = defaultdict(list)
    for send in sends:
        by_call[send["call_id"]].append(send)
    seen = set()
    for call in record["calls"]:
        cid = call["call_id"]
        actual = by_call[cid]
        current = [a["attributes"] for a in call["http_attempts"]]
        expected = call.get("prior_work", []) + current
        if (cid in seen or pending or not actual or len(actual) != len(expected)
                or len(current) != (call["attempts"] or 0)
                or any(call[k] != actual[-1][k] for k in ("slot_id", "role_class", "deployment_id"))
                # A resumed call with an exhausted budget can terminate using only prior work.
                or (current and any(call[k] != actual[-1][k] for k in ("execution_id", "task_attempt_id")))
                or call["assigned_model"] != actual[-1]["requested_model"]
                or call.get("repair_of") != actual[-1]["repair_of"]
                or (actual[-1]["status"] == "ok") != call["ok"]):
            raise ValueError("Committed call missing or inconsistent physical evidence")
        seen.add(cid)
        for saved, observed in zip(expected, actual):
            fields = ("work_id", "attempt_id", "call_id", "operation_id", "ordinal", "predecessor",
                      "wire_sha256", "status", "error_class", "served_model", "finish_reason", "status_code",
                      "retry_wait_s", "remaining", "prompt_clipped", "parameters")
            if (any(saved.get(k) != observed[k] for k in fields)
                    or saved.get("send_seconds") != observed["elapsed_s"]
                    or any(observed[k] != v for k, v in counters(saved).items())):
                raise ValueError("Committed transport history differs from event journal")
    if set(by_call) != seen:
        raise ValueError("Unmatched physical work in committed task")


def mark_repairs(work, attempts):
    """A corrected public format succeeds independently of the private grade."""
    accepted = {a["producer_call_id"] for a in attempts
                if not a["execution_error"] and not a["output_format_error"]}
    if attempts:
        for group in attempts[-1]["votes"].values():
            accepted.update(v["call_id"] for v in group if v["label"] is not None and not v["error"])
    parents = {w["call_id"]: w["repair_of"] for w in work}
    for w in work:
        parent = w["repair_of"]
        root, ordinal = w["call_id"], 1
        while parent:
            if parent not in parents or ordinal >= 3:
                raise ValueError("Unmatched or excessive format recovery")
            root, ordinal = parent, ordinal + 1
            parent = parents[parent]
        w.update(format_operation_id=root if ordinal > 1 else None, format_ordinal=ordinal,
                 format_remaining=3 - ordinal if ordinal > 1 else None,
                 format_owner=w["agent_id"] if ordinal > 1 else None,
                 format_recovered=ordinal > 1 and w["status"] == "ok" and w["call_id"] in accepted)


def recovery_counts(work):
    # A repair may itself need a transport retry. These have distinct owners.
    return dict(
        transport_retried=len({w["call_id"] for w in work if w["ordinal"] > 1}),
        transport_recovered=len({w["call_id"] for w in work if w["recovered"]}),
        format_retried=len({w["format_operation_id"] for w in work if w["repair_of"]}),
        format_recovered=len({w["format_operation_id"] for w in work if w["format_recovered"]}),
    )


def recovery_metrics(counts):
    retried = counts["transport_retried"] + counts["format_retried"]
    recovered = counts["transport_recovered"] + counts["format_recovered"]
    return dict(**counts, retried_operations=retried, recovered=recovered,
                retry_recovery_rate=recovered / retried if retried else None)


def work_summary(work):
    return dict(
        **totals(work),
        logical_calls=len({w["call_id"] for w in work}),
        sends=len(work),
        failed=sum(w["status"] != "ok" for w in work),
        successful=sum(w["status"] == "ok" for w in work),
        retries=sum(w["ordinal"] > 1 or bool(w["repair_of"]) for w in work),
        **recovery_metrics(recovery_counts(work)),
        exhausted=sum(w["exhausted"] for w in work),
        fallback=sum(bool(w["fallback_of"]) for w in work),
        abandoned=sum(bool(w.get("abandoned")) for w in work),
        affected_tasks=len({w["task_key"] for w in work if w["ordinal"] > 1 or w["repair_of"]}),
    )


def quality(rows):
    admitted = [r for r in rows if r["admitted"]]
    submitted = [r for r in admitted if r["submitted"]]
    valid = [r for r in submitted if r["valid"]]
    failed = sum(r["status"] == "failed" for r in submitted)
    timed_out = sum(r["status"] == "timeout" for r in submitted)
    invalid = sum(r["grade_status"] == "graded" and r["valid"] is False for r in submitted)
    recoveries = {k: sum(r.get(k, 0) for r in submitted) for k in recovery_counts([])}
    unresolved = sum(r["score"] is None for r in admitted)
    binary = all(r["metric"] != "all_task_f1" for r in rows)
    if len({r["metric"] for r in rows}) > 1:
        raise ValueError("Cannot pool metrics")
    complete = bool(admitted) and not unresolved
    secondary = {}
    if not binary:
        secondary["answered_f1"] = sum(r["score"] for r in valid) / len(valid) if valid and complete else None
        secondary["exact_match"] = sum(r["exact_match"] for r in admitted) / len(admitted) if complete else None
    if rows and rows[0]["metric"] == "plus_pass_at_1":
        secondary["base_pass_at_1"] = sum(r["base_pass"] for r in admitted) / len(admitted) if complete else None
    return dict(
        **secondary,
        planned=len(rows),
        blocked=sum(r["status"] == "blocked" for r in rows),
        admitted=len(admitted),
        submitted=len(submitted),
        valid=len(valid),
        invalid=invalid,
        failed=failed,
        timed_out=timed_out,
        failure_rate=(failed + timed_out) / len(submitted) if submitted else None,
        invalid_output_rate=invalid / len(submitted) if submitted else None,
        **recovery_metrics(recoveries),
        unresolved=unresolved,
        provisional_numerator=sum(r["score"] for r in admitted if r["score"] is not None),
        graded=sum(r["grade_status"] == "graded" for r in submitted),
        paired=sum(r["paired"] for r in rows),
        score=sum(r["score"] for r in admitted) / len(admitted) if complete else None,
        completion=len(valid) / len(submitted) if submitted and not unresolved else None,
        conditional_accuracy=sum(r["score"] for r in valid) / len(valid)
        if valid and binary and not unresolved
        else None,
        early_accepts=sum(r["early_exit"] for r in submitted),
        incorrect_early_accepts=sum(r["early_exit"] and r["score"] == 0 for r in submitted),
        latency=measure([r["elapsed_s"] for r in submitted], "seconds"),
    )


def replay_grades(report, config, terminals, source_hash, signature, release_hash, originals):
    """Check the saved prediction set before allowing replay to supersede original grades."""
    settings = config["settings"]
    dataset = settings["dataset"]
    metric = settings["matched"]["rule"]["primary_metric"]
    selected = {item["task_id"]: item for item in config["selected_items"]}
    expected_keys = set(selected if dataset in SELECTED_GRADES else terminals)
    version = report.get("code_sha256")
    if not release_hash or not isinstance(version, str) or not re.fullmatch("[a-f0-9]{64}", version):
        raise ValueError("Missing release or invalid replay scorer version")
    expected = dict(dataset=dataset, release_hash=release_hash, source_sha256=source_hash,
                    grader_method=settings.get("math_grader", dataset), selected=len(selected),
                    submitted=len(terminals), graded=len(expected_keys))
    # Older reports had only the journal digest and native release. New reports
    # also bind each score to the exact attempt and the replay's own code version.
    bound = "release_hash" in settings or "signature" in report
    if bound:
        expected.update(run_id=config["run_id"], signature=signature, metric=metric)
    check_grade_binding(report, expected)
    if settings.get("choice_policy") or "choice_policy" in report:
        check_grade_binding(report, dict(choice_policy=choice_policy.POLICY,
                                         original_choice_policy=settings.get("choice_policy")))
    if settings.get("math_code_policy") or "math_code_policy" in report:
        check_grade_binding(report, dict(math_code_policy=math_code_policy.VERSION,
                                         original_math_code_policy=settings.get("math_code_policy")))
    diagnostic = any(entry["requires_fresh_inference"] or entry.get("retry_path_changed")
                     or entry.get("missing_evidence") for entry in report["grades"])
    if (report.get("diagnostic_only", False) is not diagnostic
            or diagnostic and report["metrics"]["complete_score"] is not None):
        raise ValueError("Inconsistent replay eligibility")
    grades = {}
    for entry in report["grades"]:
        item = entry["item"]
        key = item["task_id"]
        if (type(key) not in (str, int) or key not in expected_keys or item != selected[key]
                or entry["submitted"] is not (key in terminals)):
            raise ValueError("Foreign or duplicate replay key")
        expected_keys.remove(key)
        if not entry["submitted"]:
            continue
        if bound:
            check_grade_binding(entry, grade_binding(terminals[key], release_hash, metric, version))
            prior = originals.get(key)
            changed = entry["grade"] != prior["score"] if prior else None
            check_grade_binding(entry, {"grade_changed": changed})
        if report.get("choice_policy"):
            check_grade_binding(entry, dict(choice_policy=report["choice_policy"]))
        if report.get("math_code_policy"):
            check_grade_binding(entry, {k: report[k] for k in ("math_code_policy", "grader_version", "sandbox")})
        retry = entry.get("retry_path_changed", entry["requires_fresh_inference"])
        gate = entry.get("gate_path_changed", False)
        missing = entry.get("missing_evidence", False)
        if "retry_path_changed" in entry and (
            entry["requires_fresh_inference"] is not (gate or entry["additional_send_required"]
                                                        or bool(report.get("math_code_policy") and retry))
            or retry is not (entry["additional_send_required"] or entry["suppressed_repair"])
            or (gate or retry or missing) != (entry["grade"].get("evaluation_status") == "incompatible_history")
        ):
            raise ValueError("Inconsistent replay eligibility")
        grades[key] = dict(score=entry["grade"], scorer_version=version,
                           choice_policy=entry.get("choice_policy"), retry_path_changed=retry,
                           math_code_policy=entry.get("math_code_policy"),
                           grader_version=entry.get("grader_version"),
                           gate_path_changed=gate, missing_evidence=missing,
                           suppressed_repair=entry.get("suppressed_repair", False),
                           public_decision_changed=entry.get("public_decision_changed", False),
                           requires_fresh_inference=entry["requires_fresh_inference"],
                           scoring_seconds=entry.get("grading_elapsed_s"),
                           diagnostic=retry or gate or missing)
    if expected_keys:
        raise ValueError("Missing replay key")
    return grades


def reconstruct(path, cell, rates=None, allocations=None, *, preflight_release=None):
    """Return one row for every planned key, including blocked and interrupted keys."""
    source = path / "experiment.tasks.jsonl"
    config_file = path / "run_config.json"
    config = json.loads(config_file.read_text()) if config_file.is_file() else {}
    settings = config.get("settings", {})
    profile = settings.get("matched", {})
    release_hash = settings.get("release_hash", preflight_release)
    if config and (settings["dataset"] != dataset_name(cell["track"])
                   or preflight_release is not None and release_hash != preflight_release):
        raise ValueError("Dataset or release differs from campaign")
    if config and any(profile.get(k) != v for k, v in cell.items()):
        raise ValueError("Cell configuration differs from campaign")
    checkpoint = settings.get("checkpoint", {})
    if config and cell.get("gate_sha256") and (
        (checkpoint.get("state_sha256") or checkpoint.get("sha256")) != cell["gate_sha256"]
        or checkpoint.get("seed") != cell.get("gate_seed")
    ):
        raise ValueError("Cell gate differs from campaign")
    if not config and source.exists() and source.stat().st_size:
        raise ValueError("Missing run metadata")
    run = config.get("run_id")
    ids = cell["ids"]
    if config and digest([i["task_id"] for i in config["selected_items"]]) != digest(ids):
        raise ValueError("Selection differs from campaign")
    events, terminals, grades = defaultdict(list), {}, {}
    event_file = path / "experiment.events.jsonl"
    if event_file.exists():
        with event_file.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    raise ValueError("Torn event journal")
                e = json.loads(line)
                if e["run_id"] != run or e["task_id"] not in ids or ids[e["evaluation_index"]] != e["task_id"]:
                    raise ValueError("Foreign event")
                e.pop("protected_response", None)
                if routing_event(e) or (e["event"] == "span_finished" and e["kind"] == "node"):
                    events[e["task_id"]].append(e)
                elif e["event"] in {
                    "task_started",
                    "llm_call_started",
                    "llm_call",
                    "work_reserved",
                    "work_reconciled",
                    "http_result",
                    "skipped_slot",
                }:
                    events[e["task_id"]].append(e)
    for record in read_rows(source):
        key = record["task_id"]
        if (
            key in terminals
            or key not in ids
            or key not in events
            or record["run_id"] != run
            or record["split"] != record["item"]["split"]
            or record["summary"]["dataset"] != settings["dataset"]
            or type(key) is not type(record["source_id"])
            or record["evaluation_index"] != ids.index(key)
            or type(record["source_id"]) is not type(ids[0])
            or record["source_id"] != key
            or record["item"] != config["selected_items"][ids.index(key)]
            or record["artifact_hash"] != digest(record["output_attempts"][-1])
            or record["summary"]["final_code"] != record["output_attempts"][-1]["prediction"]
        ):
            raise ValueError("Duplicate or changed terminal result")
        terminals[key] = record
    source_hash = sha256(source) if source.exists() else None
    signature = run_signature(settings, config["selected_items"]) if config else None
    for grade in read_rows(path / "experiment.grades.jsonl"):
        key = grade["task_id"]
        if key not in terminals or key in grades:
            raise ValueError("Stale or duplicate grade")
        validate_saved_grade(grade, terminals[key], settings, signature, source_hash, release_hash)
        grades[key] = grade
    replay = path / "experiment.replay.json"
    if replay.exists():
        report = json.loads(replay.read_text(), object_pairs_hook=unique_object)
        if not config or not source_hash:
            raise ValueError("Stale replay")
        grades.update(replay_grades(report, config, terminals, source_hash, signature, release_hash, grades))
    for index, key in enumerate(ids):
        record = terminals.get(key, {})
        logs = events[key]
        starts = [e for e in logs if e["event"] == "task_started"]
        task = starts[-1] if starts else {}
        if (
            len({x["task_attempt"] for x in starts}) != len(starts)
            or record
            and record["task_attempt"] != task.get("task_attempt")
        ):
            raise ValueError("Missing task lineage")
        if record:
            check_committed_routing(record, logs)
        sends, actors, gates, pending = physical(logs, profile.get("deployments", {}))
        if record:
            check_committed_work(record, sends, pending)
        mark_repairs(sends, record.get("output_attempts", []))
        grade = grades.get(key, {})
        outcome = grade.get("score", record.get("grade", {}))
        failure = outcome.get("execution_error")
        if any(
            a["previous_attempt_id"] != (starts[i - 1]["task_attempt"] if i else None) for i, a in enumerate(starts)
        ):
            raise ValueError("Broken task attempt linkage")
        status = (
            "blocked"
            if cell.get("blockers")
            else "unsubmitted"
            if not starts
            else "interrupted"
            if not record
            else "timeout"
            if failure == "timeout"
            else "failed"
            if failure
            else "sealed"
        )
        resolved = type(outcome.get("correct")) is bool and not grade.get("diagnostic")
        metric = cell["rule"]["primary_metric"]
        score = outcome.get("f1") if metric == "all_task_f1" else int(bool(outcome.get("correct")))
        early = record.get("summary", {}).get("final_route_action") == "early_exit"
        elapsed = record.get("summary", {}).get("sample_wall_seconds") if len(starts) == 1 else None
        pair = [
            cell["rule"]["revision"],
            cell["track"],
            key,
            cell["condition"],
            cell["seed"],
            cell["operating_point"],
        ]
        # Preserve the common pairing key across methods, but distinguish physical task records.
        task_key = digest([cell.get("method_variant"), cell.get("gate_seed"), cell.get("cohort"), pair])
        for w in sends + gates:
            w.update(
                task_key=task_key,
                run_id=run,
                condition=cell["condition"],
                track=cell["track"],
                abandoned=w["task_attempt_id"] != record.get("task_attempt"),
                cost_unit=(rates or {}).get("unit"),
                charge_id=None,
                batch_share=None,
            )
            if allocations and w["work_id"] in allocations:
                deployment, charge, share, amount = allocations.pop(w["work_id"])
                if deployment != w.get("deployment_id") or w["served_model"] != w["requested_model"]:
                    raise ValueError("Unverified shared charge identity")
                w.update(charge_id=charge, batch_share=share, cost=amount, cost_issues=[])
            else:
                w["cost"], w["cost_issues"] = valuation(w, rates)
            w["missing_cost_reason"] = missing_cost_reason(w, rates)
        for a in actors:
            a.update(task_key=task_key, run_id=run)
        active = {w["slot_id"] for w in sends if w["role_class"] == "worker"}
        served = {w["served_model"] for w in sends if w["role_class"] == "worker" and w["served_model"]}
        attempts = record.get("output_attempts", [])
        charges = [w["cost"] for w in sends + gates]
        priced = bool(record and charges) and None not in charges and not pending
        single = [w for w in sends if w["task_attempt_id"] == task.get("task_attempt")]
        spans = [(w["start_monotonic"], w["start_monotonic"] + w["elapsed_s"])
                 for w in single if w["elapsed_s"] is not None]
        selected = record.get("task_attempt")
        sample = next((s for s in record.get("spans", []) if s["name"] == "evaluation.sample"), None)
        parent = (sample["start_monotonic_ns"] / 1e9, sample["finish_monotonic_ns"] / 1e9) if sample else None
        row = dict(
            run_id=run,
            method_variant=cell.get("method_variant"),
            cohort=cell.get("cohort"),
            gate_seed=cell.get("gate_seed"),
            gate_sha256=cell.get("gate_sha256"),
            source_id=key,
            evaluation_index=index,
            task_key=task_key,
            pair_key=pair,
            task_attempt_id=selected or task.get("task_attempt"),
            previous_attempt_id=task.get("previous_attempt_id"),
            attempts=[s["task_attempt"] for s in starts],
            submitted_at=starts[0]["timestamp"] if starts else None,
            terminal_at=record.get("terminal_at"),
            elapsed_s=elapsed,
            status=status,
            **recovery_counts(sends),
            failure_class=failure,
            stopping_reason=failure or record.get("execution", {}).get("final_node"),
            early_exit=early,
            planned_slots=task.get("planned_slots"),
            active_slots=sorted(active),
            failed_calls=sum(a["outcome"] != "ok" for a in actors),
            distinct_workers=len(served),
            collaboration="debate",
            rounds=record.get("execution", {}).get("observed_rounds"),
            skipped_slots=[e["slot_id"] for e in logs if e["event"] == "skipped_slot"],
            observation_sha256=task.get("observation_sha256"),
            pending_work=pending,
            model_coverage=measure([1 if w["served_model"] is not None else None for w in sends], "sends"),
            gate_executions=len(gates),
            actor_executions=len(actors),
            votes=sum(a["phase"] == "voting" for a in actors),
            controllers=sum(a["role_class"] == "scheduler" for a in actors),
            timing=intervals(spans, parent),
            finalizers=sum(a["role"] in ("error_correction", "format_repair") for a in actors),
            active_debate_slots=record.get("execution", {}).get("participating_workers", []),
            track=cell["track"],
            condition=cell["condition"],
            metric=metric,
            paired=False,
            sensitive=key in cell["sensitivity_exclusions"],
            admitted=bool(config) and not cell.get("blockers"),
            submitted=bool(starts),
            valid=False if failure else outcome.get("valid_answer"),
            score=None if grade.get("diagnostic") else 0 if failure else score if resolved else None,
            exact_match=outcome.get("correct", False) if resolved else False if failure else None,
            base_pass=outcome.get("evalplus_base_correct") if not failure else False,
            grade_status="graded" if resolved else "method_failure" if failure else "unresolved",
            complete=bool(outcome.get("valid_answer")) if resolved or failure else None,
            extracted_answer_ref=[run, selected, "grade", "parsed_prediction"],
            retry_policy_changed=grade.get("retry_path_changed", False),
            gate_path_changed=grade.get("gate_path_changed", False),
            missing_evidence=grade.get("missing_evidence", False),
            public_decision_changed=grade.get("public_decision_changed", False),
            requires_fresh_inference=grade.get("requires_fresh_inference", False),
            suppressed_repair=grade.get("suppressed_repair", False),
            grader_version=grade.get("grader_version", settings.get("grader_version")),
            executed_sha256=outcome.get("executed_sha256"),
            original_math_code_policy=settings.get("math_code_policy"),
            math_code_policy=grade.get("math_code_policy", settings.get("math_code_policy")),
            original_choice_policy=settings.get("choice_policy"),
            choice_policy=grade.get("choice_policy", settings.get("choice_policy")),
            option_labels=attempts[-1].get("option_labels") if attempts else None,
            response_sha256=attempts[-1].get("response_sha256") if attempts else None,
            output_attempt=len(attempts),
            artifact_hash=record.get("artifact_hash"),
            parser_version=config.get("settings", {}).get("adapter_sha256"),
            reference_ref=[release_hash, key] if release_hash else None,
            assets_sha256=cell["rule"]["assets_sha256"],
            prediction_ref=[run, selected, "output_attempts"],
            retry_reason=[a["output_format_error"] for a in attempts[:-1]],
            grading_elapsed_s=grade.get("scoring_seconds"),
            scorer_version=grade.get("scorer_version"),
            components_ref=[run, selected, "grade"],
            cost=sum(charges) if priced else None,
            cost_issues=cost_issues(sends + gates),
            history_hash=digest(
                [
                    [[g["phase"], g["agent_id"], g["decision"], g["action"]] for g in gates],
                    sorted([w["role"], w["slot_id"], w["input_sha256"]] for w in sends),
                ]
            ),
        )
        yield row, sends, actors, gates


def export(root, campaign, rates_path=None):
    check_campaign(campaign)
    rates = json.loads(Path(rates_path).read_text(), object_pairs_hook=unique_object) if rates_path else None
    allocations = shared_charges(rates)
    if rates:
        numbers = [rates.get("classifier_per_second")]
        for model in rates.get("models", {}).values():
            numbers.extend(model.get(k) for k in ("per_input_token", "per_raw_output_token"))
        if any(v is not None and (type(v) not in (int, float) or not math.isfinite(v) or v < 0) for v in numbers):
            raise ValueError("Invalid local price")
    tasks, work, actors, gates, originals = [], [], [], [], {}
    for cell in campaign["cells"]:
        directory = root / "las" / cell["track"] / cell["condition"]
        release = campaign.get("tracks", {}).get(cell["track"], {}).get("release_hash")
        for row, sends, executions, nonchat in reconstruct(directory, cell, rates, allocations,
                                                         preflight_release=release):
            if campaign.get("status") in ("finished", "partial") and row["status"] in ("unsubmitted", "interrupted"):
                raise ValueError("Missing terminal task in completed campaign")
            tasks.append(row)
            work.extend(sends)
            actors.extend(executions)
            gates.extend(nonchat)
            if row["condition"] == "original":
                originals[row["track"], row["source_id"]] = row
    if allocations:
        raise ValueError("Unknown work ID in shared charge")
    if len({r["task_key"] for r in tasks}) != len(tasks) or len(tasks) != campaign["planned"]:
        raise ValueError("Duplicate or missing planned key")
    if len({w["work_id"] for w in work + gates}) != len(work) + len(gates):
        raise ValueError("Duplicate physical work")
    groups = defaultdict(list)
    # One changed or unknowable trajectory invalidates the comparison for
    # the entire cell, including siblings and rows paired to that reference.
    withheld = {r["run_id"] for r in tasks if r["math_code_policy"] and
                (r["retry_policy_changed"] or r["gate_path_changed"] or r["missing_evidence"])}
    for row in tasks:
        ref = originals.get((row["track"], row["source_id"]))
        row["paired"] = bool(
            ref
            and ref["score"] is not None
            and row["score"] is not None
            and ref["run_id"] not in withheld and row["run_id"] not in withheld
            and ref["math_code_policy"] == row["math_code_policy"]
            and ref["choice_policy"] == row["choice_policy"]
            and ref["observation_sha256"] == row["observation_sha256"]
        )
        row["history_changed"] = ref["history_hash"] != row["history_hash"] if row["paired"] else None
        row["placement_only_eligible"] = bool(
            row["paired"]
            and not row["history_changed"]
            and row["active_slots"] == ref["active_slots"]
            and row["rounds"] == ref["rounds"]
            and row["actor_executions"] == ref["actor_executions"]
        )
        groups[row["track"], row["condition"]].append(row)
    summaries = []
    for (track, condition), rows in groups.items():
        primary = quality(rows)
        eligible = [r for r in rows if not r["sensitive"]]
        sensitivity = quality(eligible)
        if not all(r["paired"] for r in eligible):
            sensitivity["score"] = None
        submitted = [r for r in rows if r["submitted"]]
        costs = [r["cost"] for r in submitted]
        complete = bool(submitted) and None not in costs
        limits = campaign.get("hidden_limits")
        constrained = None
        if (
            track.startswith("hiddenbench-")
            and limits
            and complete
            and not primary["unresolved"]
            and rates
            and limits["unit"] == rates["unit"]
            and limits["version"] == rates["version"]
            and all(r["elapsed_s"] is not None for r in submitted)
        ):
            constrained = sum(
                r["score"] == 1 and r["elapsed_s"] <= limits["seconds"] and r["cost"] <= limits["cost"]
                for r in submitted
            ) / len(submitted)
        summaries.append(
            dict(
                track=track,
                condition=condition,
                method_variant=rows[0]["method_variant"],
                cohort=rows[0]["cohort"],
                gate_seed=rows[0]["gate_seed"],
                gate_sha256=rows[0]["gate_sha256"],
                metric=rows[0]["metric"],
                **primary,
                sensitivity=sensitivity,
                constrained_accuracy=constrained,
                cost=measure(costs, (rates or {}).get("unit")),
                cost_issues=dict(sum((Counter(r["cost_issues"]) for r in rows), Counter())),
                mean_cost=sum(costs) / len(costs) if complete else None,
            )
        )
    report = dict(
        experiment_id=campaign["experiment_id"],
        cohort=campaign.get("cohort"),
        method_variant=campaign.get("method_variant"),
        seed=campaign.get("seed"),
        gate_seed=campaign.get("gate_seed"),
        cells=summaries,
        chat=work_summary(work),
        classifier=measure([g["elapsed_s"] for g in gates], "seconds"),
        cost=measure([w["cost"] for w in work + gates], rates.get("unit") if rates else None),
        cost_issues=cost_issues(work + gates),
        logical_latency=measure(list({w["call_id"]: w["logical_elapsed_s"] for w in work}.values()), "seconds"),
        actor_latency=measure([a["elapsed_s"] for a in actors], "seconds"),
        pending_work=sum(len(t["pending_work"]) for t in tasks),
        rate_version=rates.get("version") if rates else None,
        cost_unit=rates.get("unit") if rates else None,
        rate_hash=digest(rates) if rates else None,
        latency_comparable=False,
        gpu_seconds=None,
    )
    if report["pending_work"] or not rates or any(r["status"] == "interrupted" for r in tasks):
        report["cost"].update(total=None, reason="incomplete valuation or unresolved work")
    if report["pending_work"]:
        for key in TOKENS:
            report["chat"][key].update(total=None, reason="unresolved reservations")
    directory = root / "analysis"
    directory.mkdir(mode=0o700, exist_ok=True)

    def save_rows(name, rows):
        def write(path):
            with path.open("wb") as stream:
                for row in rows:
                    stream.write(journals.json_line(row))

        atomic_write(directory / name, write)

    def rollups():
        for field in (
            "call_id",
            "execution_id",
            "agent_id",
            "served_model",
            "requested_model",
            "task_key",
            "track",
            "condition",
            "run_id",
        ):
            by_key = defaultdict(list)
            for w in work:
                by_key[w[field]].append(w)
            for name, subset in by_key.items():
                yield dict(
                    grain=field,
                    key=name,
                    cost=measure([w["cost"] for w in subset], report["cost_unit"]),
                    cost_issues=cost_issues(subset),
                    **work_summary(subset),
                )

    def table(path):
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=list(dict.fromkeys(k for s in summaries for k, v in s.items() if not isinstance(v, dict))),
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(summaries)

    save_rows("tasks.jsonl", tasks)
    save_rows("actors.jsonl", actors)
    save_rows("requests.jsonl", work)
    save_rows("classifier.jsonl", gates)
    save_rows("rollups.jsonl", rollups())
    atomic_write(directory / "summary.csv", table)
    write_json(directory / "summary.json", report)
