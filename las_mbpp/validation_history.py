"""Compare public validation paths without a model, reference key or journal writes."""

from copy import deepcopy
from hashlib import sha256

from las_mbpp import choice_policy, scoring


def review_decision(task, raw, ordinal, retry_scheduled, *, ballot=False, limit=3):
    """Compare effective next sends, including exhausted attempts and old stops."""
    if not isinstance(raw, str) or type(ordinal) is not int or not 1 <= ordinal <= limit:
        raise ValueError("Missing response or invalid validation ordinal")
    if type(retry_scheduled) is not bool:
        raise ValueError("Missing historical retry decision")
    if ballot:
        label, conflict = scoring.ballot_result(raw, task["options"])
        reason = scoring.CHOICE_CONFLICT if conflict else None if label else "invalid_ballot"
        prediction = label
    else:
        prediction, reason = scoring.public_check(task, raw)
    retry = ordinal < limit and reason is not None and reason != scoring.CHOICE_CONFLICT
    return dict(retry_now=retry, retry_path_changed=retry != retry_scheduled,
                prediction=prediction, reason=reason)


def inspect_history(task, record, *, limit=3):
    """Reparse reachable calls. Keep the sealed vote set and original decisions intact."""
    attempts = record["output_attempts"]
    votes = deepcopy(attempts[-1]["votes"])
    flags = dict(retry_path_changed=False, gate_path_changed=False, public_decision_changed=False,
                 missing_evidence=False, requires_fresh_inference=False,
                 additional_send_required=False, suppressed_repair=False)
    if not task.get("matched"):
        return flags, votes
    source = record.get("calls", [])
    calls = {c["call_id"]: c for c in source}
    if len(calls) != len(source):
        raise ValueError("Duplicate validation call")
    choice = task["dataset"] in choice_policy.TRACKS
    public = {k: task[k] for k in ("dataset", "matched", "options", "function_name", "evalplus", "days")
              if k in task}

    def raw_call(identifier, item):
        call = calls.get(identifier)
        if not call or not isinstance(call.get("response"), str) or "finish_reason" not in call:
            flags["missing_evidence"] = True
            return None
        raw = call["response"]
        actual = sha256(raw.encode()).hexdigest()
        if any(data.get("response_sha256", actual) != actual for data in (item, call)):
            raise ValueError("Validation response digest mismatch")
        return call

    def compare(raw, ordinal, old_retry, old_prediction, old_reason, *, ballot=False):
        decision = review_decision(public, raw, ordinal, old_retry, ballot=ballot, limit=limit)
        flags["public_decision_changed"] |= (old_prediction != decision["prediction"]
                                             or old_reason != decision["reason"])
        if decision["retry_path_changed"]:
            flags["retry_path_changed"] = True
            flags["additional_send_required" if decision["retry_now"] else "suppressed_repair"] = True
        return decision

    for attempt in attempts:
        if choice and "option_labels" in attempt and attempt["option_labels"] != list(task["options"]):
            raise ValueError("Changed ordered legal options")
        if attempt["execution_error"]:
            break
        call = raw_call(attempt.get("producer_call_id"), attempt)
        if call is None:
            break
        if choice and attempt is attempts[-1] and record.get("raw_response") != call["response"]:
            if "raw_response" in record:
                raise ValueError("Sealed response differs from the selected call")
            flags["missing_evidence"] = True
        if task.get("vote_mode") == "strict":
            break
        if call["finish_reason"] in ("length", "max_tokens", "max_output_tokens"):
            flags["missing_evidence"] = True
            break
        decision = compare(call["response"], attempt["index"], attempt["retry_scheduled"],
                           attempt["prediction"], attempt["output_format_error"])
        if not decision["retry_now"]:
            break

    for phase, group in votes.items():
        for vote in group:
            history = vote.get("attempts")
            if not history:
                flags["missing_evidence"] = True
                continue
            for ordinal, item in enumerate(history, 1):
                call = raw_call(item["call_id"], item)
                if call is None:
                    break
                if (item["ordinal"] != ordinal or call["stage_name"] != f"vote_{phase}"
                        or call["agent_name"] != f"debate_agent_{vote['agent']}"):
                    raise ValueError("Invalid ballot history")
                if not call["ok"] or call["finish_reason"] in ("length", "max_tokens", "max_output_tokens"):
                    vote["label"] = None
                    break
                # Older ballots stored each actual successor instead of a Boolean.
                old_retry = item.get("retry_scheduled", ordinal < len(history))
                if old_retry != (ordinal < len(history)):
                    flags["missing_evidence"] = True
                    break
                reason = scoring.CHOICE_CONFLICT if item.get("conflicting_choices") else item["retry_reason"]
                decision = compare(call["response"], ordinal, old_retry, item["label"], reason, ballot=True)
                if not decision["retry_now"]:
                    vote["label"] = decision["prediction"]
                    break

    for call in calls.values():
        if call.get("failure_category") == "malformed_response" and call["http_attempts"]:
            last = call["http_attempts"][-1]["attributes"]
            if (last.get("remaining", 0) > 0 and not last.get("late") and not last.get("prompt_clipped")
                    and not last.get("truncated") and last.get("finish_reason") != "content_filter"):
                flags.update(retry_path_changed=True, additional_send_required=True)

    # A change to a validator seen by the gate or scheduler may change the route
    # even when the submitting operation would not send another request.
    stages = record.get("stages", [])
    if not any(stage.get("gate_decision") for stage in stages):
        flags["missing_evidence"] = True
    for stage in stages:
        if not stage.get("gate_decision") or stage["stage_name"] == "consensus":
            continue
        call = raw_call(stage.get("workflow_call_id"), {})
        if call is None:
            continue
        name = "debate" if stage["stage_name"].startswith("debate") else stage["stage_name"]
        check = scoring.stage_check(public, call["response"], name)
        if check["code"] != stage["output_code"] or check["passed_all"] != stage["is_correct"]:
            flags["gate_path_changed"] = True
    flags["requires_fresh_inference"] = flags["gate_path_changed"] or flags["additional_send_required"]
    return flags, votes
