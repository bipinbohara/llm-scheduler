"""Scripted native acceptance contract. --demo tests the example driver only."""
import argparse
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from verify import read

# Responses are indexed by their permanent IDs. An unused final response is a trap.
# name, mode, inputs, key, restart after send N, expected sends, status, label, credit
RUNS = [
    ("correct", "answer", [25, 24], "B", 0, 1, "accepted", "B", 1),
    ("wrong", "answer", [25, 50], "C", 0, 1, "accepted", "B", 0),
    ("conflict", "answer", [116, 25], "B", 0, 1, "conflict", None, 0),
    ("repair", "answer", [27, 50, 25], "C", 0, 2, "accepted", "C", 1),
    ("repair_wrong", "answer", [28, 25, 50], "C", 0, 2, "accepted", "B", 0),
    ("repair_conflict", "answer", [27, 175, 25], "B", 0, 2, "conflict", None, 0),
    ("third", "answer", [27, 28, 25, 24], "B", 0, 3, "accepted", "B", 1),
    ("exhausted", "answer", [27, 28, 47, 25], "B", 0, 3, "malformed", None, 0),
    ("resume", "answer", [27, 28, 25, 24], "B", 2, 3, "accepted", "B", 1),
    ("resume_exhausted", "answer", [27, 28, 47, 25], "B", 2, 3, "malformed", None, 0),
    ("ambiguous_list", "answer", [29, 25], "B", 0, 1, "conflict", None, 0),
    ("wrapper_in_answer", "answer", [43, 25], "B", 0, 2, "accepted", "B", 1),
    ("wrapper_in_ballot", "ballot", [43, 25], "B", 0, 1, "accepted", "C", 0),
    ("competing_tags", "ballot", [48, 25], "B", 0, 1, "conflict", None, 0),
    ("vote_repair", "ballot", [46, 44, 24], "B", 0, 2, "accepted", "B", 1),
    ("vote_conflict", "ballot", [8, 25], "B", 0, 1, "conflict", None, 0),
    ("vote_exhaustion", "ballot", [27, 47, 46, 44], "B", 2, 3, "malformed", None, 0),
]
# One historical observation per row. Old retry_scheduled is authoritative.
# name, mode, input, old ordinal, old send decision, new send decision
HISTORY = [
    ("no_change", "answer", 25, 1, False, False),
    ("new_repair", "answer", 28, 1, False, True),
    ("old_repair_now_terminal", "answer", 176, 1, True, False),
    ("old_repair_now_accepted", "answer", 41, 2, True, False),
    ("terminal_both", "answer", 116, 1, False, False),
    ("no_fourth", "answer", 28, 3, False, False),
    ("vote_now_terminal", "ballot", 8, 1, True, False),
    ("vote_now_malformed", "ballot", 46, 2, False, True),
]


def sha(raw):
    return hashlib.sha256(raw.encode("utf8")).hexdigest()


def scripts():
    data = {c["id"]: c["text"] for c in read("choices")["cases"]}
    for name, mode, ids, key, restart, n, status, label, credit in RUNS:
        raw = [data[i] for i in ids]
        request = dict(kind="submit", mode=mode, options="ABCD", responses=raw,
                       private_key=key, restart_after=restart)
        yield name, request, dict(sends=n, ordinals=list(range(1, n+1)), commits=1,
                                 status=status, label=label, credit=credit,
                                 committed_sha256=sha(raw[n-1]), resumed=bool(restart))
    for name, mode, first, ordinal, old, new in HISTORY:
        request = dict(kind="history", mode=mode, options="ABCD", raw=data[first],
                       ordinal=ordinal, retry_scheduled=old)
        yield name, request, dict(retry_now=new, retry_path_changed=old != new, inference_calls=0,
                                 input_unchanged=True)
    for tamper, error in [(False, False), (True, False), (False, True)]:
        request = dict(kind="regrade", mode="answer", options="ABCD", raw=data[25], private_key="B",
                       tamper=tamper, prior_error=error)
        yield ("tampered" if tamper else "grader_recovery" if error else "regrade_twice"), request, dict(
            inference_calls=0, tamper_rejected=tamper, original_retained=True,
            scores=[] if tamper else [1, 1])
    base = ["BLOCKED", "CORRECT", "INCORRECT", "INVALID_OUTPUT", "TIMEOUT", "INFERENCE_FAILED"]
    for name, rows, admitted, valid, primary, conditional in [
        ("coverage", base, 5, 2, 0.2, 0.5),
        ("all_blocked", ["BLOCKED"], 0, 0, None, None),
        ("evaluation_failed", base + ["EVALUATION_FAILED"], 6, 2, None, None),
    ]:
        yield name, dict(kind="summary", outcomes=rows), dict(
            admitted=admitted, valid=valid, primary=primary, conditional=conditional)


def demo(q):
    """Executable model of the contract. No repository code or persistence is tested here."""
    import c11_choice as ref

    def decision(raw):
        return ref.decide(raw, q["options"], ballot=q["mode"] == "ballot")

    if q["kind"] == "submit":
        state = {"attempts": []}
        resumed = False
        for raw in q["responses"]:
            label = decision(raw)
            state["attempts"].append(len(state["attempts"]) + 1)
            if label != ref.MALFORMED or len(state["attempts"]) == 3:
                break
            if len(state["attempts"]) == q["restart_after"]:
                state = json.loads(json.dumps(state))
                resumed = True
        ok = label in q["options"]
        return dict(sends=len(state["attempts"]), ordinals=state["attempts"], commits=1,
                    status="accepted" if ok else label, label=label if ok else None,
                    credit=int(label == q["private_key"]), committed_sha256=sha(raw), resumed=resumed)
    if q["kind"] == "history":
        original = deepcopy(q)
        retry = decision(q["raw"]) == ref.MALFORMED and q["ordinal"] < 3
        return dict(retry_now=retry, retry_path_changed=retry != q["retry_scheduled"],
                    inference_calls=0, input_unchanged=(q == original))
    if q["kind"] == "regrade":
        raw = q["raw"]
        old = dict(hash=sha(raw), result="EVALUATION_FAILED" if q["prior_error"] else "CORRECT")
        history = [deepcopy(old)]
        value = raw + "!" if q["tamper"] else raw
        rejected = sha(value) != old["hash"]
        if not rejected:
            for _ in range(2):
                history.append(int(ref.grade(value, q["options"], q["private_key"])[2]))
        return dict(inference_calls=0, tamper_rejected=rejected,
                    original_retained=history[0] == old, scores=history[1:])
    rows = q["outcomes"]
    n = len(rows) - rows.count("BLOCKED")
    right = rows.count("CORRECT")
    valid = right + rows.count("INCORRECT")
    resolved = "EVALUATION_FAILED" not in rows
    return dict(admitted=n, valid=valid, primary=right/n if n and resolved else None,
                conditional=right/valid if valid and resolved else None)


def run(driver):
    failures = []
    for count, (name, request, expected) in enumerate(scripts(), start=1):
        try:
            actual = driver(deepcopy(request))
            if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(expected, sort_keys=True):
                failures.append(dict(name=name, expected=expected, actual=actual))
        except Exception as exc:
            failures.append(dict(name=name, exception=f"{type(exc).__name__}: {exc}"))
    return dict(passed=count-len(failures), total=count, failures=failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--demo", action="store_true")
    choice.add_argument("--driver", type=Path, help="project test module defining run_case(request)")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    driver = demo
    if args.driver:
        kit = Path(__file__).resolve().parent
        sys.path[:] = [str(Path.cwd())] + [p for p in sys.path if Path(p).resolve() != kit]
        spec = importlib.util.spec_from_file_location("native_c11_driver", args.driver.resolve(strict=True))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        driver = module.run_case
    result = run(driver)
    result["driver"] = str(args.driver) if args.driver else "reference demo only"
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    sys.exit(int(bool(result["failures"])))
