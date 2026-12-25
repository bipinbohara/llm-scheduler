"""Public output contracts and private, single-submission benchmark scores."""

from __future__ import annotations

import ast
import json
import re
import string
import subprocess
import sys
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from las_mbpp import choice_policy, math_code_policy, planning
from las_mbpp.evaluation import grade_plus, grader_lease
from las_mbpp.math_grader import legacy_expression
from las_mbpp.telemetry import observe

DECIMAL = re.compile(r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)")
SLOT = re.compile(r"Day\s+([1-5])\s+(\d{2}):(\d{2})\s*[-–]\s*(\d{2}):(\d{2})", re.I)
CHOICE_CONFLICT = "conflicting_choices"
LABEL = r"(?:\([a-z]\)|[a-z])"
DESIGNATED_CHOICE = re.compile(
    rf"^[ \t]*(?:final[ \t]+(?:answer|choice)|answer)[ \t]*:\s*({LABEL})[ \t]*$", re.I | re.M
)
# A secondary declaration may confirm a designated label, but cannot replace it.
LIST_MARKER = re.compile(r"^(?:>+\s*|(?:#{1,6}|[-*+•]|\d+[.)])\s+)")
MARKUP = str.maketrans("", "", "*_`")
DECLARATION = re.compile(
    r"(?:(?:(?:my|the)\s+)?(?:final\s+)?(?:answer|choice|option)\b\s*(?:[:=：]|is\b)?"
    r"|I\s+(?:choose|select|pick)\b)?\s*(?:option\s+)?"
    rf"({LABEL})(?:\s+is\s+(?:(?:my|the)\s+)?(?:final\s+)?(?:answer|choice))?\s*[.!?):。]*", re.I
)
WRAPPED_LABEL = re.compile(r"(?:<answer>\s*([a-z])\s*</answer>|\\boxed\s*\{([a-z])\})", re.I)
AMBIGUOUS_LINE = re.compile(
    r"(?:(?:my |the )?(?:final )?(?:answer|choice|option)\s*(?:[:=：]|is\b)"
    r"|(?:I\s+(?:choose|select|pick)|answer)\s+(?:option\s+)?\(?[a-z]\b"
    r"|[a-z]\s*(?:/|,|\b(?:or|and)\b)\s*[a-z]\b|<answer>|\\boxed\s*\{)", re.I
)


def number(text):
    text = text.strip().replace("−", "-")
    return Decimal(text.replace(",", "")) if DECIMAL.fullmatch(text) else None


def choice_result(text, options, *, ballot=False):
    decision = choice_policy.decide(text, options, ballot=ballot)
    if decision in (choice_policy.MALFORMED, choice_policy.CONFLICT):
        return None, decision == choice_policy.CONFLICT
    return decision, False


def _legacy_choice_result(text, options):
    """Return the public label and whether distinct selections make the answer terminal."""
    text = "\n".join(text.splitlines())
    field = DESIGNATED_CHOICE.search(text)
    answer = field[1] if field else text.strip()
    if not re.fullmatch(LABEL, answer, re.I):
        return None, False
    label = answer.strip("()").upper()
    if field:
        for line in (text[:field.start()] + text[field.end():]).splitlines():
            line = LIST_MARKER.sub("", line.strip()).translate(MARKUP)
            other = DECLARATION.fullmatch(line) or WRAPPED_LABEL.fullmatch(line)
            if other:
                if (other[1] or other[2]).strip("()").upper() != label:
                    return None, True
            elif AMBIGUOUS_LINE.match(line):
                return None, True
    return (label if label in options else None), False


def choice(text, options):
    return choice_result(text, options)[0]


def ballot_result(text, options, *, matched=True):
    if matched:
        return choice_result(text, options, ballot=True)
    wrapped = re.search(r"</?think>", text, re.I)
    if wrapped:
        parts = re.split(r"</think>", text, flags=re.I)
        if len(parts) != 2:
            return None, False
        reasoning = re.sub(r"^\s*<think>", "", parts[0], count=1, flags=re.I)
        text = parts[1]
        if re.search(r"</?think>", reasoning + text, re.I):
            return None, False
    text = text.strip()
    if not wrapped and not text.lower().startswith("<answer>"):
        return _legacy_choice_result(text, options)
    match = re.fullmatch(r"<answer>\s*([A-Z])\s*</answer>|([A-Z])", text, re.I)
    if match:
        label = (match[1] or match[2]).upper()
        return (label if label in options else None), False
    return None, False


def ballot(text, options):
    return ballot_result(text, options)[0]


def tally(roster, votes, gold=None, *, options=None):
    counts = Counter(v["agent"] for v in votes)
    singles = [v for v in votes if v["agent"] in roster and counts[v["agent"]] == 1]
    eligible = {v["agent"]: v["label"] for v in singles
                if v.get("label") is not None and (options is None or v["label"] in options)
                and not any(v.get(k) for k in ("error", "timed_out", "truncated"))
                and v.get("finish_reason") not in ("length", "max_tokens", "max_output_tokens")}
    parsed = list(eligible.values())
    duplicates = sorted(k for k, count in counts.items() if count > 1)
    outsiders = sorted(counts.keys() - set(roster))
    n = len(roster)
    if not n or n != len(set(roster)):
        raise ValueError("Invalid ballot roster")
    complete = len(parsed) == n and not duplicates and not outsiders
    result = dict(required=n, missing=n - len(singles), invalid=len(singles) - len(parsed),
                  duplicates=duplicates, unexpected=outsiders, complete=complete, valid_fraction=len(parsed) / n,
                  timeouts=sum(v.get("timed_out", False) for v in votes),
                  invocation_errors=sum(bool(v.get("error")) for v in votes))
    if gold is not None:
        hits = parsed.count(gold)
        result.update(correct_votes=hits, fraction=hits / n, strict_majority=complete and hits * 2 > n,
                      recorded_majority=bool(parsed) and hits * 2 > len(parsed),
                      individual_correct={v["agent"]: eligible.get(v["agent"]) == gold for v in singles},
                      tie=complete and hits * 2 == n)
    return result


def tokens(text):
    clean = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", clean).split()


def slot(text):
    match = SLOT.fullmatch(text.strip())
    if match:
        day, sh, sm, eh, em = map(int, match.groups())
        start, end = sh * 60 + sm, eh * 60 + em
        if sh < 24 and sm < 60 and em < 60 and end <= 1440 and start % 10 == 0 and end - start == 20:
            return (day - 1) * 1440 + start


def feasible(start, calendars):
    return not any(start < end and begin < start + 20 for calendar in calendars for begin, end in calendar)


def inspect_code(text, name, *, stub=None):
    """Check a complete module or a completion under a released public stub."""
    dataset = "mbpp-plus" if stub is None else "humaneval-plus"
    public = dict(dataset=dataset, function_name=name, prompt_stub=stub,
                  evalplus="mbpp" if stub is None else "humaneval")
    return math_code_policy.inspect_submission(public, text)[:2]


def _legacy_inspect_code(text, name):
    if not text.strip():
        return "", "missing_code"
    if text.count("```") > 2:
        return "", "multiple_programs"
    lines = text.strip().splitlines()
    code = text.strip()
    if len(lines) >= 3 and lines[0].strip().lower() in {"```", "```py", "```python"} and lines[-1].strip() == "```":
        code = "\n".join(lines[1:-1])
    for attempt in range(2):
        try:
            tree = ast.parse(code)
            entries = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
            if len(entries) > 1:
                return "", "multiple_entry_points"
            if entries:
                return code, None
            error = "missing_entry_point"
        except (SyntaxError, RecursionError, ValueError):
            error = "syntax_error"
        if not attempt:
            from evalplus.sanitize import sanitize

            code = sanitize(text, entrypoint=name)
            if not code:
                return "", error
    return code, error


def worker_answer(text, *, code=False):
    """Extract an intermediate graph message. Never apply these fallbacks to votes or direct grades."""
    closed = re.findall(r"<answer>\s*(.*?)\s*</answer\s*>?", text, re.I | re.S)
    if closed:
        return re.sub(r"</?answer\s*>?", "", closed[-1], flags=re.I).strip()
    opened = re.findall(r"<answer>\s*(.*)\Z" if code else r"<answer>\s*([^\n<]+)", text, re.I | re.S)
    if opened:
        return opened[-1].strip()
    if code:
        return text.strip()
    labels = re.findall(r"(?:final\s+answer|answer)\s*[:：]\s*(.+)", text, re.I)
    if labels:
        return labels[-1].strip().strip('"').strip("'")
    lines = text.strip().splitlines()
    if lines:
        candidate = re.sub(r"^[-*]\s*", "", lines[-1].strip()).strip()
        if 0 < len(candidate.split()) <= 20:
            return candidate.strip('"').strip("'")
    return text.strip()


def public_check(task, text):
    """Only public grammar and entry point checks may affect the graph or regeneration."""
    dataset = task["dataset"]
    if math_code_policy.active(task):
        return math_code_policy.inspect_submission(math_code_policy.project(task), text)[:2]
    if "evalplus" in task:
        return _legacy_inspect_code(text, task["function_name"])
    text = text.strip()
    if dataset.startswith("hiddenbench"):
        valid = len(text) == 1 and text in task["options"]
    elif dataset in ("mmlu", "medxpertqa-text"):
        parser = choice_result if task.get("matched") else _legacy_choice_result
        label, conflict = parser(text, task["options"])
        if conflict:
            return text, CHOICE_CONFLICT
        valid = label is not None
    elif dataset == "gsm8k":
        valid = number(text) is not None
    elif dataset == "math500":
        valid = legacy_expression(text) is not None
    elif dataset == "masbench-reasoning":
        valid = tokens(text) not in ([], ["answer"], ["final", "answer"])
    elif dataset == "masbench-scheduling":
        valid = slot(text) is not None
    elif dataset == "natural-plan-calendar":
        valid = planning.calendar_slot(text) is not None
    elif dataset == "natural-plan-trip":
        valid = bool(planning.trip_stays(text))
    elif dataset == "natural-plan-meeting":
        valid = planning.valid_steps(text)
    elif dataset == "travelplanner-sole":
        valid = planning.itinerary(text, task["days"]) is not None
    else:
        raise ValueError(f"No contract for {dataset}")
    return text, None if valid else f"invalid_{dataset}_format"


def stage_check(task, text, stage=None):
    if "evalplus" in task and stage != "testing" and not task.get("matched"):
        text = worker_answer(text, code=True)
    elif (stage == "debate" and not task["dataset"].startswith("natural-plan-")
          and task["dataset"] != "travelplanner-sole" and not task.get("matched")):
        # Preserve a valid signed number. The generic bullet fallback would drop its minus sign.
        if task["dataset"] not in ("gsm8k", "math500") or number(text) is None:
            text = worker_answer(text)
    detail = {}
    if math_code_policy.active(task):
        artifact, reason, kind = math_code_policy.inspect_submission(math_code_policy.project(task), text)
        detail["artifact_kind"] = kind
        if task["dataset"] == "math500":
            # Preserve the original graph text for the gate and peer prompts.
            # Only the terminal submission uses the extracted expression.
            detail["expression"] = artifact
            artifact = text.strip()
    else:
        artifact, reason = public_check(task, text)
    return dict(code=artifact, **detail, pass_count=int(reason is None), total_count=1, passed_all=reason is None,
                exec_status="Public format check", exec_error=reason, failures=[],
                feedback_text=reason or "Public format accepted.", output_format_error=reason)


def subprocess_grade(kind, *args):
    # Isolate checker imports, working directories and symbolic CPU/memory budgets.
    command = (
        "import json,sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); "
        "from las_mbpp import planning, math_grader; args=json.load(sys.stdin); "
        "result=math_grader.grade(*args) if sys.argv[2]=='math' else planning.travel_worker(Path(args[0]),*args[1:]); "
        "print(json.dumps(result))"
    )
    env = dict(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with grader_lease():
        proc = subprocess.run([sys.executable, "-IB", "-c", command, str(Path(__file__).resolve().parents[1]), kind],
                              input=json.dumps(args), capture_output=True, text=True, env=env,
                              timeout=10 if kind == "math" else 120)
    if proc.returncode in (-24, -9) and kind == "math":
        raise TimeoutError("symbolic_timeout")
    if proc.returncode:
        raise RuntimeError(f"{kind} checker failed (exit {proc.returncode}). Check dependencies and pinned assets.")
    return json.loads(proc.stdout)


def grade_prediction(task, text, votes=None, *, verified=None):
    try:
        if verified is not None:
            return grade(task, text, votes, verified=verified)
        return grade(task, text, votes)
    except (TimeoutError, subprocess.TimeoutExpired):
        return dict(valid_answer=None, correct=None, evaluation_error="grader_timeout")
    except (RuntimeError, OSError, ValueError, KeyError, TypeError, ImportError, subprocess.SubprocessError) as exc:
        return dict(valid_answer=None, correct=None, evaluation_error="grader_failure", error_type=type(exc).__name__)


@observe("evaluation.final_scoring", "grading")
def grade(task, text, votes=None, *, verified=None):
    dataset = task["dataset"]
    matched = math_code_policy.active(task)
    if matched:
        if verified is None:
            text, reason, _ = math_code_policy.inspect_submission(math_code_policy.project(task), text)
        else:
            text, reason = verified
    else:
        text, reason = public_check(task, text if isinstance(text, str) else "")
    private = task["private"]
    valid = reason is None
    if dataset in ("mmlu", "medxpertqa-text"):
        if private["label"] not in choice_policy.allowed(task["options"]):
            raise ValueError("Invalid answer key")
        parser = choice_result if task.get("matched") else _legacy_choice_result
        label, _ = parser(text, task["options"])
        return dict(valid_answer=valid, correct=label == private["label"], parsed_prediction=label,
                    **{k: private[k] for k in ("question_type", "medical_task", "subject") if k in private})
    if dataset == "gsm8k":
        expected = number(private)
        if expected is None:
            raise ValueError("Invalid GSM8K reference")
        return dict(valid_answer=valid, correct=number(text) == expected,
                    parsed_prediction=str(number(text)) if valid else None)
    if dataset.startswith("hiddenbench"):
        options = choice_policy.allowed(task["options"])
        if private not in options:
            raise ValueError("Invalid HiddenBench key")
        decision = text == private
        details = {phase: tally(task["agents"], group, private, options=options) for phase, group in (votes or {}).items()}
        if task["vote_mode"] == "strict":
            for phase in ("pre", "post"):
                if phase not in details:
                    details[phase] = tally(task["agents"], [], private)
            valid, correct = details["post"]["complete"], details["post"]["strict_majority"]
        else:
            correct = decision
        return dict(valid_answer=valid, correct=correct, parsed_prediction=text, coordinator_correct=decision,
                    coordinator_valid_answer=reason is None, vote_outcomes=details)
    if dataset == "masbench-reasoning":
        actual, expected = tokens(text), tokens(private)
        hits = sum((Counter(actual) & Counter(expected)).values())
        return dict(valid_answer=valid, correct=valid and actual == expected, parsed_prediction=" ".join(actual),
                    f1=2 * hits / (len(actual) + len(expected)) if valid and hits else 0.0)
    if dataset == "masbench-scheduling":
        start = slot(text)
        match = valid and [start // 10, start // 10 + 2] in private["solutions"]
        free = valid and feasible(start, private["calendars"])
        return dict(valid_answer=valid, correct=match and free, parsed_prediction=start, reference_slot_correct=match, calendar_feasible=free)
    if dataset == "natural-plan-calendar":
        return planning.grade_calendar(text, private)
    if dataset == "natural-plan-trip":
        return planning.grade_trip(text, private)
    if dataset == "natural-plan-meeting":
        return planning.grade_meeting(text, private)
    if dataset == "travelplanner-sole":
        plan = planning.itinerary(text, task["days"])
        if plan is None:
            return planning.grade_travel(None, private, None, None)
        return subprocess_grade("travel", task["checker"], private, plan)
    if dataset == "math500":
        if matched and not task.get("checker"):
            raise ValueError("Matched MATH-500 requires the pinned PRM800K checker")
        parsed = (text if valid else None) if matched else legacy_expression(text)
        correct = valid and subprocess_grade("math", task.get("checker"), private,
                                              parsed if task.get("checker") else text)
        return dict(valid_answer=valid, correct=correct, parsed_prediction=parsed,
                    extraction_status="ok" if valid else "invalid_expression")
    if "evalplus" in task:
        # The sanitized release represents an explicitly empty extra suite as {}.
        extra = private.get("plus_input")
        if (not isinstance(private.get("base_input"), list) or
                not (isinstance(extra, list) or task["evalplus"] == "mbpp" and extra == {})):
            raise ValueError("Missing EvalPlus test suite")
        suites = grade_plus(task, text) if valid else {
            name: {"status": "invalid", "passed": 0, "total": len(private[name + "_input"])}
            for name in ("base", "plus")
        }
        base = suites["base"]["status"] == "pass"
        plus = base and suites["plus"]["status"] == "pass"
        timeout = any(s["status"] == "timeout" for s in suites.values())
        result = dict(valid_answer=valid and (matched or not timeout), correct=plus,
                      evalplus_base_correct=base, evalplus_plus_correct=plus, suites=suites)
        if matched:
            result.update(executed_sha256=sha256(text.encode()).hexdigest() if valid else None,
                          execution_status="invalid" if not valid else "timeout" if timeout else
                          "pass" if plus else "fail")
        return result
    raise ValueError(f"Missing grader for {dataset}")
