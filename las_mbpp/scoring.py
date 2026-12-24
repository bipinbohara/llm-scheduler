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
from pathlib import Path

from las_mbpp import planning
from las_mbpp.evaluation import grade_plus, grader_lease
from las_mbpp.math_grader import expression
from las_mbpp.telemetry import observe

DECIMAL = re.compile(r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)")
SLOT = re.compile(r"Day\s+([1-5])\s+(\d{2}):(\d{2})\s*[-–]\s*(\d{2}):(\d{2})", re.I)
DESIGNATED_CHOICE = re.compile(
    r"^[ \t]*(?:final[ \t]+(?:answer|choice)|answer)[ \t]*:\s*([^\n]*)", re.I | re.M
)
# Recognize competing declarations more broadly than accepted answer syntax.
# In particular, "A." is a conflict, while "A is unlikely." is rationale.
COMPETING_CHOICE = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]+|[-*][ \t]+)?[*_`]*"
    r"(?:(?:the[ \t]+)?(?:final[ \t]+)?(?:answer|choice|option)[*_`]*[ \t]*(?:[:=：]|is\b)"
    r"|(?:option[ \t]+)?[a-z][ \t]+is[ \t]+(?:my|the)[ \t]+(?:answer|choice)\b"
    r"|[a-z][ \t]*(?:/|,|\bor\b)[ \t]*[a-z]\b"
    r"|<answer>|\\boxed\s*\{[a-z]\}"
    r"|(?:\([a-z]\)|[a-z])[*_`]*[.)]?[ \t]*$)",
    re.I | re.M,
)


def number(text):
    text = text.strip().replace("−", "-")
    return Decimal(text.replace(",", "")) if DECIMAL.fullmatch(text) else None


def choice(text, options):
    """Accept one bare label or one designated answer with unambiguous rationale."""
    text = "\n".join(text.splitlines())
    field = DESIGNATED_CHOICE.search(text)
    if field:
        if COMPETING_CHOICE.search(text[:field.start()]) or COMPETING_CHOICE.search(text[field.end():]):
            return None
        text = field[1]
    match = re.fullmatch(r"(?:\(([a-z])\)|([a-z]))", text.strip(), re.I)
    if match:
        label = (match[1] or match[2]).upper()
        return label if label in options else None


def ballot(text, options):
    wrapped = re.search(r"</?think>", text, re.I)
    if wrapped:
        parts = re.split(r"</think>", text, flags=re.I)
        if len(parts) != 2:
            return None
        reasoning = re.sub(r"^\s*<think>", "", parts[0], count=1, flags=re.I)
        text = parts[1]
        if re.search(r"</?think>", reasoning + text, re.I):
            return None
    text = text.strip()
    if not wrapped and not text.lower().startswith("<answer>"):
        return choice(text, options)
    match = re.fullmatch(r"<answer>\s*([A-Z])\s*</answer>|([A-Z])", text, re.I)
    if match:
        label = (match[1] or match[2]).upper()
        return label if label in options else None


def tally(roster, votes, gold=None):
    counts = Counter(v["agent"] for v in votes)
    singles = [v for v in votes if v["agent"] in roster and counts[v["agent"]] == 1]
    parsed = [v["label"] for v in singles if v["label"] is not None and not v.get("error")
              and not v.get("timed_out")]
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
                      individual_correct={v["agent"]: v.get("label") == gold for v in singles},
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


def inspect_code(text, name):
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
    if "evalplus" in task:
        return inspect_code(text, task["function_name"])
    text = text.strip()
    if dataset.startswith("hiddenbench"):
        valid = len(text) == 1 and text in task["options"]
    elif dataset in ("mmlu", "medxpertqa-text"):
        valid = choice(text, task["options"]) is not None
    elif dataset == "gsm8k":
        valid = number(text) is not None
    elif dataset == "math500":
        valid = expression(text) is not None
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
    artifact, reason = public_check(task, text)
    return dict(code=artifact, pass_count=int(reason is None), total_count=1, passed_all=reason is None,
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


def grade_prediction(task, text, votes=None):
    try:
        return grade(task, text, votes)
    except (TimeoutError, subprocess.TimeoutExpired):
        return dict(valid_answer=None, correct=None, evaluation_error="grader_timeout")
    except (RuntimeError, OSError, ValueError, KeyError, TypeError, ImportError, subprocess.SubprocessError) as exc:
        return dict(valid_answer=None, correct=None, evaluation_error="grader_failure", error_type=type(exc).__name__)


@observe("evaluation.final_scoring", "grading")
def grade(task, text, votes=None):
    dataset, private = task["dataset"], task["private"]
    text, reason = public_check(task, text if isinstance(text, str) else "")
    valid = reason is None
    if dataset in ("mmlu", "medxpertqa-text"):
        if private["label"] not in task["options"]:
            raise ValueError("Invalid answer key")
        label = choice(text, task["options"])
        return dict(valid_answer=valid, correct=label == private["label"], parsed_prediction=label,
                    **{k: private[k] for k in ("question_type", "medical_task", "subject") if k in private})
    if dataset == "gsm8k":
        expected = number(private)
        if expected is None:
            raise ValueError("Invalid GSM8K reference")
        return dict(valid_answer=valid, correct=number(text) == expected,
                    parsed_prediction=str(number(text)) if valid else None)
    if dataset.startswith("hiddenbench"):
        if private not in task["options"]:
            raise ValueError("Invalid HiddenBench key")
        decision = text == private
        details = {phase: tally(task["agents"], group, private) for phase, group in (votes or {}).items()}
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
        correct = valid and subprocess_grade("math", task.get("checker"), private, text)
        return dict(valid_answer=valid, correct=correct, parsed_prediction=expression(text),
                    extraction_status="ok" if valid else "invalid_expression")
    if "evalplus" in task:
        suites = grade_plus(task, text) if valid else {
            name: {"status": "invalid", "passed": 0, "total": len(private[name + "_input"])}
            for name in ("base", "plus")
        }
        base = suites["base"]["status"] == "pass"
        plus = base and suites["plus"]["status"] == "pass"
        return dict(valid_answer=valid and all(s["status"] != "timeout" for s in suites.values()),
                    correct=plus, evalplus_base_correct=base, evalplus_plus_correct=plus, suites=suites)
    raise ValueError(f"Missing grader for {dataset}")
