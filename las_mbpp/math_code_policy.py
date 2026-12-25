"""C11 v2 public reference policy. No keys, private tests, grading or candidate execution."""

import ast
import re
import textwrap
import warnings

VERSION = "c11-math-code-v2.0.0"
MATH, MBPP, HUMAN = "math500", "mbppplus", "humanevalplus"
WORD = re.compile(r"\b(?:or|answer|final|alternative|alternatively|therefore|because)\b", re.I)
CHARS = re.compile(r"[\w\\ .,+*/^=()\[\]{}%|:<>!−∞π√∪·×-]+")
AMOUNT = re.compile(r"\\\$(?:\d+|\d{1,3}(?:,(?:\\!)?\d{3})+)(?:\.\d+)?")


def balanced(x):
    """Allow mixed round/square endpoints only on an interval at that same depth."""
    stack = []
    for ch in x:
        if ch in "([{":
            stack.append([ch, False])
            if len(stack) > 25:
                return False
        elif ch == "," and stack:
            stack[-1][1] = True
        elif ch in ")]}":
            if not stack:
                return False
            start, comma = stack.pop()
            if start != {")": "(", "]": "[", "}": "{"}[ch]:
                if not (start in "([" and ch in ")]" and comma):
                    return False
    return not stack


def atom(x):
    return bool(CHARS.fullmatch(x) and balanced(x) and re.search(r"[\w∞π]", x))


def expression(raw):
    if not isinstance(raw, str):
        return None
    x = raw.strip()
    if not x or len(x) > 4000 or any(c.isspace() and c != " " for c in x):
        return None
    if x.startswith(r"\boxed{") and x.endswith("}"):
        x = x[7:-1].strip()
    elif x.startswith("$") and x.endswith("$"):
        x = x[1:-1].strip()
    if not x or WORD.search(x) or r"\boxed" in x:
        return None
    if "$" in x:
        return x if AMOUNT.fullmatch(x) else None
    if r"\begin" in x or r"\end" in x:
        m = re.fullmatch(r"\\begin\{pmatrix\}(.+)\\end\{pmatrix\}", x)
        if not m or re.search(r"\\(?:begin|end)", m[1]):
            return None
        rows = [row.split("&") for row in m[1].split(r"\\")]
        if len({len(row) for row in rows}) != 1:
            return None
        return x if all(atom(cell.strip()) for row in rows for cell in row) else None
    return x if atom(x) else None


def tree(src):
    # Compile syntax only. Never execute or import a candidate.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        parsed = ast.parse(src)
        compile(parsed, "<c11-public>", "exec", dont_inherit=True)
        return parsed


def unfence(raw):
    if not isinstance(raw, str) or not raw.strip():
        return None
    lines = raw.replace("\r\n", "\n").replace("\r", "\n").strip("\n").split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    markers = [i for i, line in enumerate(lines) if line.strip().startswith("```")]
    if markers:
        if (
            len(lines) < 3
            or markers != [0, len(lines) - 1]
            or lines[0].strip().lower() not in ("```", "```python", "```py")
            or lines[-1].strip() != "```"
        ):
            return None
        lines = lines[1:-1]
    return "\n".join(lines).rstrip() or None


def binding(node, name):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name == name
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return any((a.asname or a.name.split(".")[0]) == name for a in node.names)
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Delete)):
        return any(
            isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, (ast.Store, ast.Del))
            for n in ast.walk(node)
        )
    return False


def inspect_program(track, raw, public):
    """Return (kind, Python module) or (None, None). Unusable public metadata is a setup error."""
    name = public["entry_point"]
    if track not in (HUMAN, MBPP) or not name.isidentifier():
        raise ValueError("Invalid public metadata")
    if track == HUMAN:
        stub = public["prompt"].rstrip()
        fns = [
            n
            for n in tree(stub + "\n    pass").body
            if isinstance(n, ast.FunctionDef) and n.name == name
        ]
        if len(fns) != 1:
            raise ValueError("HumanEval+ requires exactly one public stub")
        arity = len(fns[0].args.posonlyargs) + len(fns[0].args.args)
    source = unfence(raw)
    if not source:
        return None, None
    try:
        body = textwrap.dedent(source)
        parsed = ast.parse(body)
        definitions = [n for n in parsed.body if binding(n, name)]
        if definitions:
            if len(definitions) != 1 or not isinstance(definitions[0], ast.FunctionDef):
                return None, None
            tree(source)
            if track == HUMAN:
                args = definitions[0].args
                pos = len(args.posonlyargs) + len(args.args)
                if (
                    pos - len(args.defaults) > arity
                    or (pos < arity and args.vararg is None)
                    or None in args.kw_defaults
                ):
                    return None, None
            return "module", source
        if track == MBPP or any(
            isinstance(n, (ast.ClassDef, ast.AsyncFunctionDef, ast.FunctionDef))
            for n in ast.walk(parsed)
        ):
            return None, None
        if not any(
            isinstance(n, (ast.Return, ast.Yield, ast.YieldFrom, ast.Pass, ast.Raise))
            for n in ast.walk(parsed)
        ):
            return None, None
        assembled = stub + "\n" + textwrap.indent(body, "    ")
        tree(assembled)
        return "body", assembled
    except (SyntaxError, ValueError, TypeError, RecursionError, OverflowError):
        return None, None


# Scheduler's public task projection. Keep the parser independent of the
# release loader, graph and checkers.
TRACKS = {MATH: MATH, "mbpp-plus": MBPP, "humaneval-plus": HUMAN}


def active(task):
    return bool(task.get("matched") and task.get("dataset") in TRACKS)


def project(task):
    keys = ["dataset", "matched"]
    if task["dataset"] != MATH:
        keys.extend(("function_name", "evalplus"))
    if task["dataset"] == "humaneval-plus":
        keys.append("prompt_stub")
    return {k: task[k] for k in keys if k in task}


def metadata(task):
    track = TRACKS[task["dataset"]]
    if track == MATH:
        return {}
    name = task.get("function_name")
    expected = "humaneval" if track == HUMAN else "mbpp"
    if task.get("evalplus") != expected or not isinstance(name, str) or not name.isidentifier():
        raise ValueError("Missing or inconsistent public EvalPlus entry point")
    public = {"entry_point": name}
    if track == HUMAN:
        stub = task.get("prompt_stub")
        if not isinstance(stub, str) or not stub.strip():
            raise ValueError("Missing public HumanEval+ prompt stub")
        public["prompt"] = stub
    return public


def inspect_submission(task, raw):
    """Return (artifact, public error, kind) without evaluating a candidate."""
    track = TRACKS[task["dataset"]]
    if track == MATH:
        value = expression(raw)
        return (value, None, "expression") if value else ("", "invalid_math500_format", None)
    try:
        kind, code = inspect_program(track, raw, metadata(task))
    except SyntaxError as exc:
        raise ValueError("Malformed public HumanEval+ prompt stub") from exc
    return (code, None, kind) if kind else ("", "invalid_program", None)


def validate_tasks(dataset, tasks):
    """Check required public metadata before a matched operation can start."""
    for task in tasks:
        if not active(task) or task["dataset"] != dataset:
            raise ValueError("Inconsistent matched submission track")
        inspect_submission(project(task), "")
