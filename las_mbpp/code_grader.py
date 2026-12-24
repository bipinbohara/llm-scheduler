"""Worker source for the isolated Python runtime. No host-side evaluation."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import inspect
import json
import os
import resource
import socket
import sys
import traceback
from importlib.metadata import version
from pathlib import Path
from typing import Any


def _summarize_failures(failures: list[dict[str, Any]], max_items: int = 5) -> str:
    if not failures:
        return "All tests passed."
    lines = []
    for item in failures[:max_items]:
        lines.append(
            f"Test #{item.get('index', 0) + 1}: {item.get('error_type', 'Error')} | "
            f"{item.get('error_message', '')} | {item.get('test_case', '')}"
        )
    if len(failures) > max_items:
        lines.append(f"... ({len(failures) - max_items} more failures omitted)")
    return "\n".join(lines)


def _evaluate_code_worker(code: str, setup_code: str, tests: list[str]) -> dict[str, Any]:
    namespace: dict[str, Any] = {}
    failures: list[dict[str, Any]] = []
    tests = tests or []
    total_count = len(tests)

    try:
        if not code.strip():
            raise SyntaxError("Empty candidate.")
        ast.parse(code)
    except SyntaxError as exc:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        return {
            "pass_count": 0,
            "total_count": total_count,
            "passed_all": False,
            "exec_status": "Compilation failed.",
            "exec_error": f"Syntax error: {exc}",
            "failures": [],
            "feedback_text": f"Syntax error: {exc}\n{tb}",
        }

    try:
        if setup_code:
            exec(setup_code, namespace)
        exec(code, namespace)
    except Exception as exc:  # noqa: BLE001
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        return {
            "pass_count": 0,
            "total_count": total_count,
            "passed_all": False,
            "exec_status": "Runtime failure before tests.",
            "exec_error": f"Execution failed: {exc}",
            "failures": [],
            "feedback_text": f"Execution failed: {exc}\n{tb}",
        }

    pass_count = 0
    for idx, test in enumerate(tests):
        try:
            exec(test, namespace)
            pass_count += 1
        except AssertionError as exc:
            tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            failures.append(
                {
                    "index": idx,
                    "test_case": test,
                    "error_type": "AssertionError",
                    "error_message": str(exc),
                    "traceback": tb,
                }
            )
        except Exception as exc:  # noqa: BLE001
            tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            failures.append(
                {
                    "index": idx,
                    "test_case": test,
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "traceback": tb,
                }
            )

    passed_all = pass_count == total_count and not failures
    if total_count == 0:
        exec_status = "No official tests provided."
        passed_all = True
    elif passed_all:
        exec_status = "All tests passed."
    else:
        exec_status = "Completed with failing tests."

    return {
        "pass_count": pass_count,
        "total_count": total_count,
        "passed_all": passed_all,
        "exec_status": exec_status,
        "exec_error": None,
        "failures": failures,
        "feedback_text": _summarize_failures(failures),
    }


def prepare_plus():
    import evalplus.eval as evaluator
    from evalplus.evaluate import check_correctness

    for package, expected in (("evalplus", "0.3.1"), ("datasets", "3.6.0"), ("huggingface-hub", "0.36.2")):
        if version(package) != expected:
            raise RuntimeError(f"Incompatible {package}")
    # The published find_zero oracle skips the progress counter even on success.
    digest = hashlib.sha256(Path(evaluator.__file__).read_bytes()).hexdigest()
    if digest != "76857b678cddca08dcaf54d7927b9a77826715cf657654ca5baf6c2b267f4c34":
        raise RuntimeError("Unexpected EvalPlus oracle source")
    execute = evaluator.unsafe_execute
    source = inspect.getsource(execute)
    pattern = "assert abs(_poly(*inp, out)) <= atol\n                            continue"
    if source.count(pattern) != 1:
        raise RuntimeError("Unexpected EvalPlus find_zero implementation")
    patched = source.replace(pattern, pattern.replace("continue", "exact_match = True"))
    # EvalPlus fast_check re-raises its per-input alarm into a catch-all that
    # reports FAIL. Preserve the evaluator's TIMEOUT status and the zero score.
    failure = "except BaseException:\n            stat.value = _FAILED"
    if patched.count(failure) != 1:
        raise RuntimeError("Unexpected EvalPlus failure handler")
    patched = "from evalplus.eval.utils import TimeoutException\n" + patched.replace(
        failure, "except TimeoutException:\n            stat.value = _TIMEOUT\n        " + failure
    )
    exec(compile(patched, execute.__code__.co_filename, "exec"), vars(evaluator))
    return check_correctness


def grade_plus(dataset, problem, code):
    check = prepare_plus()
    from evalplus.data.mbpp import mbpp_deserialize_inputs
    from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
    from evalplus.evaluate import get_groundtruth

    key = problem["task_id"]
    digest = hashlib.sha256(json.dumps({key: problem}, sort_keys=True).encode()).hexdigest()
    if dataset == "mbpp":
        for field in ("base_input", "plus_input"):
            problem[field] = mbpp_deserialize_inputs(key, problem[field])
    oracle = get_groundtruth({key: problem}, digest, MBPP_OUTPUT_NOT_NONE_TASKS if dataset == "mbpp" else ())
    result = check(dataset, 0, problem, code, oracle[key], fast_check=True)
    return {suite: {"status": result[suite][0], "passed": sum(map(bool, result[suite][1])),
                    "total": len(problem[suite + "_input"])} for suite in ("base", "plus")}


def check_sandbox(backend):
    if backend == "bwrap":
        # Apply hard limits inside the namespace before reading any submission.
        for kind, limit in ((resource.RLIMIT_AS, 4 * 1024**3), (resource.RLIMIT_NPROC, 128),
                            (resource.RLIMIT_FSIZE, 1024**3), (resource.RLIMIT_CORE, 0),
                            (resource.RLIMIT_CPU, 180)):
            resource.setrlimit(kind, (limit, limit))
    status = Path("/proc/self/status").read_text().splitlines()
    if (backend not in {"docker", "bwrap"} or os.getuid() != 65534 or os.getgid() != 65534
            or not os.statvfs("/").f_flag & os.ST_RDONLY or not os.access("/tmp", os.W_OK)
            or {name for _, name in socket.if_nameindex()} != {"lo"}
            or "CapEff:\t0000000000000000" not in status or "NoNewPrivs:\t1" not in status):
        raise RuntimeError("Missing sandbox controls")


if __name__ == "__main__":
    check_sandbox(sys.argv[1])
    request = json.load(sys.stdin)
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        if "probe" in request:
            if request["probe"]:
                prepare_plus()
            result = {"ready": True}
        elif "problem" in request:
            result = grade_plus(**request)
        else:
            result = _evaluate_code_worker(**request)
    print(json.dumps(result, allow_nan=False))
