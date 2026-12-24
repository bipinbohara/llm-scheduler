"""Run Python submissions in a disposable, independently probed Docker runtime."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from threading import Thread

from las_mbpp.local_models import unique_object
from las_mbpp.telemetry import observe

BASE = "python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"
PLUS_BUILD = f"""FROM {BASE}
RUN --mount=type=secret,id=ca PIP_CERT=/run/secrets/ca pip install --no-cache-dir evalplus==0.3.1 datasets==3.6.0 huggingface-hub==0.36.2 loguru==0.7.3
"""
DOCKER = ["docker", "--host=unix:///var/run/docker.sock"]


@contextmanager
def grader_lease():
    directory = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "las_mbpp"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "grader.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _invoke(image, data, timeout):
    command = [
        *DOCKER, "create", "--rm", "-i", "--label=las-grader", "--pull=never", "--network=none",
        "--read-only", "--user=65534:65534", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--pids-limit=128", "--memory=4g", "--memory-swap=4g", "--cpus=1", "--log-driver=none",
        "--tmpfs=/tmp:size=2g,noexec,nosuid,nodev", "--ulimit=fsize=1073741824",
        "--workdir=/tmp", "-e", "HOME=/tmp", "-e", "OPENBLAS_NUM_THREADS=1",
        "-e", "OMP_NUM_THREADS=1", "-e", "MKL_NUM_THREADS=1",
        image, "python", "-IB", "-c", Path(__file__).with_name("code_grader.py").read_text(),
    ]
    # Neither host paths nor a Python pickle cross the boundary. Bound even direct fd writes.
    # Wait for creation before starting the execution clock. Killing a still-pending
    # docker run can otherwise leave a container that starts after cleanup.
    container = subprocess.run(command, capture_output=True, text=True, check=True, timeout=120).stdout.strip()
    try:
        return _start(container, json.dumps(data).encode(), timeout)
    except BaseException:
        subprocess.run([*DOCKER, "rm", "-f", container], capture_output=True, timeout=30, check=False)
        raise


def _start(container, payload, timeout):
    command = [*DOCKER, "start", "-ai", container]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        output = bytearray()

        def exchange():
            try:
                with proc.stdin:
                    proc.stdin.write(payload)
                output.extend(proc.stdout.read(1_048_577))
            except BrokenPipeError:
                pass

        thread = Thread(target=exchange, daemon=True)
        thread.start()
        try:
            status = proc.wait(timeout)
        except BaseException as exc:
            proc.kill()
            if isinstance(exc, subprocess.TimeoutExpired):
                raise TimeoutError from exc
            raise
        finally:
            thread.join(2)
        if status or len(output) > 1_048_576 or thread.is_alive():
            raise RuntimeError(f"Isolated grader failed (exit {status})")
        try:
            return json.loads(output, object_pairs_hook=unique_object)
        except (ValueError, RecursionError) as exc:
            raise RuntimeError("Invalid isolated grader output") from exc


@lru_cache(maxsize=2)
def probe_grader(plus=False):
    try:
        with grader_lease():
            if plus and os.getenv("LAS_OFFLINE") == "1":
                image = os.environ.get("LAS_EVALPLUS_IMAGE", "")
                if not image.startswith("sha256:") or len(image) != 71:
                    raise RuntimeError("Offline EvalPlus needs LAS_EVALPLUS_IMAGE pinned by image ID")
            elif plus:
                ca = os.getenv("REQUESTS_CA_BUNDLE", "/etc/ssl/certs/ca-certificates.crt")
                build = subprocess.run([*DOCKER, "build", "--quiet", "--secret", f"id=ca,src={ca}", "-"],
                                       input=PLUS_BUILD, text=True, capture_output=True, check=True, timeout=600)
                image = build.stdout.strip().splitlines()[-1]
            else:
                image = BASE
                if subprocess.run([*DOCKER, "image", "inspect", image], capture_output=True, timeout=10, check=False).returncode:
                    if os.getenv("LAS_OFFLINE") == "1":
                        raise RuntimeError("Missing pinned offline grader image")
                    subprocess.run([*DOCKER, "pull", image], capture_output=True, check=True, timeout=180)
            if _invoke(image, {"probe": plus}, 120) != {"ready": True}:
                raise RuntimeError("Grader preflight failed")
            return image
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        raise RuntimeError("Python grading requires a working, isolated Docker runtime and pinned image") from exc


@observe("grader.native_process", "grading")
def run_native_evaluation(code, setup, tests, timeout, *, private=False):
    try:
        result = _invoke(probe_grader(), {"code": code, "setup_code": setup, "tests": tests}, timeout)
    except TimeoutError:
        raise
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Isolated Python grader unavailable") from exc
    fields = {"pass_count", "total_count", "passed_all", "exec_status", "exec_error", "failures", "feedback_text"}
    if (not isinstance(result, dict) or result.keys() != fields
            or type(result["pass_count"]) is not int or type(result["total_count"]) is not int
            or not isinstance(result["exec_status"], str) or not isinstance(result["feedback_text"], str)
            or not isinstance(result["exec_error"], (str, type(None))) or not isinstance(result["failures"], list)
            or any(not isinstance(item, dict) for item in result["failures"])
            or not 0 <= result["pass_count"] <= len(tests) or result.get("total_count") != len(tests)
            or type(result.get("passed_all")) is not bool
            or result["passed_all"] and (result["pass_count"] != len(tests) or result["failures"] or result["exec_error"])):
        raise RuntimeError("Inconsistent Python grade")
    if private:
        # Never send HumanEval assertions, exception messages or tracebacks back to a model.
        status = "All tests passed." if result["passed_all"] else "Private checks failed."
        return dict(pass_count=result["pass_count"], total_count=len(tests), passed_all=result["passed_all"],
                    exec_status=status, exec_error=None, feedback_text=status, failures=[])
    return result


def grade_plus(task, code):
    image = probe_grader(True)
    with grader_lease():
        result = _invoke(image, {"dataset": task["evalplus"], "problem": task["private"], "code": code}, 180)
    if not isinstance(result, dict) or result.keys() != {"base", "plus"}:
        raise RuntimeError("Invalid EvalPlus result")
    for suite, row in result.items():
        if (not isinstance(row, dict) or row.keys() != {"status", "total", "passed"}
                or type(row["total"]) is not int or row["status"] not in ("pass", "fail", "timeout")
                or row["total"] != len(task["private"][suite + "_input"])
                or type(row["passed"]) is not int or not 0 <= row["passed"] <= row["total"]
                or row["status"] == "pass" and row["passed"] != row["total"]):
            raise RuntimeError("Inconsistent EvalPlus grade")
    return result
