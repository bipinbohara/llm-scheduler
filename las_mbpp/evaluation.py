"""Grade Python submissions in a fresh, independently probed Docker or Bubblewrap sandbox."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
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
WORKER_SOURCE = Path(__file__).with_name("code_grader.py")


def _bubblewrap_command():
    """Expose only the interpreter and its runtime, never the campaign or host home."""
    executable = shutil.which("bwrap", path=os.defpath)
    if sys.platform != "linux" or not executable:
        raise RuntimeError("Bubblewrap grading needs Linux and bwrap on the system PATH")
    command = [
        executable, "--unshare-all", "--unshare-user", "--disable-userns",
        "--die-with-parent", "--new-session", "--clearenv",
        "--uid", "65534", "--gid", "65534", "--cap-drop", "ALL",
        "--size", str(2 * 1024**3), "--tmpfs", "/tmp", "--proc", "/proc",
        "--dev", "/dev", "--size", str(64 * 1024**2), "--tmpfs", "/dev/shm",
    ]
    paths = ["/usr", "/bin", "/lib", "/lib64", "/etc/ld.so.cache", "/etc/alternatives"]
    for prefix in sorted({Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()}):
        if prefix.is_relative_to("/usr"):
            continue
        if (prefix in (Path("/tmp"), Path("/var")) or Path.home().is_relative_to(prefix)
                or Path.cwd().is_relative_to(prefix)):
            raise RuntimeError("Use a separate Python runtime for Bubblewrap grading")
        paths.append(str(prefix))
    for path in paths:
        if Path(path).exists():
            command.extend(["--ro-bind", path, path])
    return [*command, "--remount-ro", "/proc", "--remount-ro", "/", "--chdir", "/tmp",
            "--setenv", "HOME", "/tmp", "--setenv", "PATH", os.defpath, "--setenv", "LC_ALL", "C.UTF-8",
            "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "OMP_NUM_THREADS", "1",
            "--setenv", "MKL_NUM_THREADS", "1", "--", sys.executable, "-IB", "-c",
            WORKER_SOURCE.read_text(), "bwrap"]


@contextmanager
def grader_lease():
    directory = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "las_mbpp"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "grader.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _invoke(image, data, timeout):
    payload = json.dumps(data, allow_nan=False).encode()
    if image.startswith("bwrap:"):
        return _exchange(_bubblewrap_command(), payload, timeout, env={"PATH": os.defpath})
    command = [
        *DOCKER, "create", "--rm", "-i", "--label=las-grader", "--pull=never", "--network=none",
        "--read-only", "--user=65534:65534", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--pids-limit=128", "--memory=4g", "--memory-swap=4g", "--cpus=1", "--log-driver=none",
        "--tmpfs=/tmp:size=2g,noexec,nosuid,nodev", "--ulimit=fsize=1073741824",
        "--workdir=/tmp", "-e", "HOME=/tmp", "-e", "OPENBLAS_NUM_THREADS=1",
        "-e", "OMP_NUM_THREADS=1", "-e", "MKL_NUM_THREADS=1",
        image, "python", "-IB", "-c", WORKER_SOURCE.read_text(), "docker",
    ]
    # Neither host paths nor a Python pickle cross the boundary. Bound even direct fd writes.
    # Wait for creation before starting the execution clock. Killing a still-pending
    # docker run can otherwise leave a container that starts after cleanup.
    container = subprocess.run(command, capture_output=True, text=True, check=True, timeout=120).stdout.strip()
    try:
        return _exchange([*DOCKER, "start", "-ai", container], payload, timeout)
    except BaseException:
        subprocess.run([*DOCKER, "rm", "-f", container], capture_output=True, timeout=30, check=False)
        raise


def _exchange(command, payload, timeout, *, env=None):
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, env=env) as proc:
        output = bytearray()

        def exchange():
            try:
                with proc.stdin:
                    proc.stdin.write(payload)
                output.extend(proc.stdout.read(1_048_577))
                if len(output) > 1_048_576:
                    proc.kill()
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


def probe_grader(plus=False):
    """Select once per configuration. Never downgrade after a failed probe or grade."""
    backend = os.getenv("LAS_GRADER_BACKEND", "auto")
    if backend not in {"auto", "docker", "bwrap"}:
        raise ValueError("LAS_GRADER_BACKEND must be auto, docker or bwrap")
    return _probe_grader(backend, plus, os.getenv("LAS_OFFLINE") == "1", os.getenv("LAS_EVALPLUS_IMAGE", ""))


def grader_metadata(plus):
    runtime = probe_grader(plus)
    local = runtime.startswith("bwrap:")
    return dict(grader_backend="bwrap" if local else "docker", grader_runtime=runtime,
                grader_image=None if local else runtime)


def matched_grader(dataset, runtime):
    """Bind the checker revision and resource limits to the recorded runtime."""
    if dataset == "math500":
        from las_mbpp.releases import PRM

        return dict(grader_version=f"prm800k@{PRM}", sandbox=dict(
            backend="isolated_python", cpu_seconds=[6, 7], memory_bytes=1024**3, deadline_s=10,
            sympy="1.14.0", pylatexenc="2.10"))
    backend = runtime["grader_backend"]
    limits = {"cpu_seconds": 180} if backend == "bwrap" else {"cpus": 1}
    return dict(grader_version="evalplus@0.3.1", sandbox=dict(
        backend=backend, runtime=runtime["grader_runtime"], network=False, uid=65534,
        memory_bytes=4 * 1024**3, processes=128, deadline_s=180,
        worker_sha256=hashlib.sha256(WORKER_SOURCE.read_bytes()).hexdigest(), **limits))


@lru_cache(maxsize=8)
def _probe_grader(backend, plus, offline, pinned):
    if backend == "auto":
        backend = "docker" if pinned or Path("/var/run/docker.sock").exists() else "bwrap"
    try:
        with grader_lease():
            if backend == "bwrap":
                # This is a runtime fingerprint, not a Docker image ID.
                command = _bubblewrap_command()
                fingerprint = hashlib.sha256(json.dumps([command, sys.version, plus]).encode())
                for binary in (command[0], sys.executable):
                    fingerprint.update(Path(binary).read_bytes())
                image = f"bwrap:{fingerprint.hexdigest()}"
            elif plus:
                image = pinned
                if not offline and not pinned:
                    ca = os.getenv("REQUESTS_CA_BUNDLE", "/etc/ssl/certs/ca-certificates.crt")
                    build = subprocess.run([*DOCKER, "build", "--quiet", "--secret", f"id=ca,src={ca}", "-"],
                                           input=PLUS_BUILD, text=True, capture_output=True, check=True, timeout=600)
                    image = build.stdout.strip().split("\n")[-1]
                if not re.fullmatch(r"sha256:[a-f0-9]{64}", image):
                    raise RuntimeError("EvalPlus needs LAS_EVALPLUS_IMAGE pinned by image ID")
            else:
                image = BASE
                if subprocess.run([*DOCKER, "image", "inspect", image], capture_output=True, timeout=10, check=False).returncode:
                    if offline:
                        raise RuntimeError("Missing pinned offline grader image")
                    subprocess.run([*DOCKER, "pull", image], capture_output=True, check=True, timeout=180)
            response = _invoke(image, {"probe": plus}, 120)
            if not isinstance(response, dict) or response.keys() != {"ready"} or response["ready"] is not True:
                raise RuntimeError("Grader preflight failed")
            return image
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        if backend == "bwrap":
            raise RuntimeError("Isolated Bubblewrap grader unavailable. Check user namespaces, "
                               "runtime mounts and pinned dependencies.") from exc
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
