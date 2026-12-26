"""Durable run records and derived exports shared by the two experiment runners."""

from __future__ import annotations

import hashlib
import importlib.metadata
import math
import json
import os
import platform
import random
import re
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Lock, RLock, Thread
from urllib.parse import quote, parse_qsl, unquote, urlsplit, urlunsplit

import fcntl
import pandas as pd

from las_mbpp import choice_policy, journals, math_code_policy
from las_mbpp.benchmarks import PLUS_NAMES
from las_mbpp.matched import digest as artifact_digest
from las_mbpp.experiment_report import (
    benchmark_metrics, call_metrics, chrome_trace, excel_cell, summarize, uncommitted_work, workbook,
)
from las_mbpp.local_models import LOCAL_MODELS, BindingError, UncertainDelivery, positive_int
from las_mbpp.telemetry import CALL, CURRENT, NODE, PARENT, TaskTrace, finish_http_attempts, span


def add_run_arguments(parser) -> None:
    parser.add_argument("--resume", metavar="RUN_ID", help="Resume an existing run under this dataset's output directory.")
    parser.add_argument("--grade_only", action="store_true",
                        help="With --resume, regrade saved benchmark predictions without inference or journal repair.")
    parser.add_argument("--compare_profile", type=Path,
                        help="During HiddenBench replay, compare to the other profile’s replay JSON by scenario ID.")
    parser.add_argument("--excel", "--export_excel", dest="excel", action="store_true", help="Export the analysis workbook.")
    parser.add_argument("--result_file", type=Path, help="Explicit consolidated JSON path. Companion files share its stem.")
    parser.add_argument("--export_every", type=positive_int, default=1, help="Write full snapshots every N committed tasks.")
    parser.add_argument("--heartbeat_seconds", type=float, default=60, help="Heartbeat interval in seconds. Zero disables it.")


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def public_url(url: str | None) -> str:
    parts = urlsplit(url or "")
    return urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", ""))


def url_secrets(*urls):
    for url in urls:
        parts = urlsplit(url or "")
        if parts.password:
            yield unquote(parts.password)
        for _, value in parse_qsl(parts.query):
            yield value


def redactor(secrets):
    secrets = sorted({secret for secret in secrets if secret}, key=len, reverse=True)
    pattern = re.compile("|".join(re.escape(secret) for secret in secrets)) if secrets else None

    def redact(value):
        if isinstance(value, str) and pattern:
            return pattern.sub("[REDACTED]", value)
        if isinstance(value, dict):
            return {key: redact(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [redact(item) for item in value]
        return value

    return redact


def identity(task: dict) -> dict:
    metadata = {
        key: task.get(key)
        for key in (
            "description", "prompt_stub", "function_name", "tests", "evaluation_tests",
            "setup_code", "reference_code", "evalplus_version", "release_hash", "atol",
        )
    }
    if "dataset" in task:
        metadata = task
    return {
        "split": task["split"],
        "task_id": task["task_id"],
        "benchmark_id": task.get("benchmark_id"),
        "sha256": hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest(),
    }


def atomic_write(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        writer(temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        temporary.replace(path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, data) -> None:
    atomic_write(path, lambda temp: temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"))


CALL_PHASES = {
    "format_repair": "finalization", "vote_pre": "voting", "vote_post": "voting",
    "debate_initial": "worker", "debate_final": "collaboration", "consensus": "aggregation",
    "reflection": "extra_processing", "verification": "extra_processing",
    "error_correction": "extra_processing", "router_decision": "routing",
}


class TracedClient:
    def __init__(self, client, component: str) -> None:
        self.client = client
        self.component = component
        self.calls: list[dict] = []
        self.lock = Lock()

    def call(self, *, system_prompt: str, user_prompt: str, model: str, **options) -> dict:
        trace = CURRENT.get()
        stage, agent = NODE.get()
        clock = time.perf_counter()
        request = {"model": model, "system_prompt": system_prompt, "user_prompt": user_prompt, **options}
        with self.lock:
            call_id = f"{self.component}-{len(self.calls) + 1}"
            if trace:
                call_id = f"{trace.fields['task_attempt']}/{call_id}"
            call = {
                "output_attempt": getattr(trace, "output_attempt", 1),
                "call_id": call_id, "component": self.component, "started_utc": now(),
                "request": request, "stage_name": stage, "agent_name": agent,
                "backend": self.client.__class__.__name__,
                "attribution": CALL_PHASES.get(stage, "unattributed"),
                "tier": LOCAL_MODELS[model].tier if model in LOCAL_MODELS else None,
                "parameter": getattr(self.client, "generation_parameters", {
                    "max_tokens": getattr(self.client, "max_tokens", None),
                    "temperature": getattr(self.client, "temperature", None),
                }),
                "prompt_chars": len(system_prompt) + len(user_prompt), "message_count": 2,
                "prompt_sha256": hashlib.sha256(journals.json_line(request)).hexdigest(),
                "http_attempts": [],
            }
            if trace and trace.run.settings.get("matched"):
                settings = trace.run.settings
                role = "scheduler" if self.component == "router" else "worker"
                slot = ("LAS" if role == "scheduler" else agent.removeprefix("debate_agent_")
                        if agent.startswith("debate_agent_") else "A")
                planned = settings["las_model" if role == "scheduler" else "model"]
                assigned = planned if role == "scheduler" else trace.slots[slot]
                if model != assigned:
                    raise BindingError("Call disagrees with planned slot")
                ordinal = 1 + sum(c["stage_name"] == stage and c["agent_name"] == agent for c in self.calls)
                call_id = f"{trace.run.run_id}/{trace.fields['evaluation_index']}/{stage}/{agent}/{ordinal}"
                call["parameter"].pop("max_tokens", None)
                call.update(call_id=call_id, slot_id=slot, configured_model=planned, planned_model=planned,
                            assigned_model=assigned, role_class=role, execution_id=PARENT.get(),
                            task_attempt_id=trace.fields["task_attempt"], repair_of=getattr(trace, "repair_of", None),
                            deployment_id=settings["matched"]["deployments"][assigned]["deployment_id"])
                old = trace.run.prior_calls.get(call_id)
                if old:
                    if old["prompt_sha256"] != call["prompt_sha256"] or old["assigned_model"] != assigned:
                        raise BindingError("Interrupted request changed")
                    if "response" in old:
                        self.calls.append(old)
                        trace.event("reused_call", call_id=call_id, original_attempt=old["task_attempt_id"])
                        return dict(old, output_text=old["response"], latency_sec=old["wall_sec"],
                                    _trace_call_id=call_id)
                    call["prior_work"] = old["prior_work"]
            self.calls.append(call)
        if trace:
            settings = trace.run.settings
            prefix = "las_" if self.component == "router" else ""
            endpoint = next((settings.get(prefix + name + "_base_url") for name in ("local", "anthropic", "ark")
                             if settings.get(prefix + name + "_base_url")
                             and name in call["backend"].lower()), None)
            binding = settings.get(prefix + "binding")
            if self.component == "workflow" and "worker_bindings" in settings:
                binding = {**binding, **settings["worker_bindings"][model]}
                call["planned_model"] = settings["model"]
                endpoint = binding["endpoint"]
            if settings.get("matched"):
                call["served_model"] = None
                call["timeout"] = settings["matched"]["read_timeout_s"]
            elif binding:
                call.update(served_model=binding["served_model"], tier=binding["tier"], timeout=binding["timeout"])
            call["endpoint_sha256"] = hashlib.sha256(endpoint.encode()).hexdigest() if endpoint else None
            call["backend"] = settings.get(prefix + "llm_api", call["backend"])
        with span("llm.generate", "llm_call", call_id=call["call_id"], model=model) as attributes:
            call["span_id"] = PARENT.get()
            parent_call = CALL.get()
            call["parent_call_id"] = parent_call[1]["call_id"] if parent_call else None
            context = (trace, call, {})
            token = CALL.set(context if trace else None)
            if trace:
                trace.event("llm_call_started", call=call, call_id=call["call_id"])
            try:
                response = self.client.call(**request)
            except BindingError as exc:
                call.update(error=str(exc), ok=False, failure_category="model_binding", **exc.observation)
                raise
            except UncertainDelivery as exc:
                call.update(error=str(exc), ok=False, failure_category="delivery_unknown")
                raise
            except BaseException as exc:
                call.update(error=f"{type(exc).__name__}: {exc}", ok=False,
                            failure_category="interrupted" if isinstance(exc, KeyboardInterrupt) else "client_exception")
                raise
            else:
                usage = response.get("provider_usage")
                call.update(
                    response=response.get("output_text", ""), usage=response.get("usage"),
                    provider_usage=usage, ok=response.get("ok"), error=response.get("error"),
                    finish_reason=response.get("finish_reason"), http_status=response.get("http_status"),
                    reported_model=response.get("reported_model"), response_id=response.get("response_id"),
                    parameter=response.get("parameters", call["parameter"]),
                    message_count=response.get("message_count", call["message_count"]),
                    retry_waits=response.get("retry_waits", []), channel=response.get("channel"),
                    api_fee=response.get("api_fee"), ttft_seconds=None,
                    reasoning_only=response.get("reasoning_only"), failure_category=response.get("failure_category"),
                )
                if trace and trace.run.settings.get("matched"):
                    call["served_model"] = response.get("reported_model")
                response["_trace_call_id"] = call["call_id"]
                return response
            finally:
                finish_http_attempts(context)
                CALL.reset(token)
                call["finished_utc"] = now()
                call["wall_sec"] = time.perf_counter() - clock
                call["response_chars"] = len(call.get("response") or "")
                call["response_sha256"] = hashlib.sha256(call["response"].encode()).hexdigest() if "response" in call else None
                call["attempts"] = len(call["http_attempts"]) or None
                call["retries"] = call["attempts"] - 1 if call["attempts"] is not None else None
                tokens = (call.get("provider_usage") or {}).get("output_tokens")
                call["completion_tokens_per_call_second"] = tokens / call["wall_sec"] if tokens is not None and call["wall_sec"] else None
                if not call.get("failure_category"):
                    error = (call.get("error") or "").lower()
                    finish = call.get("finish_reason")
                    if finish in {"length", "max_tokens", "max_output_tokens"}:
                        call["failure_category"] = "generation_limit"
                    elif "context" in error and ("length" in error or "window" in error):
                        call["failure_category"] = "context_limit"
                    elif call.get("reasoning_only"):
                        call["failure_category"] = "reasoning_only"
                    elif not call["response_chars"] and (call.get("ok") or "no answer text" in error):
                        call["failure_category"] = "empty_response"
                    elif not call.get("ok"):
                        call["failure_category"] = "provider_error"
                attributes["_status"] = "ok" if call.get("ok") else "error"
                if trace:
                    trace.event("llm_call", call=call, call_id=call["call_id"])


def associate_calls(calls: list[dict], stages: list[dict]) -> None:
    by_id = {call["call_id"]: call for call in calls}
    for row in stages:
        workflow_call = by_id.get(row.get("workflow_call_id"))
        if workflow_call:
            workflow_call["stage_index"] = row["stage_index"]
        router_call = by_id.get(row.get("router_call_id"))
        if router_call:
            router_call.update(stage_index=row["stage_index"], source_stage=row["stage_name"],
                               source_agent=row["agent_name"])


def execution_info(rows: list[dict], calls: list[dict]) -> dict:
    debate_stages = {"debate_initial", "debate_final"}
    observed = {}
    workers = set()
    rounds = set()
    for row in rows:
        stage, agent = row["stage_name"], row["agent_name"]
        if stage == "pipeline_error":
            continue
        node = stage if stage == "final_output_unit" else agent
        observed[node] = row["model"] if row.get("workflow_call_id") else None
        if stage in debate_stages:
            workers.add(agent)
            rounds.add(stage)
    router = next((call for call in calls if call["component"] == "router"), None)
    if router:
        observed["las_router"] = router["request"]["model"]

    producer = rows[-1] if rows else {}
    final_node = producer.get("stage_name")
    if final_node == "final_output_unit":
        source = (producer["route_source_stage"], producer["route_source_agent"])
        producer = next((row for row in reversed(rows) if (row["stage_name"], row["agent_name"]) == source), {})
        if producer.get("stage_name") == "consensus":
            chosen = producer.get("selected_agent")
            producer = next((row for row in reversed(rows) if row["stage_name"] == "debate_final"
                             and row["agent_name"] == f"debate_agent_{chosen}"), producer)
    return {
        "collaboration_mode": "debate", "observed_rounds": len(rounds),
        "allocated_workers": 3, "participating_workers": sorted(workers),
        "observed_nodes": observed, "total_observed_nodes": len(observed),
        "stage_invocations": len(rows), "final_node": final_node,
        "final_source_agent": producer.get("agent_name"), "final_source_model": producer.get("model"),
    }


def grade_outcome(score):
    if score.get("execution_error"):
        return "execution_error"
    if score.get("evaluation_error"):
        return "evaluation_error"
    if score["correct"] is None:
        return "pending"
    if type(score["correct"]) is not bool or type(score["valid_answer"]) is not bool or (
            score["correct"] and not score["valid_answer"]):
        raise ValueError("Inconsistent grade")
    if not score["valid_answer"]:
        return "invalid"
    return "correct" if score["correct"] else "incorrect"


def run_signature(settings, items):
    return hashlib.sha256(json.dumps([settings, items], sort_keys=True).encode()).hexdigest()


def grade_binding(record, release_hash, metric, version):
    """Bind a matched grade to the native release and the one sealed attempt."""
    if not release_hash or not version:
        raise ValueError("Missing grade provenance")
    return dict(reference_ref=[release_hash, record["source_id"]], metric=metric,
                task_attempt_id=record["task_attempt"], artifact_hash=record["artifact_hash"],
                parser_version=version, scorer_version=version)


def policy_binding(settings):
    if not settings.get("math_code_policy"):
        return {}
    return {key: settings[key] for key in ("math_code_policy", "grader_version", "sandbox")}


def check_grade_binding(row, expected):
    # JSON equality must distinguish integer task IDs from booleans and floats.
    for field, value in expected.items():
        if field not in row or artifact_digest(row[field]) != artifact_digest(value):
            raise ValueError(f"Inconsistent grade provenance: {field}")


def validate_saved_grade(row, record, settings, signature, source_hash, release_hash):
    if (type(row["task_id"]) not in (str, int) or row["split"] != record["split"]
            or row["task_id"] != record["task_id"] or row["source_sha256"] != source_hash
            or row["signature"] != signature or row.get("artifact_hash") != record.get("artifact_hash")
            or row.get("task_attempt_id") != record["task_attempt"]):
        raise ValueError("Stale or foreign grade")
    if settings.get("matched"):
        if record["grade"].get("evaluation_status") != "pending":
            raise ValueError("Unexpected grade for a terminal method failure")
        expected = grade_binding(record, release_hash, settings["matched"]["rule"]["primary_metric"],
                                 settings["adapter_sha256"])
        expected.update(complete=row["score"].get("valid_answer"),
                        extracted_answer=row["score"].get("parsed_prediction", record["summary"]["final_code"]))
        if settings.get("choice_policy"):
            expected["choice_policy"] = settings["choice_policy"]
        expected.update(policy_binding(settings))
        if settings.get("math_code_policy") and settings["dataset"] in PLUS_NAMES:
            check_grade_binding(row["score"], dict(executed_sha256=record["output_attempts"][-1]["artifact_sha256"]))
        check_grade_binding(row, expected)
    if grade_outcome(row["score"]) not in ("correct", "incorrect", "invalid"):
        raise ValueError("Unresolved grade in completed grade journal")


class RunArtifacts:
    def __init__(self, args, secrets=()) -> None:
        self.redact = redactor(secrets)
        self.evidence_filters = {}
        self.dataset = args.dataset
        self.matched = getattr(args, "matched", None)
        self.settings: dict = {}
        self.items: list[dict] = []
        self.indices = {}
        self.resume = args.resume
        self.excel = args.excel
        self.export_every = args.export_every
        self.period = args.heartbeat_seconds
        self.records: dict[tuple, dict] = {}
        self.previous, self.prior_calls = {}, {}
        self.guard = RLock()
        self.activity = {}
        self.stop = Event()
        self.heartbeat = None
        self.opened_at = now()
        self.started = time.monotonic()
        self.status = "initializing"
        self.configured = False
        self.last_commit = None
        self.router_snapshot = None
        self.device = None
        self.dataset_release_hashes = []
        self.initial_rng = random.getstate()
        self.resume_history = []
        self.uncommitted = None
        self.console_enabled = True
        if args.resume and args.overwrite:
            raise ValueError("--resume and --overwrite cannot be combined.")
        if not math.isfinite(self.period) or self.period < 0:
            raise ValueError("--heartbeat_seconds must be finite and nonnegative.")
        if self.excel:
            try:
                import openpyxl  # noqa: F401
            except ImportError as exc:
                raise RuntimeError('Excel output requires: pip install -e ".[excel]"') from exc
        label = re.sub(r"[^A-Za-z0-9._-]+", "_", args.run_name or "").strip("._-")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        self.run_id = args.resume or (getattr(args, "matched", None) or {}).get("run_id") or stamp + (f"_{label}" if label else "")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", self.run_id):
            raise ValueError("--resume must be a run ID, without directory components.")
        result = args.result_file.resolve() if args.result_file else None
        if result and result.suffix != ".json":
            raise ValueError("--result_file must end in .json.")
        root = Path(args.output_dir).resolve()
        labeled = root if root.name == args.dataset else root / args.dataset
        if self.resume and (root / args.dataset / self.run_id / "run_config.json").exists():
            labeled = root / args.dataset
        self.path = result.parent if result else labeled / self.run_id
        self.stem = result.stem if result else "experiment"
        if result and self.stem == "run_config":
            raise ValueError("--result_file cannot be named run_config.json.")
        self.config_path = self.path / "run_config.json"
        self.heartbeat_index = 0
        self.journal_paths = {kind: self.file(f"{kind}.jsonl") for kind in ("tasks", "events", "spans", "heartbeat")}

    def file(self, suffix):
        return self.path / f"{self.stem}.{suffix}"

    def __enter__(self):
        if self.resume and not self.config_path.is_file():
            raise FileNotFoundError(f"No saved run configuration at {self.config_path}. Check --dataset and --output_dir.")
        self.path.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.lock = journals.open_writer_lock(self.path / ".run.lock")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.experiment_lock = journals.open_writer_lock(self.file("lock"))
            fcntl.flock(self.experiment_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not self.resume and (self.config_path.exists() or self.file("json").exists()
                                    or any(path.exists() and path.stat().st_size for path in self.journal_paths.values())
                                    or self.file("grades.jsonl").exists()):
                raise FileExistsError(f"Run output already exists at {self.path}. Use --resume or choose another directory.")
            if self.resume:
                saved = json.loads(self.config_path.read_text())
                if saved["run_id"] != self.run_id or saved.get("result_stem", "experiment") != self.stem:
                    raise ValueError("Run ID or result filename differs from the saved run.")
            self.file("log").touch()
            for name, path in self.journal_paths.items():
                if name == "tasks":
                    if not self.resume:
                        path.touch()
                    continue  # Preserve detection of runs created before the task journal existed.
                rows, _ = journals.recover(path, repair=True, keep=name == "heartbeat")
                if name == "heartbeat" and rows:
                    self.heartbeat_index = rows[-1]["heartbeat_index"] + 1
                if name != "heartbeat" or self.period:
                    path.touch()
            journals.sync_directory(self.path)
            self.log(f"{'Resuming' if self.resume else 'Starting'} {self.run_id} | output: {self.path}")
            if not self.resume:
                self.refresh_progress()
                self.refresh_snapshot()
            if self.period:
                self.write_heartbeat("startup")
                self.heartbeat = Thread(target=self.heartbeat_loop, name="run-heartbeat", daemon=True)
                self.heartbeat.start()
            return self
        except BaseException:
            if hasattr(self, "experiment_lock"):
                self.experiment_lock.close()
            self.lock.close()
            raise

    def validate_record(self, record, selected):
        item = record["item"]
        key = (item["split"], item["task_id"])
        summary = record["summary"]
        if (type(key[1]) not in (str, int) or key in self.records or selected.get(key) != item
                or summary["run_id"] != self.run_id or summary["dataset"] != self.dataset
                or summary["split"] != key[0] or type(summary["task_id"]) is not type(key[1])
                or summary["task_id"] != key[1]):
            raise ValueError("Duplicate or unexpected task in inference journal")
        if "output_attempts" in record:
            if (record["run_id"] != self.run_id or record["split"] != key[0]
                    or type(record["task_id"]) is not type(key[1]) or record["task_id"] != key[1]):
                raise ValueError("Inconsistent prediction identity")
            attempts = record["output_attempts"]
            if "artifact_hash" in record and (not attempts or record["artifact_hash"] != artifact_digest(attempts[-1])):
                raise ValueError("Sealed artifact changed")
            if (not attempts or [a["index"] for a in attempts] != list(range(1, len(attempts) + 1))
                    or attempts[-1]["prediction"] != summary["final_code"]
                    or attempts[-1]["retry_scheduled"] or any(not a["retry_scheduled"] for a in attempts[:-1])):
                raise ValueError("Inconsistent output attempt history")
        return key

    def configure(self, settings, tasks):
        self.settings = settings
        # Evidence is visible only to the assigned holder. Omit it from every journal and derived sink.
        self.evidence_filters = {
            (t["split"], t["task_id"]): redactor(line for fact in t["facts"] for line in fact.splitlines())
            for t in tasks if "facts" in t
        }
        self.dataset_release_hashes = sorted({task["release_hash"] for task in tasks if task.get("release_hash")})
        if settings.get("matched"):
            if len(self.dataset_release_hashes) != 1 or any(not t.get("release_hash") for t in tasks):
                raise ValueError("Matched tasks require one native release")
            settings["release_hash"] = self.dataset_release_hashes[0]
        self.items = [identity(task) for task in tasks]
        self.indices = {(item["split"], item["task_id"]): index for index, item in enumerate(self.items)}
        journal = self.journal_paths["tasks"]
        checkpoint = self.file("checkpoint.json")
        if (len(self.indices) != len(tasks) or any(type(t["task_id"]) not in (str, int) for t in tasks)):
            raise ValueError("Duplicate or invalid selected item")
        if self.resume:
            saved = json.loads(self.config_path.read_text())
            if saved["settings"] != self.settings or saved["selected_items"] != self.items:
                raise ValueError("Saved inputs or settings differ. Re-run with the original flags, dataset and checkpoint.")
            self.opened_at = saved["timestamp_utc"]
            self.resume_history = saved.get("resume_history", []) + [{"resumed_at": now()}]
            if checkpoint.exists():
                state = json.loads(checkpoint.read_text())
                if state["resume_signature"] != self.signature():
                    raise ValueError("Saved checkpoint resume signature differs.")
                self.initial_rng = state["initial_rng_state"]
                self.router_snapshot = state.get("router_snapshot")
            if journal.exists():
                records, _ = journals.recover(journal, repair=True)
            elif saved.get("result_stem"):
                raise FileNotFoundError(f"The authoritative task journal is missing: {journal}")
            else:
                records = [json.loads(path.read_text()) for key in self.indices if (path := self.record_path(key)).exists()]
                atomic_write(journal, lambda path: path.write_bytes(b"".join(journals.json_line(row) for row in records)))
            if saved.get("result_stem") and records and settings.get("checkpoint") and not self.router_snapshot:
                raise ValueError("The saved LAS run is missing its router snapshot identity.")
            attempts = set()
            selected = {key: self.items[i] for key, i in self.indices.items()}
            for record in records:
                if record.get("task_attempt") in attempts:
                    raise ValueError("Invalid task ID or reused attempt")
                if record.get("task_attempt"):
                    attempts.add(record["task_attempt"])
                key = self.validate_record(record, selected)
                with self.guard:
                    self.records[key] = record
                if not self.record_path(key).exists():
                    write_json(self.record_path(key), record)
                if not self.record_path(key).with_suffix(".csv").exists():
                    self.export_task(key, record)
            self.recover_work()
            if settings.get("matched"):
                self.previous, self.prior_calls = journals.interrupted_calls(self.journal_paths["events"], self.records)
            self.last_commit = records[-1].get("committed_at") if records else None
            rng = records[-1].get("rng_state", self.initial_rng) if records else self.initial_rng
            random.setstate((rng[0], tuple(rng[1]), rng[2]))
        else:
            journal.touch()
            journals.sync_directory(self.path)
        write_json(self.config_path, {
            **self.settings, "run_id": self.run_id, "timestamp_utc": self.opened_at,
            "output_dir": str(self.path), "settings": self.settings, "selected_items": self.items,
            "result_stem": self.stem, "resume_history": self.resume_history,
        })
        self.log("Effective settings " + json.dumps(self.settings))
        with self.guard:
            self.configured = True
            self.status = "running"
        self.refresh_progress()
        self.refresh_snapshot()

    def signature(self):
        return run_signature(self.settings, self.items)

    def save_router(self, write_weights, load_weights, *, snapshots=None):
        from las_mbpp.checkpoints import checkpoint_identity

        path = self.file("router.pth")
        checkpoint = self.settings.get("checkpoint", {})
        key = checkpoint.get("sha256") or checkpoint.get("state_sha256")
        shared = snapshots.get(key) if snapshots is not None and key else None
        if self.router_snapshot is not None:
            actual = checkpoint_identity(path, 0)
            if actual["sha256"] != self.router_snapshot["sha256"]:
                raise ValueError(f"Saved router snapshot has a different SHA-256: {path}")
            load_weights(path)
        else:
            # Save once per effective gate, including when an earlier cell was resumed.
            if shared and not path.exists():
                source, digest = shared
                os.link(source, path)
                journals.sync_directory(path.parent)
                data = checkpoint_identity(path, 0)
                if data["sha256"] != digest:
                    raise ValueError("Campaign router snapshot changed")
            else:
                atomic_write(path, write_weights)
                data = checkpoint_identity(path, 0)
            self.router_snapshot = {"file": path.name, "sha256": data["sha256"], "bytes": data["bytes"]}
        if key and snapshots is not None:
            snapshots.setdefault(key, (path, self.router_snapshot["sha256"]))
        self.log("Router snapshot " + json.dumps(self.router_snapshot))
        self.refresh_progress()
        self.refresh_snapshot()

    def __exit__(self, exc_type, exc, tb):
        with self.guard:
            self.status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed" if exc_type else "completed"
        try:
            self.stop.set()
            if self.heartbeat:
                self.heartbeat.join()
                self.write_heartbeat("exit")
            if exc_type:
                self.log(f"Interrupted or failed: {exc_type.__name__}: {exc}", "ERROR")
                self.log("".join(traceback.format_exception(exc_type, exc, tb)).rstrip(), "DEBUG")
            else:
                self.log(f"Finished {self.run_id} | output: {self.path}")
            if self.configured or not self.resume:
                if exc_type and self.configured:
                    self.recover_work()
                self.refresh_progress()
                self.refresh_snapshot()
                self.log("Final metrics " + json.dumps({
                    key: self.summary[key] for key in ("completed_tasks", "correct_tasks", "accuracy")
                }))
        except Exception as export_error:
            if exc_type is None:
                raise
            self.log(f"Final export failed: {export_error}", "ERROR")
        finally:
            self.experiment_lock.close()
            self.lock.close()

    def log(self, message, level="INFO"):
        line = f"{now()} {level} {self.redact(message)}"
        with self.guard:
            with self.file("log").open("a", encoding="utf-8") as log:
                log.write(line + "\n")
            if level != "DEBUG":
                if self.console_enabled:
                    try:
                        print(line, flush=True)
                    except BrokenPipeError:
                        self.console_enabled = False
                with (self.path / "run.log").open("a", encoding="utf-8") as log:
                    log.write(line + "\n")

    def redact_task(self, record):
        # The protected matched campaign (mode 0700) must retain exact outputs for
        # replay, even if an answer quotes part of a worker's own evidence.
        if self.settings.get("matched"):
            return self.redact(record)
        hide = self.evidence_filters.get((record.get("split"), record.get("task_id")))
        return self.redact(hide(record) if hide else record)

    def emit(self, record):
        row = self.redact_task(record)
        with self.guard:
            journals.append(self.journal_paths["events"], row)
            if row["event"] in {"llm_call_started", "llm_call", "task_started", "task_saved",
                               "router_decision", "round", "stage_result", "task_error", "task_interrupted"}:
                self.log(json.dumps(row, ensure_ascii=False), "DEBUG")
            if row["event"] == "llm_call" and row["call"].get("failure_category") in {"generation_limit", "context_limit"}:
                self.log(f"{row['call']['failure_category']} on {row['call_id']}", "WARNING")
        return row

    def emit_span(self, record):
        row = self.redact_task({"schema_version": 1, **record})
        with self.guard:
            journals.append(self.journal_paths["spans"], row)
        return row

    @contextmanager
    def task(self, task):
        key = (task["split"], task["task_id"])
        trace = TaskTrace(self, task, self.indices[key])
        trace.slots = task.get("debate_models")
        trace.fields.update(previous_attempt_id=self.previous.get(key), source_id=task.get("source_id", task["task_id"]))
        token = CURRENT.set(trace)
        with self.guard:
            self.activity[trace.fields["task_attempt"]] = {**trace.fields, "spans": {}}
        trace.event("task_started", planned_slots=trace.slots, observation_sha256=task.get("observation_sha256"))
        try:
            with span("evaluation.sample", "sample"):
                yield trace
        except BaseException as exc:
            trace.event("task_interrupted" if isinstance(exc, KeyboardInterrupt) else "task_error",
                        error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            trace.cpu_seconds = time.process_time() - trace.cpu
            with self.guard:
                self.activity.pop(trace.fields["task_attempt"], None)
            CURRENT.reset(token)

    def active_span(self, record):
        with self.guard:
            self.activity[record["task_attempt"]]["spans"][record["span_id"]] = record

    def inactive_span(self, record):
        with self.guard:
            self.activity[record["task_attempt"]]["spans"].pop(record["span_id"], None)

    def heartbeat_loop(self):
        deadline = self.started + self.period
        while not self.stop.wait(max(0.0, deadline - time.monotonic())):
            try:
                self.write_heartbeat("interval")
            except Exception as exc:
                self.log(f"Heartbeat write failed: {exc}", "ERROR")
            elapsed = time.monotonic() - deadline
            deadline += self.period * max(1, math.floor(elapsed / self.period) + 1)

    def write_heartbeat(self, trigger):
        with self.guard:
            active = []
            clock = time.perf_counter_ns()
            for item in list(self.activity.values())[:20]:
                latest = max(item["spans"].values(), key=lambda row: row["start_monotonic_ns"], default=None)
                active.append({
                    "task_id": item["task_id"], "split": item["split"], "task_attempt": item["task_attempt"],
                    "active_stage": latest["name"] if latest else None,
                    "active_stage_seconds": (clock - latest["start_monotonic_ns"]) / 1e9 if latest else None,
                })
            last = next(reversed(self.records.values()), None)
            current = active[0] if active else {}
            journals.append(self.journal_paths["heartbeat"], {
                "schema_version": 1, "event": "run_heartbeat", "trigger": trigger, "timestamp": now(),
                "run_id": self.run_id, "heartbeat_index": self.heartbeat_index, "phase": "evaluation",
                "status": self.status, "elapsed_seconds": time.monotonic() - self.started,
                "completed_tasks": len(self.records), "planned_tasks": len(self.items) if self.configured else None,
                "failed_tasks": sum(task["summary"]["final_is_correct"] is False for task in self.records.values()),
                "last_committed_task_id": last["item"]["task_id"] if last else None,
                "last_commit_at": self.last_commit, "in_flight_count": len(self.activity), "active_tasks": active,
                "active_task_id": current.get("task_id"), "task_attempt": current.get("task_attempt"),
                "active_stage": current.get("active_stage"), "active_stage_seconds": current.get("active_stage_seconds"),
            })
            self.heartbeat_index += 1

    def record_path(self, key: tuple) -> Path:
        split, task_id = key
        return self.path / split / f"task_{quote(str(task_id), safe='')}.json"

    def completed(self, task: dict) -> bool:
        return (task["split"], task["task_id"]) in self.records

    def export_task(self, key, record) -> None:
        atomic_write(self.record_path(key).with_suffix(".csv"), lambda temp: pd.DataFrame(record["stages"]).to_csv(temp, index=False))

    def save(self, task, rows, final, code, calls, elapsed, extra, trace) -> None:
        key = (task["split"], task["task_id"])
        if key not in self.indices or key in self.records:
            raise ValueError("Foreign or duplicate task commit")
        associate_calls(calls, rows)
        attempts = extra.pop("output_attempts", [])
        score = extra.pop("score", None)
        status = final["exec_status"]
        if not code.strip() or status in {"Compilation failed.", "Pipeline execution error."}:
            outcome = "invalid"
        elif final["passed_all"]:
            outcome = "correct"
        else:
            outcome = "incorrect"
        if score is not None:
            outcome = grade_outcome(score)
        timings = {}
        for entry in trace.spans:
            if entry.get("inclusive_seconds") is not None:
                timings[entry["name"]] = timings.get(entry["name"], 0) + entry["inclusive_seconds"]
        final_call_id = rows[-1].get("workflow_call_id") if rows else None
        if rows and rows[-1].get("stage_name") == "final_output_unit":
            source = rows[-1]
            selected = next((row for row in reversed(rows) if row["stage_name"] == source["route_source_stage"]
                             and row["agent_name"] == source["route_source_agent"]), {})
            if selected.get("stage_name") == "consensus":
                agent = f"debate_agent_{selected['selected_agent']}"
                selected = next((row for row in reversed(rows) if row["stage_name"] == "debate_final"
                                 and row["agent_name"] == agent), selected)
            final_call_id = selected.get("workflow_call_id")
        if attempts:
            final_call_id = attempts[-1].get("producer_call_id", final_call_id)
        raw_response = next((call.get("response") for call in calls if call["call_id"] == final_call_id), None)
        summary = {
            "sample_wall_seconds": timings.get("evaluation.sample", elapsed),
            "task_seconds": timings.get("graph.execute"),
            "graph_seconds": timings.get("graph.execute"),
            "scoring_seconds": timings.get("evaluation.final_scoring"),
            "final_base_evaluation_seconds": final.get("eval_latency_sec"),
            "reference_preparation_seconds": task.get("reference_preparation_seconds"),
            "process_cpu_seconds": trace.cpu_seconds,
            "event_sink_seconds": trace.sink_seconds,
            "extraction_status": "missing" if not code.strip() else "invalid" if outcome == "invalid" else "extracted",
            "extraction_method": "python_code_block_or_source",
            "grader_method": "native_python",
            "answer_reuse_count": sum(event["event"] == "reuse_validated_answer" for event in trace.events),
            "node_failures": sum(event["event"] == "node_execution" and event.get("status") != "ok" for event in trace.events),
            **call_metrics(calls),
            "run_id": self.run_id, "dataset": self.settings["dataset"], "split": key[0], "task_id": key[1],
            "benchmark_id": task.get("benchmark_id"), "function_name_from_tests": task["function_name"],
            "final_is_correct": outcome == "correct", "outcome": outcome,
            "tests_passed": final["pass_count"], "tests_total": final["total_count"],
            "final_exec_status": status, "final_code": code,
            "final_route_action": rows[-1].get("route_action", "") if rows else "",
            "task_wall_sec": elapsed, "logical_calls": len(calls),
            "known_attempts": sum(call.get("attempts") or 0 for call in calls),
            "calls_with_unknown_attempts": sum(call.get("attempts") is None for call in calls),
            "task_csv": str(self.record_path(key).with_suffix(".csv")),
            **extra,
        }
        for field in ("input_tokens", "output_tokens", "total_tokens"):
            summary[field] = summary["measured_" + field]
        if score is not None:
            checked = attempts[-1]
            summary.update(policy_binding(self.settings))
            format_valid = (None if checked["execution_error"] else score["valid_answer"] if task.get("vote_mode") == "strict"
                            else not checked["output_format_error"])
            summary.update(tests_passed=None, tests_total=None, format_valid=format_valid,
                           vote_mode=task.get("vote_mode"), final_is_correct=score["correct"], valid_answer=score["valid_answer"],
                           grader_method=self.settings.get("math_grader", task["dataset"]),
                           extraction_method="public_contract", format_retries=len(attempts) - 1,
                           extraction_status="unavailable" if format_valid is None else "extracted" if format_valid else "invalid")
        record = self.redact_task({
            **({"output_attempts": attempts} if score is not None else {}),
            **trace.fields, "schema_version": 1, "committed_at": now(), "rng_state": random.getstate(),
            "summary": summary, "task_description": task["description"], "raw_response": raw_response,
            "events": trace.events, "spans": trace.spans,
            "grade": score if score is not None else {
                "correct": outcome == "correct", "outcome": outcome, "method": summary["grader_method"],
                "execution_status": status, "failure_stage": rows[-1]["stage_name"] if rows and outcome != "correct" else None,
                **extra,
            },
            "reference_answer": task.get("reference_code") if "evaluation_tests" not in task else None,
            "final_evaluation": final,
            "stages": rows, "calls": calls,
            "execution": {
                **execution_info(rows, calls), "selected_worker_model": self.settings.get("model"),
                "selected_router_model": self.settings.get("las_model"),
                "called_models": sorted({call["request"]["model"] for call in calls}),
            },
        })
        if score is not None:
            record["execution"]["allocated_workers"] = len(task.get("agents", "ABC"))
        if attempts:
            record.update(artifact_hash=artifact_digest(record["output_attempts"][-1]),
                          submitted_at=trace.events[0]["timestamp"], terminal_at=trace.events[-1]["timestamp"],
                          observation_sha256=task.get("observation_sha256"), planned_slots=trace.slots)
        record["item"] = identity(task)
        record["summary"]["run_id"] = self.run_id
        with self.guard:
            journals.append(self.journal_paths["tasks"], record)
            self.records[key] = record
            self.last_commit = record["committed_at"]
        trace.event("task_saved", outcome=outcome)
        write_json(self.record_path(key), record)
        self.export_task(key, record)
        self.refresh_progress()
        if len(self.records) % self.export_every == 0:
            self.refresh_snapshot()
        self.log(
            f"{key[0]}/{key[1]} {outcome} | calls={len(calls)} tokens={summary['total_tokens']} "
            f"wall={elapsed:.3f}s | {len(self.records)}/{len(self.items)} complete"
        )

    @staticmethod
    def retry_changed(task, record):
        from las_mbpp.validation_history import inspect_history

        return inspect_history(task, record)[0]["retry_path_changed"]

    def replay(self, tasks, compare_profile=None):
        """Reconstruct a selected cohort without loading a model or modifying its inference journal."""
        from las_mbpp.benchmarks import SELECTED_GRADES
        from las_mbpp.evaluation import grader_metadata, matched_grader
        from las_mbpp.validation_history import inspect_history
        from las_mbpp.releases import sha256
        from las_mbpp.scoring import grade_prediction

        if not self.resume or not tasks or any("dataset" not in t for t in tasks):
            raise ValueError("--grade_only requires --resume with a benchmark selection")
        source = self.journal_paths["tasks"]
        with self.file("lock").open("r") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            saved = json.loads(self.config_path.read_text())
            selected = {(t["split"], t["task_id"]): identity(t) for t in tasks}
            settings = saved["settings"]
            stamped = settings.get("math_code_policy")
            v2 = bool(settings.get("matched") and self.dataset in math_code_policy.TRACKS)
            if v2 and stamped is not None and stamped != math_code_policy.VERSION:
                raise ValueError("Unknown historical math/code policy")
            if (not stamped and self.dataset == "humaneval-plus"
                    and saved["selected_items"] != list(selected.values())
                    and all(t.get("prompt_stub") and t["description"].endswith(t["prompt_stub"]) for t in tasks)):
                # Pre-v2 releases already bound the exact public prompt in the
                # description. Only the redundant prompt_stub field was empty.
                selected = {(t["split"], t["task_id"]): identity(dict(t, prompt_stub="")) for t in tasks}
            if (saved["run_id"] != self.run_id or saved["result_stem"] != self.stem
                    or saved["settings"]["dataset"] != self.dataset
                    or saved["selected_items"] != list(selected.values()) or len(selected) != len(tasks)):
                raise ValueError("Replay selection differs from the original run")
            runtime = {}
            profile = saved["settings"].get("matched")
            if profile:
                if (not self.matched or any(self.matched.get(k) != profile.get(k)
                                            for k in ("protocol", "cohort", "method_variant", "gate_seed", "gate_revision",
                                                      "gate_sha256", "seed", "track", "condition", "operating_point",
                                                      "rule", "selection_sha256", "experiment_id"))):
                    raise ValueError("Replay matched protocol or identity changed")
                if self.dataset in choice_policy.TRACKS:
                    runtime.update(choice_policy=choice_policy.POLICY,
                                   original_choice_policy=saved["settings"].get("choice_policy"))
            method = self.dataset
            if self.dataset == "math500":
                method = "prm800k" if tasks[0].get("checker") else "math-verify"
                if saved["settings"].get("math_grader") != method:
                    raise ValueError("Replay math grader does not match the selected assets")
            digest = sha256(source)
            records, tail = journals.recover(source)
            if tail:
                raise ValueError("Incomplete journal tail. Resume the run to repair it before replay.")
            for record in records:
                if profile and not record.get("artifact_hash"):
                    raise ValueError("Missing sealed artifact hash")
                key = self.validate_record(record, selected)
                self.records[key] = record
            results = []
            # Standalone code grades follow submission order. PRM and planning follow the selection.
            cohort = tasks
            if self.dataset in PLUS_NAMES:
                runtime.update(grader_metadata(True))
                by_id = {(t["split"], t["task_id"]): t for t in tasks}
                cohort = [by_id[key] for key in self.records]
            if v2:
                if self.dataset == "math500" and method != "prm800k":
                    raise ValueError("Matched replay requires PRM800K")
                runtime.update(math_code_policy=math_code_policy.VERSION, original_math_code_policy=stamped,
                               **matched_grader(self.dataset, runtime))
            selected_grades = self.dataset in SELECTED_GRADES and method != "math-verify"
            prior_grades = {}
            if saved["settings"].get("matched"):
                self.settings, self.items = saved["settings"], saved["selected_items"]
                release_hash = tasks[0]["release_hash"]
                if self.settings.get("release_hash", release_hash) != release_hash:
                    raise ValueError("Replay release differs from the original run")
                self.dataset_release_hashes = [release_hash]
                pending = {k for k, row in self.records.items() if row["grade"].get("evaluation_status") == "pending"}
                prior_grades = {k: v["score"] for k, v in self.saved_grades(pending, digest).items()}
            for task in cohort:
                started = time.perf_counter()
                key = (task["split"], task["task_id"])
                row = self.records.get(key)
                if not row and not selected_grades:
                    continue
                attempts = row["output_attempts"] if row else []
                prediction = row["summary"]["final_code"] if row else None
                votes = attempts[-1]["votes"] if attempts else {"pre": [], "post": []}
                history = dict(requires_fresh_inference=False)
                verified = None
                if row and profile:
                    history, votes = inspect_history(task, row, limit=self.settings["format_retries"] + 1,
                                                     stamped=bool(stamped))
                    if v2 and history["decisions"]:
                        terminal = history["decisions"][-1]
                        verified = terminal["prediction"], terminal["reason"]
                    if self.dataset in choice_policy.ANSWERS:
                        prediction = row.get("raw_response")
                error = row["grade"].get("execution_error") if row else None
                if error and self.dataset in ("natural-plan-meeting", "medxpertqa-text", "travelplanner-sole"):
                    prediction = ""
                if any(history.get(k) for k in ("retry_path_changed", "gate_path_changed", "missing_evidence")):
                    if v2 and history["suppressed_repair"] and not history["missing_evidence"]:
                        # No later reply is reachable. Keep the earlier grade
                        # separate from both the original and comparative score.
                        history["diagnostic_grade"] = grade_prediction(task, None, verified=verified)
                        history["diagnostic_ordinal"] = terminal["ordinal"]
                    score = dict(valid_answer=None, correct=None, evaluation_status="incompatible_history")
                elif v2 and not row:
                    score = dict(valid_answer=None, correct=None, evaluation_status="missing_submission")
                elif error and (profile or not selected_grades):
                    score = row["grade"]
                else:
                    score = grade_prediction(task, prediction, votes, verified=verified)
                prior = prior_grades.get(key)
                results.append({"item": selected[key], "submitted": bool(row), "grade": score,
                                "grading_elapsed_s": time.perf_counter()-started,
                                "grade_changed": prior != score if prior is not None else None,
                                **history,
                                "method_status": error or ("submitted" if row else "missing"),
                                "summary": {"dataset": self.dataset, "format_retries": max(0, len(attempts) - 1),
                                            "vote_mode": task.get("vote_mode"),
                                            "grader_method": method, **policy_binding(runtime)}})
            metrics = benchmark_metrics(results, len(tasks)) if results else None
            if sha256(source) != digest:
                raise ValueError("Source journal changed during replay")
            output = self.file("replay.json")
            report = {"source": str(source), "source_sha256": digest, **self.provenance, **runtime,
                      "dataset": self.dataset, "release_hash": tasks[0].get("release_hash"), "grader_method": method,
                      "selected": len(tasks), "submitted": len(records), "graded": len(results),
                      "metrics": metrics, "grades": [
                          {k: v for k, v in row.items() if k != "summary"} for row in results
                      ]}
            if saved["settings"].get("matched"):
                metric = self.settings["matched"]["rule"]["primary_metric"]
                report.update(run_id=self.run_id, signature=self.signature(), metric=metric)
                for entry in report["grades"]:
                    if entry["submitted"]:
                        item = entry["item"]
                        record = self.records[item["split"], item["task_id"]]
                        entry.update(grade_binding(record, release_hash, metric, report["code_sha256"]))
                        entry.update(policy_binding(runtime))
                        if "choice_policy" in runtime:
                            entry["choice_policy"] = runtime["choice_policy"]
            if any(r["requires_fresh_inference"] or r.get("retry_path_changed") or r.get("missing_evidence")
                   for r in results):
                report["diagnostic_only"] = True
                report["metrics"]["complete_score"] = None
            if compare_profile:
                from las_mbpp.experiment_report import compare_profiles

                peer = compare_profile.read_bytes()
                report["comparison"] = compare_profiles(report, json.loads(peer))
                report["comparison"]["peer_sha256"] = hashlib.sha256(peer).hexdigest()
            if output.exists():
                prior = output.read_bytes()
                if json.loads(prior) != report:
                    prior_path = self.file(f"replay.{hashlib.sha256(prior).hexdigest()}.json")
                    if not prior_path.exists():
                        atomic_write(prior_path, lambda path: path.write_bytes(prior))
            write_json(output, report)
            if self.dataset in PLUS_NAMES:
                self.write_plus_reports(saved["settings"], saved["selected_items"], digest, replay=report)
            if any(row["grade"].get("evaluation_error") or row.get("diagnostic_grade", {}).get("evaluation_error")
                   for row in results):
                raise RuntimeError(f"Unresolved evaluation error. Review the saved grades at {output}")
            print(f"Replayed {len(records)} submissions for {len(tasks)} selected tasks at {output}")

    def saved_grades(self, pending, digest, *, repair=False):
        previous, tail = journals.recover(self.file("grades.jsonl"), repair=repair)
        if tail and not repair:
            raise ValueError("Incomplete grade journal. Resume before exporting.")
        grades = {}
        signature = self.signature()
        release_hash = self.settings.get("release_hash")
        if not release_hash and len(self.dataset_release_hashes) == 1:
            release_hash = self.dataset_release_hashes[0]
        for row in previous:
            key = (row["split"], row["task_id"])
            if key not in pending or key in grades:
                raise ValueError("Stale, duplicate or foreign grade")
            validate_saved_grade(row, self.records[key], self.settings, signature, digest, release_hash)
            grades[key] = row
        return grades

    def grade_pending(self, tasks):
        """Resume deferred grades against the immutable, complete inference journal."""
        from las_mbpp.releases import sha256
        from las_mbpp.scoring import grade_prediction

        pending = {(task["split"], task["task_id"]): task for task in tasks
                   if self.records[task["split"], task["task_id"]]["grade"].get("evaluation_status") == "pending"}
        if not pending and self.dataset not in PLUS_NAMES:
            if self.file("grades.jsonl").exists() and self.file("grades.jsonl").stat().st_size:
                raise ValueError("Stale grades without corresponding predictions")
            return
        source = self.journal_paths["tasks"]
        digest = sha256(source)
        path = self.file("grades.jsonl")
        if self.settings.get("math_code_policy"):
            from las_mbpp.validation_history import verify_attempts

            # Read back the durable bytes, including nonterminal attempts, before
            # handing any candidate to a checker (also on interrupted resumes).
            with source.open("rb") as stream:
                for record in self.records.values():
                    if stream.readline() != journals.json_line(record):
                        raise ValueError("Changed durable prediction")
                    if not verify_attempts(record, limit=self.settings["format_retries"] + 1, stamped=True):
                        raise ValueError("Missing sealed validation evidence")
                if stream.read(1):
                    raise ValueError("Unexpected extra submission")
        grades = self.saved_grades(pending, digest, repair=True)
        for key, task in pending.items():
            record = self.records[key]
            if key not in grades:
                started = time.perf_counter()
                sealed = record["output_attempts"][-1]
                if record.get("artifact_hash", artifact_digest(sealed)) != artifact_digest(sealed):
                    raise ValueError("Invalid sealed prediction")
                verified = None
                if self.settings.get("math_code_policy"):
                    verified = sealed["prediction"], sealed["output_format_error"]
                score = grade_prediction(task, record["summary"]["final_code"], sealed["votes"], verified=verified)
                row = dict(split=key[0], task_id=key[1], source_sha256=digest, signature=self.signature(),
                           score=self.redact(score), scoring_seconds=time.perf_counter() - started)
                if task.get("matched"):
                    metric = self.settings["matched"]["rule"]["primary_metric"]
                    row.update(grade_binding(record, task["release_hash"], metric, self.provenance["code_sha256"]))
                    row.update(policy_binding(self.settings))
                    if self.settings.get("choice_policy"):
                        row["choice_policy"] = self.settings["choice_policy"]
                    row.update(extracted_answer=score.get("parsed_prediction", sealed["prediction"]),
                               complete=score.get("valid_answer"))
                else:
                    row.update(artifact_hash=artifact_digest(sealed), task_attempt_id=record["task_attempt"],
                               scorer_version=self.provenance["code_sha256"])
                if score["correct"] is not None:
                    journals.append(path, row)
                    grades[key] = row
                else:
                    journals.append(self.file("grade_errors.jsonl"), row)
            else:
                row = grades[key]
            score = row["score"]
            record["grade"] = score
            record["summary"].update(
                outcome=grade_outcome(score), final_is_correct=score["correct"], valid_answer=score["valid_answer"],
                scoring_seconds=row["scoring_seconds"], source_sha256=digest,
                **{k: score[k] for k in ("evalplus_base_correct", "evalplus_plus_correct") if k in score},
            )
            write_json(self.record_path(key), record)
        if sha256(source) != digest:
            raise ValueError("Inference journal changed while grading")
        if self.dataset in PLUS_NAMES:
            self.write_plus_reports(self.settings, self.items, digest, grades=grades)
        if any(record["grade"].get("evaluation_error") for record in self.records.values()):
            raise RuntimeError("Unresolved evaluation error. Resume to grade saved predictions.")

    def write_plus_reports(self, settings, items, digest, *, grades=None, replay=None):
        """Project the same sealed submissions into two scores without invoking a grader."""
        from las_mbpp.experiment_report import plus_reports

        reports = plus_reports(self.run_id, settings, items, self.records, digest, grades or {}, replay)
        for name, report in reports.items():
            prefix = "replay." if replay is not None else ""
            write_json(self.file(f"{prefix}{name}.json"), report)

    @cached_property
    def provenance(self):
        packages = {"llm-as-scheduler-mbpp", "datasets", "torch", "transformers", "evalplus", "httpx", "openpyxl",
                    "pyarrow", "sympy", "pylatexenc", "math-verify", "huggingface-hub"}
        versions = {dist.metadata["Name"].lower(): dist.version for dist in importlib.metadata.distributions()
                    if dist.metadata.get("Name", "").lower() in packages}
        sources = Path(__file__).parent
        code = hashlib.sha256()
        for path in sorted(sources.rglob("*.py")):
            code.update(str(path.relative_to(sources)).encode())
            code.update(path.read_bytes())
        return {
            "environment": {"python": platform.python_version(), "platform": platform.platform(), "packages": versions},
            "code_sha256": code.hexdigest(),
            "prompt_source_sha256": hashlib.sha256((sources / "prompts.py").read_bytes()).hexdigest(),
        }

    def metadata(self):
        return {
            **self.provenance,
            "run_id": self.run_id, "started_at": self.opened_at, "settings": self.settings,
            "dataset": self.dataset, "planned_tasks": len(self.items) if self.configured else None,
            "grader": self.settings.get("math_grader", "native_python" if self.dataset in ("mbpp", "humaneval") else self.dataset),
            "device": self.device,
            "dataset_release_hashes": self.dataset_release_hashes,
            "selection_sha256": hashlib.sha256(journals.json_line(self.items)).hexdigest(),
            "router_snapshot": self.router_snapshot, "resume_history": self.resume_history,
            "output": {"result_file": str(self.file("json")), "export_every": self.export_every,
                       "export_excel": self.excel, "heartbeat_seconds": self.period},
        }

    def recover_work(self):
        # The event tail was repaired when the writer locks were acquired. Stream large logs.
        committed = {record.get("task_attempt") for record in self.records.values()}
        with self.journal_paths["events"].open("rb") as stream:
            self.uncommitted = uncommitted_work(map(json.loads, stream), committed)

    def refresh_progress(self):
        self.summary = summarize(list(self.records.values()), len(self.items) if self.configured else None)
        if self.uncommitted and self.uncommitted["task_attempts"]:
            self.summary["uncommitted_work"] = self.uncommitted
        metadata = self.metadata()
        write_json(self.file("summary.json"), {
            "schema_version": 1, "status": self.status, "metadata": metadata, "summary": self.summary,
        })
        last = next(reversed(self.records.values()), None)
        write_json(self.file("checkpoint.json"), {
            "schema_version": 1, "run_id": self.run_id, "completed_tasks": len(self.records),
            "last_committed_task_id": last["item"]["task_id"] if last else None,
            "last_committed_split": last["item"]["split"] if last else None,
            "last_commit_at": self.last_commit,
            "initial_rng_state": self.initial_rng,
            "latest_committed_rng_state": last.get("rng_state", self.initial_rng) if last else self.initial_rng,
            "resume_signature": self.signature(), "router_snapshot": self.router_snapshot,
        })
        if self.records:
            frame = pd.DataFrame([row["summary"] for row in self.ordered_records()])
            atomic_write(self.path / "summary.csv", lambda temp: frame.to_csv(temp, index=False))

    def ordered_records(self):
        return [self.records[key] for key in self.indices if key in self.records]

    def refresh_snapshot(self):
        records = self.ordered_records()
        report = {
            "schema_version": 1, "status": self.status, "metadata": self.metadata(),
            "summary": self.summary, "tasks": records,
        }
        write_json(self.file("json"), report)
        write_json(self.file("trace.json"), chrome_trace(
            [span for row in records for span in row.get("spans", [])], run_id=self.run_id,
        ))
        if self.excel:
            atomic_write(self.file("xlsx"), lambda path: workbook(path, report))
            if records:
                frame = pd.DataFrame([row["summary"] for row in records])
                excel = frame.apply(lambda column: column.map(excel_cell))
                atomic_write(self.path / "summary.xlsx", lambda temp: excel.to_excel(temp, index=False))
