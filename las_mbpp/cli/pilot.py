"""Run and audit the local LAS pilot selected by scripts/run_pilot.sh."""

from __future__ import annotations

import csv
import fcntl
import json
import os
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from urllib.parse import quote
from zipfile import is_zipfile

from las_mbpp import journals
from las_mbpp.benchmarks import PLUS_NAMES, SELECTED_GRADES, SIZES, load_tasks
from las_mbpp.checkpoints import checkpoint_identity
from las_mbpp.cli.run_from_config import _args_to_cli, _load_config
from las_mbpp.config import DEFAULT_CONFIG_DIR, DEFAULT_GATE_CHECKPOINT
from las_mbpp.experiment_report import benchmark_metrics, call_metrics
from las_mbpp.keys import load_env_file
from las_mbpp.local_models import (
    LOCAL_MODELS,
    LocalChatClient,
    bindings,
    distinct_workers,
)
from las_mbpp.releases import sha256
from las_mbpp.run_artifacts import atomic_write, grade_outcome, identity, write_json

TRACKS = ("mmlu", "gsm8k", "math500", "mbpp-plus", "humaneval-plus", "masbench-reasoning",
          "masbench-scheduling", "natural-plan-meeting", "travelplanner-sole", "medxpertqa-text",
          "hiddenbench-hidden", "hiddenbench-full")


def grid():
    arms = [("original", None), ("full-heterogeneous", None)]
    arms.extend((f"homogeneous/tier-{spec.tier}/{quote(name, safe='')}", name)
                for name, spec in LOCAL_MODELS.items())
    return [(arm, model, dataset) for arm, model in arms for dataset in TRACKS]


def options(dataset):
    if dataset.startswith("hiddenbench-"):
        return {"vote_mode": "strict"}
    if dataset == "math500":
        return {"math_grader": "prm800k"}
    return {}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    records, tail = journals.recover(path)
    require(records and not tail, f"Empty or incomplete {path.name}")
    return records


def freeze(root, samples, config, saved):
    plan = {"samples": samples, "config": config, "cells": [f"{a}/{d}" for a, _, d in grid()],
            "selection": {}, "blocked": {}}
    if saved:
        for field in ("config", "cells"):
            require(saved[field] == plan[field], f"Pilot {field} changed. Start a new directory.")
    for dataset in TRACKS:
        try:
            tasks = load_tasks(dataset, "test", limit=samples, task_ids=None, native_loader=None, **options(dataset))
            items = [identity(t) for t in tasks]
            require(len(items) == samples, "Short selection")
            entry = {"items": items, "rosters": [list(t.get("agents", "ABC")) for t in tasks]}
        except (OSError, ValueError, LookupError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
            plan["blocked"][dataset] = str(exc)
            if saved and dataset in saved["selection"]:
                plan["selection"][dataset] = saved["selection"][dataset]
            continue
        if saved and dataset in saved["selection"]:
            require(entry == saved["selection"][dataset], f"{dataset} selection changed")
        plan["selection"][dataset] = entry
    if saved and "deployment" in saved:
        plan["deployment"] = saved["deployment"]
    write_json(root / "manifest.json", plan)
    return plan


def check_cell(directory, plan, arm, model, dataset):
    """Check evidence independently of the runner's exit status and top-level accuracy."""
    def file(suffix):
        return directory / f"experiment.{suffix}"

    selection = plan["selection"][dataset]
    items = selection["items"]
    n = plan["samples"]
    config = read(directory / "run_config.json")
    report = read(file("json"))
    summary = report["summary"]
    settings = config["settings"]
    mode = arm.split("/")[0]
    deployment = plan["deployment"]
    require(len(set(deployment["names"].values())) == len(deployment["names"])
            and (not model or deployment["bindings"][deployment["names"][model]]["served_model"] == model),
            "Homogeneous identity mismatch")
    require(report["status"] == "completed" and read(file("summary.json"))["summary"] == summary,
            "Missing or stale final report")
    require(settings == report["metadata"]["settings"] and settings["dataset"] == dataset
            and settings["model_assignment"] == mode and settings["workflow"] == "las_distilbert",
            "Wrong run settings")
    require(settings["checkpoint"]["sha256"] == deployment["gate_sha256"]
            and settings["checkpoint"]["load_outcome"] == "strict_load_succeeded"
            and settings["las_model"] == deployment["router"], "Gate or LAS router mismatch")
    checkpoint = read(file("checkpoint.json"))
    require(checkpoint["router_snapshot"]["sha256"] == sha256(file("router.pth")), "Router snapshot mismatch")
    require(rows(file("heartbeat.jsonl"))[-1]["status"] == "completed", "Missing final heartbeat")
    require(read(file("trace.json"))["traceEvents"], "Empty trace")
    require(is_zipfile(file("xlsx")) and is_zipfile(directory / "summary.xlsx"), "Missing or invalid workbook")
    for path in (file("log"), directory / "summary.csv"):
        require(path.stat().st_size, f"Empty {path.name}")
    journal = rows(file("tasks.jsonl"))
    tasks = report["tasks"]
    require(len(items) == n and items == config["selected_items"] == [t["item"] for t in tasks]
            == [t["item"] for t in journal], "Wrong ordered sample IDs or input fingerprints")
    if dataset in PLUS_NAMES or dataset in SELECTED_GRADES:
        grades = rows(file("grades.jsonl"))
        digest = sha256(file("tasks.jsonl"))
        require(len(grades) == n and all(g["source_sha256"] == digest and g["score"] == t["grade"]
                and g["task_id"] == t["item"]["task_id"] and g["signature"] == checkpoint["resume_signature"]
                for g, t in zip(grades, tasks, strict=True)), "Stale or incomplete deferred grades")
    events = rows(file("events.jsonl"))
    spans = {s["span_id"] for s in rows(file("spans.jsonl"))}
    observed = {e["call_id"] for e in events if e["event"] == "llm_call"}
    physical = {e["attempt_id"] for e in events if e["event"] == "http_result"}
    calls, workers = [], set()
    gate_count = slots = active = 0
    primary = deployment["names"][model] if model else deployment["worker"]
    require(settings["model"] == primary, "Wrong primary worker")
    for task, source, roster in zip(tasks, journal, selection["rosters"], strict=True):
        sidecar = directory / "test" / f"task_{quote(str(task['item']['task_id']), safe='')}.json"
        require(read(sidecar) == task and sidecar.with_suffix(".csv").stat().st_size, "Stale task sidecar")
        require(task["calls"] == source["calls"] and task["output_attempts"] == source["output_attempts"]
                and source["summary"]["final_code"] == task["summary"]["final_code"]
                and grade_outcome(task["grade"]) == task["summary"]["outcome"], "Inconsistent task record")
        if dataset not in PLUS_NAMES and dataset not in SELECTED_GRADES:
            require(source["grade"] == task["grade"], "Inconsistent online grade")
        gates = [e for e in task["events"] if e["event"] == "router_decision"]
        require(gates and all(not e["error"] for e in gates), "Missing gate decisions or invalid LAS response")
        gate_count += len(gates)
        assigned = {f"debate_agent_{a}": settings["debate_models"][a] for a in roster}
        served = {settings["worker_bindings"][name]["served_model"].casefold() for name in assigned.values()}
        if mode == "full-heterogeneous":
            require(len(served) == len(roster), "Repeated worker in heterogeneous roster")
        else:
            require(set(assigned.values()) == {primary}, "Unexpected worker assignment")
        actors = [c["agent_name"] for c in task["calls"] if c["stage_name"] == "debate_initial"]
        require(actors and actors == list(assigned)[:len(actors)], "Wrong worker order")
        slots += len(roster)
        active += len(actors)
        if dataset.startswith("hiddenbench-"):
            votes = task["output_attempts"][-1]["votes"]
            for phase, expected in (("pre", list(assigned)), ("post", actors)):
                ballots = [(f"debate_agent_{v['agent']}", v["call_id"]) for v in votes[phase]]
                sends = [(c["agent_name"], c["call_id"]) for c in task["calls"] if c["stage_name"] == f"vote_{phase}"]
                require(ballots == sends and [a for a, _ in ballots] == expected, "Missing or foreign ballot")
        for call in task["calls"]:
            router = call["component"] == "router"
            owner = settings["las_model"] if router else assigned.get(call["agent_name"], primary)
            binding = deployment["bindings"][owner]
            recorded = settings["las_binding"] if router else settings["worker_bindings"][owner]
            require(all(recorded[k] == value for k, value in binding.items()), "Endpoint or binding mismatch")
            expected = binding["served_model"]
            require(call["request"]["model"] == owner and call["served_model"] == call["reported_model"] == expected
                    and call["ok"], "Worker, voter or router identity mismatch or failed request")
            require(call["call_id"] in observed and call["span_id"] in spans and call["wall_sec"] >= 0
                    and call["http_attempts"] and all(s["attributes"]["attempt_id"] in physical
                    for s in call["http_attempts"]), "Incomplete call or HTTP logs")
            if call["stage_name"] == "debate_initial":
                workers.add(expected)
            calls.append(call)
    usage = call_metrics(calls)
    require(len({c["call_id"] for c in calls}) == len(calls) and usage["measured_total_tokens"] is not None
            and all(usage[k] == summary[k] for k in usage), "Missing usage or inconsistent call totals")
    scores = benchmark_metrics(tasks, n)
    require(summary["scored_tasks"] == n and scores == summary["benchmark_scores"]
            and scores["complete_score"] is not None, "Missing or inconsistent scores")
    return {
        "scored": n, "valid": scores["valid"], "metric": scores["primary_metric"], "score": scores["complete_score"],
        "slots": slots, "active": active, "models_seen": len(workers), "gates": gate_count,
        "router_calls": sum(c["component"] == "router" for c in calls),
        "length_stops": usage["finish_reasons"].get("length", 0),
        "calls": len(calls), "http_attempts": usage["http_attempts"], "retries": usage["http_retries"],
        "tokens": usage["measured_total_tokens"], "seconds": summary["latency_metrics"]["sample_wall_seconds"]["sum"],
    }


def prepare_workers(root, plan):
    from las_mbpp.workflows import mbpp_las_distilbert as las

    try:
        import openpyxl  # noqa: F401
    except ImportError as exc:
        raise RuntimeError('The pilot workbooks require pip install -e ".[excel]"') from exc
    config = plan["config"]
    checkpoint = Path(os.getenv("GATE_CHECKPOINT_PATH") or DEFAULT_GATE_CHECKPOINT).resolve()
    gate = checkpoint_identity(checkpoint, 0)
    model_name = os.getenv("GATE_MODEL_NAME") or las.DEFAULT_GATE_MODEL_NAME
    registry = bindings()
    require(all(spec.mode == "local" for spec in registry.values()), "This pilot requires local bindings")
    names = {}
    for key, spec in registry.items():
        if spec.served in LOCAL_MODELS and (spec.served not in names or key == spec.served):
            names[spec.served] = key
    worker = names.get(config["model"], config["model"])
    router = names.get(config["las_model"], config["las_model"])
    client = LocalChatClient(max_tokens=512, temperature=0, registry=registry)
    deployment = {
        "worker": worker, "router": router, "gate_sha256": gate["sha256"], "gate_model_name": model_name,
        "names": names, "bindings": {}, "timeout": client.timeout, "attempts": client.attempts,
    }
    failed = {}
    for name, spec in registry.items():
        try:
            deployment["bindings"][name] = spec.manifest()
        except ValueError as exc:
            failed[name] = str(exc)
    previous = plan.get("deployment")
    if previous:
        require(all(previous[k] == v for k, v in deployment.items() if k != "bindings")
                and all(deployment["bindings"].get(k) == v for k, v in previous["bindings"].items()),
                "Deployment changed. Start a new pilot.")
    plan["deployment"] = deployment
    write_json(root / "manifest.json", plan)
    las.get_or_create_gate_scorer(model_name=model_name, checkpoint_path=checkpoint,
                                  max_length=las.DEFAULT_GATE_MAX_LENGTH)
    needed = dict.fromkeys([worker, router, *names.values()])
    for selection in plan["selection"].values():
        roster = max(selection["rosters"], key=len)
        try:
            names_used = distinct_workers(dict.fromkeys(roster, worker), registry)
        except ValueError:
            continue  # Report unavailable placements per benchmark.
        needed.update(dict.fromkeys(names_used.values()))
    for key in needed:
        if key in failed:
            continue
        try:
            result = client.probe(key)
            print(f"Probe {key} -> {result['reported_model']}")
        except (OSError, ValueError, RuntimeError) as exc:
            failed[key] = str(exc)
            print(f"Probe failed for {key}: {exc}")
    return checkpoint, registry, failed


def run_cell(directory, plan, arm, model, dataset, setup, snapshots):
    from las_mbpp.workflows import mbpp_las_distilbert as las

    checkpoint, registry, failed = setup
    deployment = plan["deployment"]
    worker = deployment["names"].get(model) if model else deployment["worker"]
    require(worker, f"Missing local binding for {model}")
    selected = plan["selection"][dataset]
    roster = max(selected["rosters"], key=len)
    needed = {worker, deployment["router"]}
    if arm == "full-heterogeneous":
        needed.update(distinct_workers(dict.fromkeys(roster, worker), registry).values())
    for key in needed:
        if key in failed:
            raise ValueError(f"Blocked worker {key}: {failed[key]}")
    directory.mkdir(parents=True, exist_ok=True)
    config = directory / "run_config.json"
    args = dict(plan["config"], dataset=dataset, model_assignment=arm.split("/")[0],
                model=worker, las_model=deployment["router"], gate_checkpoint_path=checkpoint,
                gate_model_name=deployment["gate_model_name"], result_file=directory / "experiment.json",
                export_every=plan["samples"] + 1, limit_per_split=0,
                task_ids=json.dumps([i["task_id"] for i in selected["items"]]),
                resume=read(config)["run_id"] if config.exists() else None, **options(dataset))
    with (directory / "console.log").open("a") as log, redirect_stdout(log), redirect_stderr(log):
        las.main(_args_to_cli(args), snapshots=snapshots)


def save_table(root, table):
    def write(path):
        with path.open("w", newline="", encoding="utf-8") as handle:
            fields = dict.fromkeys(key for row in table for key in row)
            writer = csv.DictWriter(handle, fieldnames=list(fields))
            writer.writeheader()
            writer.writerows(table)
    atomic_write(root / "pilot.csv", write)


def pilot(mode, root, samples):
    cells = grid()
    # The sampled pilot keeps its original twelve tracks. The frozen grid lives in cli.matrix.
    require(len(cells) == len(set(cells)) == 96 and set(TRACKS) <= SIZES.keys(), "Unexpected pilot grid")
    if mode == "dry-run":
        for arm, model, dataset in cells:
            print(arm, dataset, model or "native LAS", samples)
        print(f"{len(cells)} runs, {samples * len(cells)} submissions")
        return 0
    saved = read(root / "manifest.json") if mode in ("verify", "resume") else None
    if saved:
        samples = saved["samples"]
        require(saved["cells"] == [f"{a}/{d}" for a, _, d in cells], "Unexpected pilot grid")
    require(type(samples) is int and 1 <= samples <= min(SIZES[t] for t in TRACKS), "Invalid pilot size")
    setup, snapshots = None, {}
    if mode == "verify":
        plan = saved
    else:
        config = _load_config(DEFAULT_CONFIG_DIR / "mbpp_local_las.yaml")
        load_env_file(config.get("env_file"))
        args = config["args"]
        require(args["llm_api"] == args["las_llm_api"] == "local", "Local LAS config required")
        settings = {k: args[k] for k in ("model", "las_model", "llm_api", "las_llm_api",
                                         "temperature", "las_temperature")}
        # Preserve the legacy sampled pilot's settings when the shared YAML omits limits.
        for key in ("max_tokens", "las_max_tokens"):
            settings[key] = args.get(key, 4096)
        settings.update(splits="test", task_concurrency=1, export_excel=True, heartbeat_seconds=10)
        plan = freeze(root, samples, settings, saved)
        print(f"Frozen {len(plan['selection'])} tracks in {root / 'manifest.json'}")
        for name, reason in plan["blocked"].items():
            print(f"Blocked {name}: {reason}")
        if mode == "prepare-only":
            return int(bool(plan["blocked"]))
        setup = prepare_workers(root, plan)

    table = [{"condition": arm, "benchmark": dataset, "selected": samples, "status": "pending", "error": ""}
             for arm, _, dataset in cells]
    for index, (arm, model, dataset) in enumerate(cells):
        directory = root / arm / dataset
        row = table[index]
        try:
            if dataset in plan["blocked"]:
                row["status"] = "blocked"
                raise ValueError(plan["blocked"][dataset])
            result = directory / "experiment.summary.json"
            if mode != "verify" and not (result.exists() and read(result)["status"] == "completed"):
                row["status"] = "running"
                save_table(root, table)
                print(f"[{index + 1}/{len(cells)}] Running {arm} / {dataset}")
                run_cell(directory, plan, arm, model, dataset, setup, snapshots)
            row["status"] = "checking"
            row.update(check_cell(directory, plan, arm, model, dataset), status="verified")
        except (OSError, ValueError, TypeError, RuntimeError, LookupError, ImportError, subprocess.SubprocessError) as exc:
            if row["status"] != "blocked":
                row["status"] = "failed" if row["status"] == "running" else "unverified"
            row["error"] = f"{type(exc).__name__}: {exc}"
        print(f"[{index + 1}/{len(cells)}] {arm} / {dataset} {row['status']} {row['error']}")
        if mode != "verify":
            save_table(root, table)
    verified = sum(row["status"] == "verified" for row in table)
    print(f"Verified {verified}/{len(cells)} runs. Invalid answers count as measured outcomes.")
    return int(verified != len(cells))


if __name__ == "__main__":
    mode, directory, count = sys.argv[1:]
    if mode == "dry-run":
        sys.exit(pilot(mode, None, int(count)))
    root = Path(directory)
    with journals.open_writer_lock(root / ".pilot.lock") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.exit(pilot(mode, root, int(count) if count else None))
