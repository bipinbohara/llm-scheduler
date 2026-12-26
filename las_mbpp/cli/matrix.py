"""Matched local LAS campaigns. Deployment probes and dispatch require explicit authorization."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from las_mbpp import journals, math_code_policy
from las_mbpp.benchmarks import PLUS_NAMES, dataset_name
from las_mbpp.config import DEFAULT_GATE_CHECKPOINT, DEFAULT_RESULTS_DIR, PROJECT_ROOT
from las_mbpp.controls import validate_grader
from las_mbpp.evaluation import grader_metadata, matched_grader
from las_mbpp.keys import load_env_file
from las_mbpp.local_models import BindingError, LocalChatClient, bindings, unique_object
from las_mbpp.matched import (
    CONDITIONS,
    POOL,
    SCHEDULER,
    VARIANTS,
    WORKER,
    check_campaign,
    deployments,
    digest,
    frozen,
    gate_profile,
    profile,
)
from las_mbpp.releases import sha256
from las_mbpp.run_artifacts import now, write_json
from las_mbpp.workflows.submission import select_tasks


def lineage():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=PROJECT_ROOT, text=True).strip()

    try:
        source = dict(
            branch=git("branch", "--show-current"),
            commit=git("rev-parse", "HEAD"),
            dirty=bool(git("status", "--porcelain")),
        )
    except (OSError, subprocess.CalledProcessError):
        source = dict(branch=None, commit=None, dirty=None)
    root = PROJECT_ROOT / "las_mbpp"
    source["source_hash"] = digest({str(p.relative_to(root)): sha256(p) for p in sorted(root.rglob("*.py"))})
    return source


def child_args(cell, path, checkpoint, resume=False, replay=False):
    args = [
        "--llm_api",
        "local",
        "--model",
        WORKER,
        "--las_llm_api",
        "local",
        "--las_model",
        SCHEDULER,
        "--temperature",
        "0.7",
        "--las_temperature",
        "0",
        "--task_concurrency",
        "1",
        "--format_retries",
        "2",
        "--splits",
        "test",
        "--limit_per_split",
        "0",
        "--dataset",
        dataset_name(cell["track"]),
        "--task_ids",
        json.dumps(cell["ids"]),
        "--result_file",
        str(path / "experiment.json"),
        "--export_every",
        "100",
    ]
    if cell.get("method_variant") == VARIANTS["untrained"]:
        args += ["--untrained_gate", "--gate_seed", str(cell["gate_seed"])]
    else:
        args += ["--gate_checkpoint_path", str(checkpoint)]
    if cell["track"] == "math500":
        args += ["--math_grader", "prm800k"]
    if cell["track"].startswith("hiddenbench"):
        args += ["--vote_mode", "strict"]
    if resume or replay:
        args += ["--resume", cell["run_id"]]
    if replay:
        args += ["--grade_only"]
    return args


def plan(directory, cohort, seed=1234, point="native", *, variant="trained", gate_seed=None):
    contract, ids = frozen(directory)
    cells = [
        profile(contract, cohort, track, selection, condition, seed, point, variant=variant, gate_seed=gate_seed)
        for track, selection in ids[cohort].items()
        for condition in CONDITIONS
    ]
    return dict(
        **lineage(),
        **gate_profile(variant, seed, gate_seed),
        cohort=cohort,
        seed=seed,
        operating_point=point,
        planned=sum(len(c["ids"]) for c in cells),
        rows_per_condition=sum(map(len, ids[cohort].values())),
        cells=cells,
        selection_sha256=digest(ids[cohort]),
        deployment_status="unchecked",
        gate_status="unchecked",
    )


def create_campaign(root):
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    path = root / f"{stamp}-{uuid4().hex[:12]}"
    path.mkdir(mode=0o700)
    journals.sync_directory(root)
    return path


def cell_path(root, cell):
    return root / "las" / cell["track"] / cell["condition"]


def gate_probe(las, scorer):
    """Exercise the loaded classifier and native threshold without sending a request."""
    class SchedulerProbe:
        requested = False

        def call(self, **kwargs):
            self.requested = True
            return dict(ok=True, output_text='{"action":"refinement"}')

    scheduler = SchedulerProbe()
    code = "def identity(x): return x"
    result = las.evaluate_gate_and_las(
        task=dict(description="Return x unchanged.", dataset="mbpp-plus"),
        stage_index=1,
        stage_name="debate_initial",
        agent_name="debate_agent_A",
        code_text=code,
        row_snapshot=dict(function_name_from_tests="identity", output_code=code, tests_passed=1, tests_total=1),
        eval_result=dict(pass_count=1, total_count=1),
        local_agreement_score=0,
        history_score=0,
        gate_config=las.GateConfig(0.85, 0.07, 0.06, 0.02, 0.803),
        scorer=scorer,
        las_client=scheduler,
        las_model=SCHEDULER,
        las_llm_api="local",
    )
    expected = 0.85 * result.distilbert_score + 0.06 * result.spec_adherence_score
    if (
        not 0 <= result.distilbert_score <= 1
        or abs(expected - result.gate_score) > 1e-9
        or scheduler.requested != (expected >= 0.803)
    ):
        raise RuntimeError("Unexpected native gate decision")
    return dict(
        classifier_score=result.distilbert_score,
        score=result.gate_score,
        input_width=result.gate_input_tokens,
        elapsed_s=result.gate_latency_sec,
        decision=result.gate_decision,
        scheduler_requested=scheduler.requested,
        scheduler="offline fixture",
    )


def check_output(root):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=".las-check-") as scratch:
        path = Path(scratch)
        with journals.open_writer_lock(path / ".lock") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            journals.append(path / "write.jsonl", {"ok": True})
            journals.sync_directory(path)


def preflight(report, checkpoint, root=DEFAULT_RESULTS_DIR):
    """Offline only. Verify all inputs even when an independent prerequisite is missing."""
    from las_mbpp.workflows import mbpp_las_distilbert as las

    failures = []
    report["output_root"] = str(root)
    try:
        check_output(root)
        report["output_status"] = "write, sync and lock passed"
    except OSError as exc:
        report["output_status"] = f"blocked: {exc}"
        failures.append(f"output root: {exc}")
    if not report["commit"]:
        failures.append("Missing repository lineage")
    registry = None
    try:
        registry, report["deployments"] = deployments(bindings())
        LocalChatClient(max_tokens=None, temperature=0.7, registry=registry)
        report["deployment_status"] = "configured, unprobed"
    except (OSError, ValueError, RuntimeError) as exc:
        failures.append(f"deployments: {type(exc).__name__}")
        report["deployment_status"] = "blocked"
    try:
        scorer = las.matched_gate(report, checkpoint)
        report.update(
            gate_status="seeded initialization and forward" if report.get("method_variant") == VARIANTS["untrained"]
            else "strict load and forward",
            checkpoint=scorer.checkpoint,
            gate_probe=gate_probe(las, scorer),
        )
        for cell in report["cells"]:
            cell["gate_sha256"] = scorer.checkpoint.get("state_sha256") or scorer.checkpoint["sha256"]
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        failures.append(f"gate: {exc}")
        report["gate_status"] = "blocked"
    checks = report["tracks"] = {}
    for cell in report["cells"]:
        track = cell["track"]
        try:
            args = las.parse_args(child_args(cell, root, checkpoint), cell)
        except (SystemExit, OSError, ValueError, RuntimeError) as exc:
            cell["blockers"] = failures + [f"child configuration: {exc}"]
            continue
        if track not in checks:
            info = checks[track] = dict(blockers=[], loaded=0, grader="unchecked")
            try:
                (rows,) = select_tasks(args, ["test"], None)
                info.update(
                    loaded=len(rows),
                    release_hash=rows[0]["release_hash"],
                    observation_hash=digest([r["observation_sha256"] for r in rows]),
                    max_slots=max(len(r["debate_models"]) for r in rows),
                )
                if args.dataset in PLUS_NAMES:
                    info.update(grader_metadata(True))
                if args.dataset in math_code_policy.TRACKS:
                    math_code_policy.validate_tasks(args.dataset, rows)
                    info.update(math_code_policy=math_code_policy.VERSION, **matched_grader(args.dataset, info))
                validate_grader(args.dataset, rows[0].get("checker"))
                info["grader"] = "positive, negative and malformed passed"
            except (OSError, ValueError, KeyError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
                info["blockers"].append(str(exc))
        cell["blockers"] = failures + checks[track]["blockers"]
    report["blocked_cells"] = sum(bool(c["blockers"]) for c in report["cells"])
    return registry


def probe_deployments(report, registry, journal=None):
    """Authorized setup only. Keep prompts, replies and secrets out of the probe log."""
    probe = LocalChatClient(max_tokens=None, temperature=0, registry=registry)
    results = report["probes"] = []
    for model in POOL:
        for long_prompt in (False, True):
            row = dict(model=model, at=now(), kind="long" if long_prompt else "identity",
                       context=registry[model].context, enforced_limit=registry[model].enforced_limit,
                       deployment_id=report["deployments"][model]["deployment_id"])
            try:
                result = probe.probe(model, long_prompt=long_prompt)
                row.update(status="passed", observed=result["reported_model"], finish_reason=result["finish_reason"],
                           prompt_chars=result["prompt_chars"], timeout_s=result["probe_timeout_s"],
                           input_tokens=(result["provider_usage"] or {}).get("input_tokens"),
                           prompt_clipped=result["prompt_clipped"])
            except BindingError as exc:
                row.update(status="blocked", reason=str(exc))
            results.append(row)
            if journal:
                journals.append(journal, row)
            if row["status"] == "blocked":
                break
    failed = [f"{r['kind']} probe failed for {r['model']}" for r in results if r["status"] == "blocked"]
    if failed:
        for cell in report["cells"]:
            cell["blockers"].extend(failed)
        report["blocked_cells"] = len(report["cells"])
    report["deployment_status"] = "blocked" if failed else "identity and long prompts passed"
    return not failed


def execute(report, root, checkpoint, replay=False):
    from las_mbpp.workflows import mbpp_las_distilbert as las

    check_campaign(report)
    replay_failures = []
    snapshots = {}
    for cell in report["cells"]:
        path = cell_path(root, cell)
        if cell["blockers"] or replay and not (path / "run_config.json").exists():
            continue
        profile = dict(
            cell,
            experiment_id=root.name,
            deployments=report["deployments"],
            branch=report["branch"],
            commit=report["commit"],
            source_hash=report["source_hash"],
            run_id=f"{root.name}-{cell['track']}-{cell['condition']}",
        )
        resume = (path / "run_config.json").is_file()
        args = child_args(profile, path, checkpoint, resume, replay)
        try:
            las.main(args, matched=profile, snapshots=snapshots)
        except RuntimeError as exc:
            if not replay:
                raise
            replay_failures.append(str(exc))
    if replay_failures:
        raise RuntimeError("Unresolved regrades: " + ", ".join(replay_failures))


def reconcile(root, campaign, path):
    raw = path.read_bytes()
    receipt = json.loads(raw, object_pairs_hook=unique_object)
    for cell in campaign["cells"]:
        if receipt["run_id"] == f"{root.name}-{cell['track']}-{cell['condition']}":
            directory = cell_path(root, cell)
            with journals.open_writer_lock(directory / ".run.lock") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                journals.confirm_not_executed(directory / "experiment.events.jsonl", receipt,
                                              hashlib.sha256(raw).hexdigest(), now())
            return
    raise ValueError("Receipt does not identify a run in this campaign")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "preflight", "pilot", "study", "resume", "regrade", "aggregate", "reconcile"])
    parser.add_argument("--receipt", type=Path, help="Protected JSON evidence of confirmed non-execution")
    parser.add_argument("--requirements", type=Path)
    parser.add_argument("--cohort", choices=["pilot", "study"], help="Defaults to pilot for plan and preflight")
    parser.add_argument("--variant", choices=VARIANTS, help="Defaults to trained for new campaigns")
    parser.add_argument("--seed", type=int, help="Comparison seed block (default 1234)")
    parser.add_argument("--gate-seed", type=int, help="Untrained head initialization (defaults to --seed)")
    parser.add_argument("--operating-point")
    parser.add_argument("--root", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--campaign", type=Path)
    parser.add_argument("--gate", type=Path, help="Pinned checkpoint for the trained variant only")
    parser.add_argument("--authorize-local", action="store_true",
                        help="Permit deployment probes on preflight, or probes and inference on pilot, study or resume")
    parser.add_argument("--rates", type=Path)
    parser.add_argument(
        "--hidden-limits",
        type=Path,
        help="Optional JSON declaration with seconds, cost, unit and valuation version",
    )
    args = parser.parse_args(argv)
    action = args.action
    if action in ("pilot", "study", "resume") and not args.authorize_local:
        parser.error("Dispatch requires --authorize-local")
    if action in ("pilot", "study") and args.cohort and args.cohort != action:
        parser.error("Dispatch action and --cohort must agree")
    offline = ("aggregate", "regrade", "reconcile")
    if (action == "reconcile") != bool(args.receipt):
        parser.error("--receipt is required only for reconcile")
    if (action in offline or action == "resume") != bool(args.campaign):
        parser.error("--campaign is required only for resume, regrade, aggregate or reconcile")
    if action not in offline and not args.requirements:
        parser.error("--requirements required")
    if action in ("preflight", "pilot", "study", "resume"):
        load_env_file()
    os.environ.update(LAS_OFFLINE="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", LAS_LOCAL_ONLY="1")
    os.environ.setdefault("LAS_WORKER_ATTEMPTS", "3")
    saved = {}
    if args.campaign:
        root = args.campaign.resolve(strict=True)
        saved = json.loads((root / "campaign.json").read_text(), object_pairs_hook=unique_object)
        if saved["experiment_id"] != root.name:
            raise ValueError("Campaign identity differs")
        if args.cohort and args.cohort != saved.get("cohort"):
            parser.error("Campaign cohort differs")
        if args.variant and VARIANTS[args.variant] != saved.get("method_variant", VARIANTS["trained"]):
            parser.error("Campaign variant differs")
        if args.gate_seed is not None and args.gate_seed != saved.get("gate_seed"):
            parser.error("Campaign gate seed differs")
        if args.gate and saved.get("method_variant") == VARIANTS["untrained"]:
            parser.error("--gate cannot be used with an untrained campaign")
        if action in offline:
            from las_mbpp.analysis import export

            with journals.open_writer_lock(root / ".campaign.lock") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if action == "reconcile":
                    return reconcile(root, saved, args.receipt)
                if action == "aggregate":
                    return export(root, saved, args.rates)
                return execute(saved, root, args.gate, replay=True)
    cohort = action if action in ("pilot", "study") else args.cohort or saved.get("cohort", "pilot")
    variant = args.variant or ("untrained" if saved.get("method_variant") == VARIANTS["untrained"] else "trained")
    if variant == "untrained" and args.gate:
        parser.error("--gate cannot be used with --variant untrained")
    if variant == "trained":
        args.gate = args.gate or Path(saved.get("checkpoint", {}).get("path", DEFAULT_GATE_CHECKPOINT))
    seed = args.seed if args.seed is not None else saved.get("seed", 1234)
    point = args.operating_point or saved.get("operating_point", "native")
    gate_seed = args.gate_seed if args.gate_seed is not None else saved.get("gate_seed")
    try:
        gate_profile(variant, seed, gate_seed)
    except ValueError as exc:
        parser.error(str(exc))
    report = plan(args.requirements, cohort, seed, point, variant=variant, gate_seed=gate_seed)
    if args.hidden_limits:
        limits = json.loads(args.hidden_limits.read_text())
        if (
            set(limits) != {"seconds", "cost", "unit", "version"}
            or not limits["unit"]
            or not limits["version"]
            or any(
                type(limits[k]) not in (int, float) or not 0 <= limits[k] < float("inf")
                for k in ("seconds", "cost")
            )
        ):
            parser.error("Invalid HiddenBench declaration")
        report["hidden_limits"] = limits
    elif "hidden_limits" in saved:
        report["hidden_limits"] = saved["hidden_limits"]
    if action == "plan":
        print(json.dumps(report))
        return
    registry = preflight(report, args.gate, root if action == "resume" else args.root)
    if action == "preflight":
        if args.authorize_local and registry is not None and report["deployment_status"] != "blocked":
            probe_deployments(report, registry)
        print(json.dumps(report))
        return 1 if report["blocked_cells"] else 0
    if report["blocked_cells"] and (cohort == "study" or report["blocked_cells"] == len(report["cells"])):
        raise RuntimeError(f"{cohort} blocked. Review offline preflight.")
    if report["blocked_cells"]:
        print(f"Partial pilot only: {report['blocked_cells']} cells blocked before admission", file=sys.stderr)
    if action in ("pilot", "study"):
        root = create_campaign(args.root.resolve())
    print(f"Campaign directory: {root}", flush=True)
    with journals.open_writer_lock(root / ".campaign.lock") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if action == "resume":
            if json.loads((root / "campaign.json").read_text(), object_pairs_hook=unique_object) != saved:
                raise ValueError("Campaign changed during preflight")
            if saved.get("hidden_limits") != report.get("hidden_limits"):
                raise ValueError("HiddenBench declaration changed")
            for key in ("cohort", "method_variant", "seed", "gate_seed", "gate_revision", "operating_point",
                        "selection_sha256", "planned", "rows_per_condition", "cells", "source_hash", "commit",
                        "branch", "deployments", "checkpoint", "tracks"):
                if saved.get(key) != report.get(key):
                    raise ValueError(f"Campaign provenance changed: {key}")
            report = saved
        else:
            report.update(experiment_id=root.name, started_at=now(), ended_at=None)
            write_json(root / "campaign.json", report)
        # Probes are setup work, never charged to benchmark invocations.
        if not probe_deployments(report, registry, root / "probes.jsonl"):
            raise RuntimeError("Deployment probe failed. Review probes.jsonl before admission.")
        report.update(status="running", ended_at=None)
        write_json(root / "campaign.json", report)
        try:
            execute(report, root, args.gate)
        except (Exception, KeyboardInterrupt):
            report.update(status="interrupted", interrupted_at=now())
            write_json(root / "campaign.json", report)
            raise
        report["ended_at"] = now()
        report["status"] = "partial" if report["blocked_cells"] else "finished"
        write_json(root / "campaign.json", report)


if __name__ == "__main__":
    sys.exit(main())
