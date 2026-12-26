"""Offline LAS comparison regressions. All completions use a scripted HTTP transport."""

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from las_mbpp import analysis, checkpoints, journals, local_models, scoring
from las_mbpp.benchmarks import SIZES, dataset_name, task_row
from las_mbpp.cli import matrix
from las_mbpp.controls import cases
from las_mbpp.local_models import LOCAL_MODELS, BindingError, LocalChatClient
from las_mbpp.matched import (
    CONDITIONS,
    GATE_REVISION,
    SCHEDULER,
    VARIANTS,
    WORKER,
    deployments,
    digest,
    placement,
)
from las_mbpp.run_artifacts import TracedClient
from las_mbpp.telemetry import CURRENT, NODE, TaskTrace
from las_mbpp.workflows import mbpp_las_distilbert as las
from las_mbpp.workflows import submission

REQ = Path(os.getenv("LAS_REQUIREMENTS", "../feature-requirements/Unified-SOTA/Requirements"))
TAIL = "long-answer " * 5500 + "unique-tail-marker"


class Gate:
    _device = "cpu"
    checkpoint = dict(sha256="diagnostic", load_outcome="strict_load_succeeded")
    _model = SimpleNamespace(state_dict=lambda: {}, load_state_dict=lambda *a, **k: None)

    def __init__(self, score):
        self.value = score
        self.inputs = []

    def score(self, text):
        self.inputs.append(text)
        return self.value, min(512, len(text)), 0.01


@pytest.fixture
def wire(monkeypatch):
    return scripted_wire(monkeypatch)


def scripted_wire(monkeypatch):
    sent = []
    state = SimpleNamespace(sent=sent, answer="A", action="refinement", statuses=[], responses=[], fail=None)
    for spec in LOCAL_MODELS.values():
        monkeypatch.setenv(spec.env_prefix + "_BASE_URL", "http://127.0.0.1:9191/v1")
        monkeypatch.delenv(spec.env_prefix + "_API_KEY", raising=False)
    monkeypatch.delenv("LAS_WORKERS", raising=False)
    monkeypatch.setenv("LAS_WORKER_ATTEMPTS", "3")

    def handler(req):
        stage, agent = NODE.get()
        payload = json.loads(req.content)
        sent.append((stage, agent, payload))
        assert req.url.host == "127.0.0.1" and not any("max" in k for k in payload)
        if state.fail:
            state.fail(stage, agent)
        status = state.statuses.pop(0) if state.statuses else 200
        answer = state.responses.pop(0) if state.responses else state.answer
        if stage == "router_decision":
            answer = json.dumps(dict(action=state.action))
        if stage == "consensus":
            answer = '{"selected_agent":"A"}'
        reply = dict(
            model=payload["model"],
            usage=dict(prompt_tokens=100, completion_tokens=30),
            choices=[dict(message=dict(content=answer), finish_reason="stop")],
        )
        if hasattr(state, "edit_reply"):
            state.edit_reply(payload, reply)
        if getattr(state, "raw_bodies", None):
            return httpx.Response(status, content=state.raw_bodies.pop(0))
        return httpx.Response(status, json=reply)

    client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(time, "sleep", lambda _: None)
    return state


def chat(client=None):
    client = client or LocalChatClient(max_tokens=None, temperature=0.7)
    return client.call(model=WORKER, system_prompt="public", user_prompt="public")


@pytest.mark.parametrize(
    "statuses,attempts,ok",
    [
        ([200], 1, True),
        ([409, 200], 2, True),
        ([500, 503, 200], 3, True),
        ([429, 408, 500, 200], 3, False),
        ([400, 200], 1, False),
        ([302, 200], 1, False),
    ],
)
def test_matched_transport(wire, statuses, attempts, ok):
    wire.statuses = statuses
    assert chat()["ok"] is ok
    assert len(wire.sent) == attempts


@pytest.mark.parametrize("body", [b"", b"{bad json", b"[]"])
def test_broken_success_body_retries_same_request(wire, body):
    wire.raw_bodies = [body]
    result = chat()
    assert result["ok"] and result["attempts"] == 2
    assert len(wire.sent) == 2 and wire.sent[0] == wire.sent[1]


def test_bad_envelope_does_not_override_permanent_failure(wire):
    wire.edit_reply = lambda _, reply: reply.update(choices=[], prompt_clipped=True)
    assert chat()["failure_category"] == "prompt_clipped"
    wire.edit_reply = lambda _, reply: reply.update(choices=[], model="wrong")
    with pytest.raises(BindingError):
        chat()
    assert len(wire.sent) == 2


def test_injected_cap_or_swapped_model(wire, monkeypatch):
    from las_mbpp import local_models

    monkeypatch.setattr(local_models, "generation_options", lambda *a, **k: {"extra": {"max_new_tokens": None}})
    with pytest.raises(BindingError):
        chat()
    assert not wire.sent
    monkeypatch.setenv("LAS_WORKER_ATTEMPTS", "4")
    with pytest.raises(BindingError):
        chat()
    with pytest.raises(BindingError):
        deployments({**LOCAL_MODELS, "alias": LOCAL_MODELS[WORKER]})
    monkeypatch.setenv("LAS_WORKER_ATTEMPTS", "3")
    monkeypatch.setattr(local_models, "generation_options", lambda *a, **k: {})
    wire.statuses = [500]
    real = httpx.Client

    def swap(**kw):
        client = real(**kw)

        def alter(req):
            if wire.sent:
                req._content = req.content.replace(WORKER.encode(), SCHEDULER.encode())

        client.event_hooks["request"].insert(0, alter)
        return client

    monkeypatch.setattr(httpx, "Client", swap)
    with pytest.raises(BindingError):
        chat()
    assert len(wire.sent) == 1


@pytest.mark.skipif(not REQ.exists(), reason="external frozen files")
@pytest.mark.parametrize("variant", VARIANTS)
def test_frozen_cells(tmp_path, variant):
    for cohort, size in (("pilot", 224), ("study", 39072)):
        report = matrix.plan(REQ, cohort, seed=17, variant=variant)
        cells = report["cells"]
        assert len({(c["track"], c["condition"]) for c in cells}) == len(cells) == 112
        assert report["planned"] == size
        if cohort == "study":
            assert sum(len(set(c["ids"]) - set(c["sensitivity_exclusions"])) for c in cells) == 4879 * 8
        for c in cells:
            args = matrix.child_args(c, tmp_path, Path("checkpoint"))
            native = las.parse_args(args, c)
            assert c["method_variant"] == report["method_variant"] == VARIANTS[variant]
            assert native.untrained_gate == (variant == "untrained")
            if native.untrained_gate:
                assert "--gate_checkpoint_path" not in args
                assert c["gate_seed"] == native.gate_seed == 17
                assert c["gate_revision"] == GATE_REVISION
            assert native.max_tokens is native.las_max_tokens is None and native.format_retries == 2
            assert native.dataset == dataset_name(c["track"])
            assert native.limit_per_split == 0 and json.loads(native.task_ids) == c["ids"]
    with pytest.raises(ValueError):
        las.parse_args(args + ["--max_tokens", "10"], c)
    with pytest.raises(ValueError):
        las.parse_args(args + ["--las_max_tokens", "10"], c)
    with pytest.raises(ValueError):
        las.parse_args(args + ["--model_assignment", "homogeneous"], c)
    with pytest.raises(ValueError):
        las.parse_args(args + ["--task_ids", '["1","2"]'], c)
    with pytest.raises(ValueError):
        las.parse_args(args + ["--gate_seed", "42"], c)
    with pytest.raises(ValueError):
        las.parse_args(args, dict(c, method_variant=VARIANTS["trained" if native.untrained_gate else "untrained"]))
    assert matrix.create_campaign(tmp_path) != matrix.create_campaign(tmp_path)


def pipeline(gate, gate_config=None):
    return dict(
        run_id="test",
        las_llm_api="local",
        las_model=SCHEDULER,
        gate_scorer=gate,
        history_tracker=las.AgentHistoryTracker(),
        gate_config=gate_config or las.GateConfig(1, 0, 0, 0, 0.803),
        eval_timeout_sec=1,
        tests_preview_limit=5,
        include_test_examples_in_previous_prompts=False,
    )


def invoke(task, gate, condition, gate_config=None):
    task = dict(task, debate_models=placement(dict.fromkeys(task.get("agents", "ABC"), WORKER), condition))
    client = TracedClient(LocalChatClient(max_tokens=None, temperature=0.7), "workflow")
    router = TracedClient(LocalChatClient(max_tokens=None, temperature=0), "router")
    run = SimpleNamespace(
        settings=dict(
            format_retries=2,
            matched=dict(deployments=deployments(LOCAL_MODELS)[1]),
            las_model=SCHEDULER,
            model=WORKER,
        ),
        run_id="fixture",
        prior_calls={},
        emit=lambda e: e,
        emit_span=lambda s: s,
        active_span=lambda s: None,
        inactive_span=lambda s: None,
    )
    run.settings["matched"]["read_timeout_s"] = 300
    trace = TaskTrace(run, task, 0)
    trace.slots = task["debate_models"]
    token = CURRENT.set(trace)
    try:
        result = submission.run_submission(
            las.run_pipeline_for_task, task=task, client=client, model=WORKER, las_client=router,
            **pipeline(gate, gate_config)
        )
    finally:
        CURRENT.reset(token)
    return result, trace


def sample(dataset):
    task, answer, *_ = cases(dataset)
    task.update(split="test", task_id=1, description="public", prompt_stub=task.get("prompt_stub", ""), tests=["test-canary"], matched=True)
    task.setdefault("function_name", "")
    n = {"masbench-reasoning": 2, "masbench-scheduling": 5}.get(dataset, len(task.get("agents", [])))
    if n:
        task.update(agents=list("ABCDE"[:n]), facts=[f"fact-canary-{i}" for i in range(n)])
    task.update(private="label-canary", checker="checker-canary")
    return task, answer


def test_native_grid_no_private_feedback(wire):
    for dataset in SIZES:
        task, wire.answer = sample(dataset)
        for condition in CONDITIONS:
            wire.sent.clear()
            result, trace = invoke(task, Gate(0.803), condition)
            assert result[2] == wire.answer
            assigned = placement(dict.fromkeys(task.get("agents", "ABC"), WORKER), condition)
            for stage, agent, payload in wire.sent:
                messages = json.dumps(payload["messages"])
                for key in ("label", "test", "checker"):
                    assert key + "-canary" not in messages
                if stage == "router_decision":
                    assert payload["model"] == SCHEDULER and "fact-canary" not in messages
                elif agent.startswith("debate_agent_"):
                    slot = agent[-1]
                    assert payload["model"] == assigned[slot]
                    for i in range(len(task.get("facts", []))):
                        assert (f"fact-canary-{i}" in messages) == (
                            dataset == "hiddenbench-full" or slot == task["agents"][i]
                        )
                else:
                    assert payload["model"] == assigned["A"] and "fact-canary" not in messages
            assert len([e for e in trace.events if e["event"] == "http_result"]) == len(wire.sent)


@pytest.mark.parametrize(
    "value,action", [(0.802, "early_exit"), (0.803, "early_exit"), (0.9, "test"), (0.9, "refinement")]
)
def test_original_decisions_unchanged(wire, value, action):
    wire.action = action
    task, wire.answer = sample("mmlu")
    native = {k: v for k, v in task.items() if k not in ("private", "checker", "matched")}
    native["tests"] = []
    first, second = Gate(value), Gate(value)
    before = las.run_pipeline_for_task(
        task=native,
        model=WORKER,
        client=LocalChatClient(max_tokens=None, temperature=0.7),
        las_client=LocalChatClient(max_tokens=None, temperature=0),
        **pipeline(first),
    )
    requests = wire.sent[:]
    wire.sent.clear()
    after, trace = invoke(task, second, "original")

    def sequence(rows):
        return [
            [
                r.get(k)
                for k in (
                    "stage_name",
                    "agent_name",
                    "agent_history_score",
                    "gate_decision",
                    "las_action",
                    "route_action",
                    "output_code",
                )
            ]
            for r in rows
        ]

    assert first.inputs == second.inputs and sequence(before[0]) == sequence(after[0]) and before[2] == after[2]
    assert sorted(map(str, requests)) == sorted(map(str, wire.sent))
    assert any(s == "router_decision" for s, _, _ in wire.sent) == (value >= 0.803)
    if action == "early_exit" and value >= 0.803:
        assert len(wire.sent) == 2 and sum(e["event"] == "skipped_slot" for e in trace.events) == 2


def test_ballot_and_final_owners(wire):
    task, wire.answer = sample("hiddenbench-hidden")
    wire.responses = ["?", "?", "A"]
    result, trace = invoke(task, Gate(0), "full-heterogeneous")
    assert [agent for stage, agent, _ in wire.sent if stage == "vote_pre"] == ["debate_agent_A"] * 3 + [
        "debate_agent_B"
    ]
    assert len(result[3]["output_attempts"]) == 1
    wire.action = "early_exit"
    task, wire.answer = sample("gsm8k")
    wire.responses = ["bad", "ignored", "invalid", "7"]
    result, trace = invoke(task, Gate(1), "original")
    assert result[2] == "7" and len(result[3]["output_attempts"]) == 3
    assert [s for s, _, _ in wire.sent[-4:]] == [
        "debate_initial",
        "router_decision",
        "format_repair",
        "format_repair",
    ]


def test_unresolved_reservation(tmp_path):
    path = tmp_path / "events"
    row = dict(split="test", task_id=1, task_attempt="prior", call_id="c")
    journals.append(path, dict(row, event="work_reserved", work_id="w"))
    with pytest.raises(ValueError, match="Unresolved"):
        journals.interrupted_calls(path, {})
    with path.open("ab") as stream:
        stream.write(b'{"torn":')
    assert journals.recover(path, repair=True)[1] > 0


@pytest.mark.parametrize("dataset", SIZES)
def test_evaluator_fault_is_unresolved(dataset, monkeypatch):
    def crash(*a):
        raise RuntimeError("checker")

    monkeypatch.setattr(scoring, "grade", crash)
    task, text = sample(dataset)
    result = scoring.grade_prediction(task, text)
    assert result["correct"] is None and result["evaluation_error"] == "grader_failure"


def fixture_campaign(tmp_path, wire, monkeypatch):
    # Only the in-memory fixture bypasses asset checks. Never treat this as release evidence.
    wire.action = "early_exit"
    wire.answer = TAIL
    monkeypatch.setattr(checkpoints, "verified_gate", lambda p: dict(sha256="diagnostic"))
    monkeypatch.setattr(las, "get_or_create_gate_scorer", lambda **kw: Gate(1))

    def select(args, *a):
        row = task_row(
            "fixture",
            "public",
            "private-key",
            split="test",
            dataset=args.dataset,
            matched=True,
            observation_sha256=digest("public"),
            release_hash="fixture",
            debate_models=placement(dict.fromkeys("AB", WORKER), args.matched["condition"]),
            source_id="fixture",
            agents=["A", "B"],
            facts=["fact-1", "fact-2"],
        )
        return [[row]]

    monkeypatch.setattr(las, "select_tasks", select)
    root = matrix.create_campaign(tmp_path)
    cells = [
        dict(
            ids=["fixture"],
            cohort="pilot",
            track="masbench-reasoning",
            condition=c,
            seed=1234,
            selection_sha256=digest(["fixture"]),
            sensitivity_exclusions=[],
            operating_point="fixture",
            rule=dict(revision="fixture", assets_sha256="fixture", primary_metric="all_task_f1"),
            blockers=[],
            read_timeout_s=300,
            method_variant="diagnostic",
        )
        for c in ("original", "homogeneous-2")
    ]
    report = dict(
        experiment_id=root.name,
        cells=cells,
        deployments=deployments(LOCAL_MODELS)[1],
        branch="fixture",
        commit="fixture",
        source_hash="fixture",
        planned=2,
    )
    return root, report


def test_native_journals_replay_and_export(tmp_path, monkeypatch, wire):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    wire.statuses = [503, 200]
    matrix.execute(report, root, tmp_path / "fixture")
    assert len(wire.sent) == 5
    snapshots = [matrix.cell_path(root, c) / "experiment.router.pth" for c in report["cells"]]
    assert snapshots[0].samefile(snapshots[1])
    assert all("unique-tail-marker" not in str(p) for s, a, p in wire.sent if s == "router_decision")
    matrix.execute(report, root, tmp_path / "fixture")
    matrix.execute(report, root, tmp_path / "fixture", replay=True)
    assert len(wire.sent) == 5
    analysis.export(root, report)
    out = root / "analysis"
    summary = json.loads((out / "summary.json").read_text())
    assert summary["chat"]["raw_total_tokens"]["total"] == 650
    assert summary["chat"]["logical_calls"] == 4
    assert summary["chat"]["failed"] == summary["chat"]["retries"] == summary["chat"]["recovered"] == 1
    assert all(c["paired"] == c["graded"] == 1 for c in summary["cells"])
    assert all(c["exact_match"] == c["answered_f1"] == 0 for c in summary["cells"])
    work = analysis.read_rows(out / "requests.jsonl")
    assert len({r["work_id"] for r in work}) == 5
    assert sum(r["raw_output_tokens"] for r in work) == 150
    assert all(r["cost"] is None for r in work)
    assert all(r["missing_cost_reason"] == "missing versioned tariff" for r in work)
    for c in report["cells"]:
        path = matrix.cell_path(root, c)
        records = analysis.read_rows(path / "experiment.tasks.jsonl")
        assert records[0]["summary"]["final_code"] == TAIL
        assert records[0]["raw_response"] == TAIL
        assert json.loads((path / "experiment.replay.json").read_text())["grades"][0]["grade"]["valid_answer"]
        assert "unique-tail-marker" not in (out / "requests.jsonl").read_text()


@pytest.mark.parametrize("track", ["mbppplus", "humanevalplus"])
def test_matched_plus_reports_by_condition(tmp_path, wire, monkeypatch, track):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    problem, _, wire.answer, _ = cases(dataset_name(track))
    cell = report["cells"][0]
    cell["rule"]["primary_metric"] = "plus_pass_at_1"
    report["cells"] = [dict(cell, track=track, condition=c) for c in CONDITIONS]
    report["planned"] = len(CONDITIONS)

    def select(args, *unused):
        row = task_row("fixture", "Find the root.", problem["private"], matched=True, split="test",
                       source_id="fixture", release_hash="fixture", observation_sha256=digest("public"),
                       debate_models=placement(dict.fromkeys("ABC", WORKER), args.matched["condition"]))
        row.update(problem)
        return [[row]]

    monkeypatch.setattr(las, "select_tasks", select)
    monkeypatch.setattr("las_mbpp.evaluation.probe_grader", lambda plus: "synthetic-fixture-no-execution")
    monkeypatch.setattr(scoring, "grade_plus", lambda *a: {
        "base": dict(status="pass", passed=1, total=1), "plus": dict(status="fail", passed=0, total=1),
    })
    matrix.execute(report, root, tmp_path / "fixture")
    analysis.export(root, report)
    rows = analysis.read_rows(root / "analysis/tasks.jsonl")
    assert len(rows) == len(CONDITIONS)
    for cell, task in zip(report["cells"], rows):
        path = matrix.cell_path(root, cell)
        for name, passed in (("base", 1), ("augmented", 0)):
            result = json.loads((path / f"experiment.{name}.json").read_text())
            assert result["condition"] == task["condition"] == cell["condition"]
            assert result["tasks"][0]["artifact_hash"] == task["artifact_hash"]
            assert result["pass_at_1"] == passed == (task["score"] if result["primary"] else task["base_pass"])


def test_interrupted_retry_resumes_remaining_budget(tmp_path, wire, monkeypatch):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    wire.statuses = [503, 503, 200]
    with monkeypatch.context() as m:

        def interrupt(_):
            raise KeyboardInterrupt

        m.setattr(time, "sleep", interrupt)
        with pytest.raises(KeyboardInterrupt):
            matrix.execute(report, root, tmp_path / "fixture")
    assert len(wire.sent) == 1
    matrix.execute(report, root, tmp_path / "fixture")
    analysis.export(root, report)
    work = analysis.read_rows(root / "analysis/requests.jsonl")
    assert len(work) == 6
    assert [r["ordinal"] for r in work[:3]] == [1, 2, 3]
    assert len({r["call_id"] for r in work[:3]}) == 1 and work[2]["recovered"]
    assert work[0]["abandoned"] and work[1]["predecessor"] == work[0]["work_id"]


@pytest.mark.parametrize("bad,interrupt_at", [(1, None), (2, 1), (3, 2), (3, 3)])
def test_malformed_envelope_budget_and_usage(tmp_path, wire, monkeypatch, bad, interrupt_at):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    report.update(cells=report["cells"][:1], planned=1)

    def malformed(_, reply):
        if len(wire.sent) <= bad:
            reply["choices"] = [] if len(wire.sent) % 2 else [dict(message=None, finish_reason="stop")]

    wire.edit_reply = malformed
    if interrupt_at:
        observe = local_models.observe_http_result

        def interrupt(*args, **kwargs):
            observe(*args, **kwargs)
            if len(wire.sent) == interrupt_at:
                raise KeyboardInterrupt

        with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
            m.setattr(local_models, "observe_http_result", interrupt)
            matrix.execute(report, root, tmp_path / "fixture")
        assert len(wire.sent) == interrupt_at
    matrix.execute(report, root, tmp_path / "fixture")
    count = len(wire.sent)
    matrix.execute(report, root, tmp_path / "fixture")
    assert len(wire.sent) == count
    analysis.export(root, report)
    work = [r for r in analysis.read_rows(root / "analysis/requests.jsonl") if r["role"] == "debate_initial"]
    assert len(work) == min(3, bad + 1)
    assert len({w["call_id"] for w in work}) == len({w["wire_sha256"] for w in work}) == 1
    assert len({w["work_id"] for w in work}) == len(work)
    for i, w in enumerate(work):
        assert (w["ordinal"], w["remaining"], w["raw_total_tokens"]) == (i + 1, 2 - i, 130)
        assert w["predecessor"] == (work[i - 1]["work_id"] if i else None)
        assert w["error_class"] == ("malformed_response" if i < bad else None)
    assert work[-1]["exhausted"] == (bad == 3)
    assert work[-1]["recovered"] == (bad < 3)
    task, = analysis.read_rows(root / "analysis/tasks.jsonl")
    assert task["output_attempt"] == 1
    assert task["status"] == ("failed" if bad == 3 else "sealed")


@pytest.mark.parametrize("dataset", ["mmlu", "medxpertqa-text"])
def test_conflicting_choices_stop_without_reference_feedback(wire, dataset):
    task, _ = sample(dataset)
    task["options"] = "ABCD"
    wire.action = "early_exit"
    for answer in ("A.\nFinal answer: B", "Choice: A\nFinal answer: B",
                   "Final answer: B\nI choose option C.", "Final answer: C\nC is my final answer."):
        wire.sent.clear()
        wire.answer = answer
        result, _ = invoke(task, Gate(1), "original")
        assert [s for s, _, _ in wire.sent] == ["debate_initial", "router_decision"]
        assert not any("label-canary" in str(request) for _, _, request in wire.sent)
        attempt, = result[3]["output_attempts"]
        assert not attempt["retry_scheduled"] and result[2] == answer
        assert scoring.grade(dict(task, private=dict(label="B")), answer)["correct"] is False


def test_conflict_stops_repair_and_ballot_retries(wire):
    task, _ = sample("mmlu")
    task["options"] = "ABCD"
    wire.action = "early_exit"
    wire.responses = ["?", "ignored", "Final answer: B\nC!", "B"]
    result, _ = invoke(task, Gate(1), "original")
    assert [a["retry_scheduled"] for a in result[3]["output_attempts"]] == [True, False]
    assert wire.responses == ["B"]

    task, _ = sample("hiddenbench-hidden")
    task.update(options="ABCD", vote_mode="strict")
    wire.responses.clear()
    wire.answer = "Final answer: B\nC!"
    result, _ = invoke(task, Gate(1), "original")
    votes = result[3]["output_attempts"][-1]["votes"]
    assert votes["pre"]
    for group in votes.values():
        assert all(len(v["attempts"]) == 1 and v["label"] is None for v in group)


def test_interrupted_after_seal(tmp_path, wire, monkeypatch):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)

    def stop(*a):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(las.RunArtifacts, "grade_pending", stop)
        with pytest.raises(KeyboardInterrupt):
            matrix.execute(report, root, tmp_path / "fixture")
    assert len(wire.sent) == 2
    matrix.execute(report, root, tmp_path / "fixture")
    assert len(wire.sent) == 4
    path = matrix.cell_path(root, report["cells"][0]) / "experiment.grades.jsonl"
    journals.append(path, analysis.read_rows(path)[0])
    with pytest.raises(ValueError, match="duplicate"):
        analysis.export(root, report)


@pytest.mark.skipif(not os.getenv("LAS_TEST_TRAINED_GATE"), reason="external trained gate and tokenizer")
def test_trained_gate_routes(wire, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    path = Path(os.environ["LAS_TEST_TRAINED_GATE"])
    identity = checkpoints.verified_gate(path)
    scorer = las.DistilBertPassrateScorer(
        model_name=las.DEFAULT_GATE_MODEL_NAME, checkpoint_path=path, max_length=512
    )
    assert scorer.checkpoint == dict(identity, load_outcome="strict_load_succeeded")
    assert scorer.score(TAIL)[1] == 512
    task, _ = sample("mbpp-plus")
    task.update(function_name="add", description="Return the sum of a and b.")
    config = las.GateConfig(0.85, 0.07, 0.06, 0.02, 0.803)
    for body, action, passed, exit_early in (
        ("pass", "early_exit", False, False),
        ("return a + b", "early_exit", True, True),
        ("return a + b", "refinement", True, False),
    ):
        wire.sent.clear()
        wire.answer, wire.action = "def add(a, b):\n    " + body, action
        result, trace = invoke(task, scorer, "original", config)
        first = next(e for e in trace.events if e["event"] == "gate_result")
        assert (first["score"] >= config.threshold) == passed
        assert (wire.sent[1][0] == "router_decision") == passed
        assert (result[0][1]["stage_name"] == "final_output_unit") == exit_early
        assert (len(wire.sent) == 2) == exit_early


@pytest.fixture
def tiny_gate(tmp_path):
    torch = pytest.importorskip("torch")
    from transformers import (
        DistilBertConfig,
        DistilBertForSequenceClassification,
        DistilBertTokenizerFast,
    )

    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ndef\n")
    DistilBertTokenizerFast(vocab_file=str(vocab)).save_pretrained(tmp_path)
    config = DistilBertConfig(vocab_size=6, n_layers=1, n_heads=2, dim=8, hidden_dim=16, num_labels=2)
    model = DistilBertForSequenceClassification(config)
    model.save_pretrained(tmp_path)
    with torch.no_grad():
        model.classifier.weight.zero_()
        model.classifier.bias.copy_(torch.tensor([0.0, 3.0]))
    file = tmp_path / "fixture.pt"
    torch.save(model.state_dict(), file)
    return file


def test_gate_strict_plumbing_and_window(tmp_path, tiny_gate):
    import torch

    file = tiny_gate
    scorer = las.DistilBertPassrateScorer(model_name=str(tmp_path), checkpoint_path=file, max_length=512)
    score, tokens, _ = scorer.score(TAIL)
    assert tokens == 512 and score > 0.803
    assert scorer.checkpoint["load_outcome"] == "strict_load_succeeded"
    probe = matrix.gate_probe(las, scorer)
    assert probe["scheduler_requested"] and probe["decision"] == "passed_threshold_call_las"
    assert not matrix.gate_probe(las, Gate(0.1))["scheduler_requested"]
    with pytest.raises(ValueError):
        checkpoints.verified_gate(file)
    torch.save({}, file)
    with pytest.raises(RuntimeError, match="does not match"):
        las.DistilBertPassrateScorer(model_name=str(tmp_path), checkpoint_path=file, max_length=512)


def test_seeded_gate_identity(tiny_gate):
    def initialize(seed):
        return las.DistilBertPassrateScorer(
            model_name=str(tiny_gate.parent), checkpoint_path=None, max_length=512, seed=seed, revision=GATE_REVISION,
        )

    first = initialize(22)
    again = initialize(22)
    other = initialize(23)
    assert first.checkpoint == again.checkpoint
    assert first.score("def")[0] == again.score("def")[0]
    assert first.checkpoint["state_sha256"] != other.checkpoint["state_sha256"]
    assert first.checkpoint["tokenizer_sha256"] == other.checkpoint["tokenizer_sha256"]


@pytest.mark.parametrize("options", [
    ["pilot"], ["study"], ["resume", "--campaign", "missing"],
    ["pilot", "--cohort", "study", "--authorize-local"],
    ["study", "--cohort", "pilot", "--authorize-local"],
    ["study", "--variant", "untrained", "--gate", "weights", "--authorize-local"],
    ["study", "--gate-seed", "99", "--authorize-local"],
    ["study", "--variant", "untrained", "--gate-seed", "-1", "--authorize-local"],
])
def test_dispatch_guards(options, monkeypatch, wire):
    monkeypatch.setattr(matrix, "load_env_file", lambda: None)
    monkeypatch.setenv("LAS_LOCAL_ONLY", "1")
    with pytest.raises(SystemExit) as caught:
        matrix.main([*options, "--requirements", str(REQ)])
    assert caught.value.code == 2 and not wire.sent


@pytest.mark.parametrize("cohort", ["pilot", "study"])
@pytest.mark.parametrize("variant", VARIANTS)
def test_campaign_dispatch_resume_and_replay(cohort, variant, tiny_gate, monkeypatch, wire, tmp_path):
    """Real tiny gate and journals. Restrict the grid and script every HTTP response."""
    monkeypatch.setenv("LAS_LOCAL_ONLY", "1")
    monkeypatch.setattr(matrix, "load_env_file", lambda: None)
    monkeypatch.setattr(matrix, "CONDITIONS", ("original", "homogeneous-2"))
    rule = dict(revision="fixture", assets_sha256="fixture", primary_metric="exact_decimal_accuracy")
    contract = dict(tracks={"gsm8k": rule}, acceptance=dict(exposure_sensitivity_exclusions={}),
                    supplied_subset_seed=1, reference_selection_seed=2)
    selections = {name: {"gsm8k": [name + "-a", name + "-b"]} for name in ("pilot", "study")}
    monkeypatch.setattr(matrix, "frozen", lambda _: (contract, selections))

    def select(args, *unused):
        return [[task_row(
            key, "What is one plus one?", "2", split="test", dataset=args.dataset,
            matched=True, source_id=key, observation_sha256=digest(key), release_hash="fixture",
            debate_models=placement(dict.fromkeys("ABC", WORKER), args.matched["condition"]),
        ) for key in json.loads(args.task_ids)]]

    monkeypatch.setattr(matrix, "select_tasks", select)
    monkeypatch.setattr(las, "select_tasks", select)
    load_gate = las.get_or_create_gate_scorer

    def local_gate(**options):
        assert (options["checkpoint_path"] is None) == (variant == "untrained")
        options["model_name"] = str(tiny_gate.parent)
        return load_gate(**options)

    monkeypatch.setattr(las, "get_or_create_gate_scorer", local_gate)
    if variant == "trained":
        monkeypatch.setattr(checkpoints, "verified_gate", lambda path: checkpoints.checkpoint_identity(path, 0))
        source = ["--gate", str(tiny_gate)]
    else:
        monkeypatch.setattr(checkpoints, "verified_gate", lambda _: pytest.fail("Read trained checkpoint"))
        source = ["--gate-seed", "22"]

    def echo(payload, reply):
        prompt = payload["messages"][-1]["content"]
        if prompt.startswith("First code:"):
            first, _, last, _ = prompt.splitlines()
            reply["choices"][0]["message"]["content"] = first.split()[-1] + " " + last.split()[-1]

    wire.edit_reply, wire.answer, wire.action = echo, "2", "early_exit"
    original = las._run_task_pipeline_job
    jobs = []

    def interrupt(**kwargs):
        if len(jobs) == 1:
            raise KeyboardInterrupt
        jobs.append(kwargs["task"]["task_id"])
        return original(**kwargs)

    parent = tmp_path / "runs"
    common = ["--authorize-local", "--requirements", str(tmp_path)]
    with monkeypatch.context() as m:
        m.setattr(las, "_run_task_pipeline_job", interrupt)
        with pytest.raises(KeyboardInterrupt):
            matrix.main([cohort, "--root", str(parent), "--variant", variant, "--seed", "7", *source, *common])
    root, = parent.iterdir()
    manifest = root / "campaign.json"
    saved = json.loads(manifest.read_text())
    assert saved["status"] == "interrupted" and saved["cohort"] == cohort
    assert saved["method_variant"] == VARIANTS[variant] and saved["seed"] == 7
    assert saved["checkpoint"]["condition"] == variant + "_gate"
    if variant == "untrained":
        assert saved["checkpoint"]["seed"] == saved["gate_seed"] == 22
    first, second = [matrix.cell_path(root, c) for c in saved["cells"]]
    first_send = (first / "experiment.tasks.jsonl").read_bytes()
    assert jobs == [cohort + "-a"]
    count = len(wire.sent)
    campaign = ["--campaign", str(root)]
    resume = ["resume", *common, *campaign]
    other = "trained" if variant == "untrained" else "untrained"
    for options in (["--variant", other], ["--cohort", "study" if cohort == "pilot" else "pilot"],
                    ["--gate-seed", "37"]):
        with pytest.raises(SystemExit):
            matrix.main([*resume, *options])
    with pytest.raises(ValueError, match="provenance"):
        matrix.main([*resume, "--seed", "8"])
    assert len(wire.sent) == count
    monkeypatch.setattr(las, "_GATE_SCORER_CACHE", {})
    matrix.main(resume)
    assert json.loads(manifest.read_text())["status"] == "finished"
    assert (first / "experiment.router.pth").samefile(second / "experiment.router.pth")
    assert (first / "experiment.tasks.jsonl").read_bytes().startswith(first_send)
    assert len(analysis.read_rows(root / "probes.jsonl")) == 24
    count = len(wire.sent)
    matrix.main(["regrade", *campaign])
    matrix.main(["aggregate", *campaign])
    assert len(wire.sent) == count
    rows = analysis.read_rows(root / "analysis/tasks.jsonl")
    assert len(rows) == 4 and all(r["method_variant"] == VARIANTS[variant] and r["cohort"] == cohort for r in rows)
    assert [r["source_id"] for r in rows] == selections[cohort]["gsm8k"] * 2
    assert all(r["graded"] == 2 for r in json.loads((root / "analysis/summary.json").read_text())["cells"])
    saved["cells"][0]["method_variant"] = VARIANTS[other]
    with pytest.raises(ValueError, match="Mixed campaign"):
        analysis.export(root, saved)


def test_permanent_failed_votes_missing_roster_and_late_reply(wire, monkeypatch):
    wire.action = "early_exit"
    task, wire.answer = sample("hiddenbench-hidden")
    wire.statuses = [400, 400, 200, 200, 400]
    result, trace = invoke(task, Gate(1), "original")
    votes = result[3]["output_attempts"][0]["votes"]
    assert len(votes["post"]) == 1 and votes["post"][0]["error"]
    assert len(wire.sent) == 5 and not scoring.tally(task["agents"], votes["post"], "A")["complete"]
    client = LocalChatClient(max_tokens=None, temperature=0)
    client.timeout = 1e-10
    response = chat(client)
    assert response["failure_category"] == "timeout" and response["output_text"] == ""
    assert response["provider_usage"]["total_tokens"] == 130


def test_timeouts_and_unknown_echo(wire):
    def timeout(*_):
        raise httpx.ReadTimeout("fixture")

    wire.fail = timeout
    result = chat()
    assert result["failure_category"] == "timeout" and result["served_model"] is None
    assert len(wire.sent) == 1 and result["delivery_unknown"]


def test_partial_cost_and_quality():
    work = dict(
        kind="chat",
        served_model=WORKER,
        requested_model=WORKER,
        deployment_id="deployment",
        **analysis.counters({"raw_usage": dict(prompt_tokens=100, completion_tokens=30)}),
    )
    prices = dict(
        version="fixture",
        unit="credits",
        models={WORKER: dict(deployment_id="deployment", per_input_token=0.01, per_raw_output_token=0.02)},
    )
    assert analysis.cost(work, prices) == pytest.approx(1.6, abs=1e-9)
    assert analysis.cost(dict(work, served_model=None), prices) is None
    assert analysis.cost(dict(work, usage_complete=False), prices) is None
    assert analysis.valuation(dict(work, served_model=None), prices)[1] == ["missing served_model"]
    assert analysis.valuation(dict(work, deployment_id="other"), prices)[1] == ["deployment_id differs from tariff"]
    assert analysis.valuation(dict(work, usage_complete=False, usage_source="conflict"), prices)[1] == ["conflicting usage"]
    assert analysis.valuation(dict(kind="classifier"), prices)[1] == [
        "missing classifier_per_second", "missing classifier elapsed_s"
    ]
    assert analysis.valuation(work, dict(prices, version=None, unit=None))[1] == [
        "missing tariff version", "missing tariff unit"
    ]
    base = dict(
        admitted=True,
        submitted=True,
        status="sealed",
        grade_status="graded",
        paired=False,
        score=1,
        metric="accuracy",
        elapsed_s=3,
        valid=True,
        early_exit=False,
    )
    rows = [
        base,
        dict(base, score=0, status="timeout", valid=False, grade_status="method_failure"),
        dict(base, admitted=False, submitted=False, score=None, status="blocked"),
    ]
    summary = analysis.quality(rows)
    assert summary["score"] == summary["completion"] == 0.5 and summary["conditional_accuracy"] == 1
    assert analysis.quality(rows + [dict(base, score=None)])["score"] is None


def test_conflicting_retry_usage_rebuilt_from_raw_attempts(tmp_path, wire, monkeypatch):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    wire.statuses = [503, 200]

    def alter(request, reply):
        if len(wire.sent) == 1:
            reply["usage"] = dict(prompt_tokens=100, total_tokens=80)
        elif len(wire.sent) == 3:
            reply["usage"]["total_tokens"] = 131

    wire.edit_reply = alter
    matrix.execute(report, root, tmp_path / "fixture")
    path = matrix.cell_path(root, report["cells"][0])
    record, = analysis.read_rows(path / "experiment.tasks.jsonl")
    summary = record["summary"]
    assert summary["usage_conflict_attempts"] == 2
    assert summary["known_total_tokens"] == 130 and summary["total_tokens"] is None
    assert summary["known_total_tokens_covered_attempts"] == 1
    assert summary["known_total_tokens_covered_calls"] == 0
    sends = [a["attributes"] for call in record["calls"] for a in call["http_attempts"]]
    assert [a["total_tokens_difference"] for a in sends] == [None, None, 1]
    out = root / "analysis"
    analysis.export(root, report)
    work = analysis.read_rows(out / "requests.jsonl")
    rates = dict(unit="credits", version="test-only", classifier_per_second=0, models={
        w["served_model"]: dict(deployment_id=w["deployment_id"], per_input_token=1, per_raw_output_token=1)
        for w in work
    })
    tariff = tmp_path / "tariff.json"
    tariff.write_text(json.dumps(rates))
    for _ in range(2):
        analysis.export(root, report, tariff)
        work = analysis.read_rows(out / "requests.jsonl")
        assert len({w["work_id"] for w in work}) == len(work) == 5
        assert work[0]["status"] == "error" and work[0]["reported_total_tokens"] == 80
        assert work[2]["computed_total_tokens"] == 130 and work[2]["total_tokens_difference"] == 1
        for w in (work[0], work[2]):
            assert w["input_tokens"] == 100 and w["raw_total_tokens"] is None
            assert w["cost"] is None and "conflicting usage" in w["cost_issues"]
        summary = json.loads((out / "summary.json").read_text())
        assert summary["cost"]["total"] is None
        assert summary["chat"]["usage_conflicts"] == 2 and summary["chat"]["total_mismatches"] == 1
        assert summary["chat"]["raw_total_tokens"]["known"] == 390
        for counts in [summary["chat"], *analysis.read_rows(out / "rollups.jsonl")]:
            if counts["usage_conflicts"]:
                total = counts["raw_total_tokens"]
                assert total["total"] is None and total["missing"] == counts["usage_conflicts"]
    assert len(wire.sent) == 5


def test_exclusive_batch_charge(tmp_path, wire, monkeypatch):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    matrix.execute(report, root, tmp_path / "fixture")
    analysis.export(root, report)
    out = root / "analysis"
    work = analysis.read_rows(out / "requests.jsonl")
    scheduler = [w for w in work if w["served_model"] == SCHEDULER]
    assert len(scheduler) == 2
    charge = dict(
        charge_id="fixture-batch",
        deployment_id=scheduler[0]["deployment_id"],
        amount=20,
        shares={scheduler[0]["work_id"]: 0.25, scheduler[1]["work_id"]: 0.75},
    )
    rates = dict(
        unit="credits",
        version="test-only",
        classifier_per_second=0,
        models={
            w["served_model"]: dict(deployment_id=w["deployment_id"], per_input_token=0.01, per_raw_output_token=0)
            for w in work
        },
        shared_charges=[charge],
    )
    path = tmp_path / "rates.json"

    def rebuild():
        path.write_text(json.dumps(rates))
        analysis.export(root, report, path)

    rebuild()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["cost"]["total"] == 22
    assert [r["mean_cost"] for r in summary["cells"]] == [6, 16]
    priced = analysis.read_rows(out / "requests.jsonl")
    assert [w["cost"] for w in priced if w["charge_id"]] == [5, 15]
    assert all(w["cost_unit"] == "credits" for w in priced)
    rollups = analysis.read_rows(out / "rollups.jsonl")
    assert sum(r["cost"]["total"] for r in rollups if r["grain"] == "served_model") == 22
    del rates["models"][WORKER]["per_raw_output_token"]
    del rates["models"][SCHEDULER]
    rebuild()
    summary = json.loads((out / "summary.json").read_text())
    reason = "missing per_raw_output_token"
    assert summary["cost"]["total"] is None and summary["cost"]["known"] == 21
    assert summary["cost"]["missing"] == 1 and summary["cost_issues"] == {reason: 1}
    original, homogeneous = summary["cells"]
    assert original["cost_issues"] == {reason: 1} and original["mean_cost"] is None
    assert homogeneous["cost_issues"] == {} and homogeneous["mean_cost"] == 16
    for row in analysis.read_rows(out / "requests.jsonl"):
        assert row["missing_cost_reason"] == (reason if row["served_model"] == WORKER else None)
    rates["models"][WORKER]["per_raw_output_token"] = 0
    del rates["classifier_per_second"]
    rebuild()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["cost"]["total"] is None and summary["cost"]["known"] == 22
    assert summary["cost_issues"] == {"missing classifier_per_second": 2}
    assert all(r["cost"] is None for r in analysis.read_rows(out / "tasks.jsonl"))
    rates["shared_charges"].append(dict(charge, charge_id="again"))
    with pytest.raises(ValueError, match="shared"):
        rebuild()
    rates["shared_charges"].pop()
    charge["shares"][scheduler[0]["work_id"]] = 0.5
    with pytest.raises(ValueError, match="shared"):
        rebuild()
    charge["shares"] = {"unknown": 1}
    with pytest.raises(ValueError, match="shared"):
        rebuild()


def test_repair_resume_uses_saved_decision(wire, tmp_path, monkeypatch):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    wire.responses = ["", "ignore", "bad", "ok"]
    # A syntactically empty normalized answer is repairable. Connection errors are not format faults.
    wire.responses[0] = "the"
    with monkeypatch.context() as m:
        original = journals.append

        def interrupt(path, row):
            original(path, row)
            if row.get("event") == "output_attempt" and row["retry_scheduled"]:
                raise KeyboardInterrupt

        m.setattr(journals, "append", interrupt)
        with pytest.raises(KeyboardInterrupt):
            matrix.execute(report, root, tmp_path / "fixture")
    assert len(wire.sent) == 2
    matrix.execute(report, root, tmp_path / "fixture")
    assert [s for s, _, _ in wire.sent].count("router_decision") == 2
    assert len(wire.sent) == 5
    analysis.export(root, report)
    assert len(analysis.read_rows(root / "analysis/requests.jsonl")) == 5


def test_writer_collision(tmp_path):
    import fcntl

    with (
        journals.open_writer_lock(tmp_path / "lock") as first,
        journals.open_writer_lock(tmp_path / "lock") as second,
    ):
        fcntl.flock(first, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.parametrize("dataset", [k for k in SIZES if not k.endswith("-plus")])
def test_noncode_controls(dataset):
    from las_mbpp.controls import validate_grader
    from las_mbpp.releases import release

    checker = None
    if dataset in ("travelplanner-sole", "math500"):
        if not os.getenv("BENCHMARK_DATA_ROOT"):
            pytest.skip("requires offline pinned assets")
        checker = str(release("prm800k" if dataset == "math500" else dataset)[0])
    validate_grader(dataset, checker)


@pytest.mark.parametrize("dataset", ["mbpp-plus", "humaneval-plus"])
def test_suite_components_without_execution(dataset, monkeypatch):
    task, good, wrong, invalid = cases(dataset)

    def suites(task, code):
        count = len(task["private"]["plus_input"])
        ok = code == good or not count
        return {
            "base": dict(status="pass", passed=1, total=1),
            "plus": dict(status="pass" if ok else "fail", passed=count if ok else 0, total=count),
        }

    monkeypatch.setattr(scoring, "grade_plus", suites)
    matrix.validate_grader(dataset)
    assert scoring.grade(task, good)["correct"]
    result = scoring.grade(task, wrong)
    assert result["evalplus_base_correct"] and not result["evalplus_plus_correct"]
    assert not scoring.grade(task, invalid)["valid_answer"]
    task["private"]["plus_input"] = []
    assert scoring.grade(task, good)["correct"]


@pytest.mark.skipif(not REQ.exists() or not os.getenv("BENCHMARK_DATA_ROOT"), reason="external frozen assets")
def test_all_post_loader_pins(monkeypatch, tmp_path):
    from las_mbpp.matched import bind_tasks

    monkeypatch.setenv("LAS_OFFLINE", "1")
    for cohort in ("pilot", "study"):
        report = matrix.plan(REQ, cohort)
        for cell in report["cells"][::8]:
            args = las.parse_args(matrix.child_args(cell, tmp_path, tmp_path / "weights"), cell)
            (rows,) = submission.select_tasks(args, ["test"], None)
            assert [r["source_id"] for r in rows] == cell["ids"]
            with pytest.raises(ValueError, match="order drift"):
                bind_tasks(args, list(reversed(rows)))
            rows[0]["description"] += " changed"
            with pytest.raises(ValueError, match="drift"):
                bind_tasks(args, rows)


def test_format_exhaustion_preserves_single_graph(wire):
    task, _ = sample("gsm8k")
    wire.action, wire.answer = "early_exit", "missing"
    result, _ = invoke(task, Gate(1), "original")
    assert [s for s, _, _ in wire.sent] == ["debate_initial", "router_decision", "format_repair", "format_repair"]
    attempts = result[3]["output_attempts"]
    assert len(attempts) == 3 and not attempts[-1]["retry_scheduled"]
    assert len({a["producer_call_id"] for a in attempts}) == 3


def test_no_resend_with_unknown_dispatch(tmp_path, wire, monkeypatch):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    with monkeypatch.context() as m:
        save = journals.append

        def interrupt(path, row):
            save(path, row)
            if row.get("event") == "work_reserved":
                raise KeyboardInterrupt

        m.setattr(journals, "append", interrupt)
        with pytest.raises(KeyboardInterrupt):
            matrix.execute(report, root, tmp_path / "fixture")
    with pytest.raises(ValueError, match="Unresolved dispatch"):
        matrix.execute(report, root, tmp_path / "fixture")
    assert not wire.sent
    analysis.export(root, report)
    data = json.loads((root / "analysis/summary.json").read_text())
    assert data["pending_work"] == 1 and data["chat"]["sends"] == 0
    assert data["chat"]["raw_total_tokens"]["total"] is None
    path = matrix.cell_path(root, report["cells"][0]) / "experiment.events.jsonl"
    reserved = next(e for e in analysis.read_rows(path) if e["event"] == "work_reserved")
    receipt = {k: reserved[k] for k in ("run_id", "work_id", "call_id", "wire_sha256")}
    receipt.update(decision="not_executed", evidence="test lookup")
    journals.confirm_not_executed(path, receipt, digest(receipt), "test")
    matrix.execute(report, root, tmp_path / "fixture")
    analysis.export(root, report)
    work = analysis.read_rows(root / "analysis/requests.jsonl")
    assert work[0]["reconciled"] and work[0]["elapsed_s"] is None
    assert work[1]["ordinal"] == 2 and work[1]["predecessor"] == reserved["work_id"]


def test_gate_measured_before_interrupted_scheduler(tmp_path, wire, monkeypatch):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)

    def stop(stage, agent):
        if stage == "router_decision":
            raise KeyboardInterrupt

    wire.fail = stop
    with pytest.raises(KeyboardInterrupt):
        matrix.execute(report, root, tmp_path / "fixture")
    analysis.export(root, report)
    gates = analysis.read_rows(root / "analysis/classifier.jsonl")
    assert len(gates) == 1
    assert gates[0]["elapsed_s"] == 0.01 and gates[0]["action"] is None
    assert gates[0]["started_at"] <= gates[0]["ended_at"]
    assert gates[0]["decision"] == "passed_threshold_call_las"


def test_reject_inconsistent_gate_and_scheduler(tmp_path, wire, monkeypatch):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    matrix.execute(report, root, tmp_path / "fixture")
    cell = matrix.cell_path(root, report["cells"][0])
    path = cell / "experiment.events.jsonl"
    events = analysis.read_rows(path)
    gate = next(e for e in events if e["event"] == "gate_result")
    decision = next(e for e in events if e["event"] == "router_decision")
    worker = next(e for e in events if e["event"] == "llm_call_started")
    scheduler = next(e for e in events if e["event"] == "llm_call_started" and e["call_id"] == decision["call_id"])

    def reject(rows, message):
        path.write_bytes(b"".join(map(journals.json_line, rows)))
        with pytest.raises(ValueError, match=message):
            analysis.export(root, report)
        assert not (root / "analysis/summary.json").exists()

    reject([e for e in events if e not in (gate, decision)], "routing")
    reject(events + [gate], "routing")
    for target, change in (
        (gate, dict(classifier_elapsed_s=0.02)), (gate, dict(classifier_elapsed_s=-1)),
        (decision, dict(call_id="unknown")), (decision, dict(call_id=worker["call_id"])),
        (decision, dict(task_attempt="other")), (decision, dict(action="refinement")),
    ):
        reject([dict(e, **change) if e is target else e for e in events], "routing")
    for field, value in (("slot_id", "A"), ("role_class", "worker"), ("agent_name", "other")):
        reject([dict(e, call=dict(e["call"], **{field: value})) if e is scheduler else e
                for e in events], "scheduler")
    # A changed link in both event copies still disagrees with the sealed stage.
    tasks = cell / "experiment.tasks.jsonl"
    record, = analysis.read_rows(tasks)
    next(e for e in record["events"] if e["event"] == "router_decision")["call_id"] = worker["call_id"]
    tasks.write_bytes(journals.json_line(record))
    decision["call_id"] = worker["call_id"]
    # Validate even when the independent grade journal has not yet been written.
    (cell / "experiment.grades.jsonl").write_bytes(b"")
    reject(events, "stage")


def test_skipped_gate_has_no_scheduler(tmp_path, wire, monkeypatch):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    monkeypatch.setattr(las, "get_or_create_gate_scorer", lambda **kw: Gate(0))
    matrix.execute(report, root, tmp_path / "fixture")
    analysis.export(root, report)
    gates = analysis.read_rows(root / "analysis/classifier.jsonl")
    assert len(gates) > 2 and all(g["scheduler_call_id"] is None for g in gates)
    assert all(g["decision"] == "below_threshold_skip_las" for g in gates)


def test_reused_scheduler_does_not_duplicate_send(tmp_path, wire, monkeypatch):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    with monkeypatch.context() as m:
        def interrupt(*args):
            raise KeyboardInterrupt

        m.setattr(las.RunArtifacts, "save", interrupt)
        with pytest.raises(KeyboardInterrupt):
            matrix.execute(report, root, tmp_path / "fixture")
    matrix.execute(report, root, tmp_path / "fixture")
    analysis.export(root, report)
    gates = analysis.read_rows(root / "analysis/classifier.jsonl")
    assert len(wire.sent) == 4 and len(gates) == 3
    assert gates[0]["abandoned"] and not gates[1]["abandoned"]
    assert gates[0]["scheduler_call_id"] == gates[1]["scheduler_call_id"]


def test_all_public_roles_transport_recovery(wire):
    seen = set()

    def first_failure(stage, agent):
        if (stage, agent) not in seen:
            seen.add((stage, agent))
            raise httpx.ConnectError("interrupted connection")

    wire.fail = first_failure
    task, wire.answer = sample("hiddenbench-hidden")
    result, trace = invoke(task, Gate(1), "full-heterogeneous")
    assert result[2] == wire.answer
    attempts = [e for e in trace.events if e["event"] == "http_result"]
    assert all(not e["cap_flags"] for e in attempts)
    assert all(e["served_model"] is None for e in attempts if e["error_class"])
    assert {s for s, _ in seen} == {
        "vote_pre",
        "debate_initial",
        "debate_final",
        "consensus",
        "reflection",
        "verification",
        "error_correction",
        "router_decision",
        "vote_post",
    }
    assert sum(e["ordinal"] == 2 for e in attempts) == len(seen)


@pytest.mark.parametrize("dataset", ["mmlu", "medxpertqa-text"])
def test_sealed_conflict_and_replay(tmp_path, wire, monkeypatch, dataset):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    cell = report["cells"][0]
    report.update(cells=[cell], planned=1, tracks={dataset: dict(release_hash="fixture")})
    cell["track"] = dataset
    cell["rule"]["primary_metric"] = "generated_choice_accuracy" if dataset == "mmlu" else "answer_key_accuracy"
    task = task_row("fixture", "public", dict(label="B", subject="fixture"), split="test",
                    dataset=dataset, options="ABCD", matched=True, observation_sha256=digest("public"),
                    release_hash="fixture", debate_models=placement(dict.fromkeys("ABC", WORKER), "original"),
                    source_id="fixture")
    monkeypatch.setattr(las, "select_tasks", lambda *args: [[task]])
    wire.answer = "Final Answer: B\nI choose option C."
    matrix.execute(report, root, tmp_path / "fixture")
    path = matrix.cell_path(root, cell)
    originals = {p: p.read_bytes() for p in (path / "experiment.tasks.jsonl", path / "experiment.grades.jsonl")}
    for _ in range(2):
        matrix.execute(report, root, tmp_path / "fixture", replay=True)
        analysis.export(root, report)
        row, = analysis.read_rows(root / "analysis/tasks.jsonl")
        assert row["output_attempt"] == 1 and row["valid"] is False and row["score"] == 0
        assert not row["retry_policy_changed"]
    # An earlier parser might have rejected the same text but allowed another attempt.
    with monkeypatch.context() as m:
        m.setattr(scoring, "public_check", lambda task, text: (text, "invalid_format"))
        matrix.execute(report, root, tmp_path / "fixture", replay=True)
        replay = json.loads((path / "experiment.replay.json").read_text())
        assert replay["diagnostic_only"] and replay["metrics"]["complete_score"] is None
        assert replay["grades"][0]["requires_fresh_inference"]
        replay["grades"][0]["requires_fresh_inference"] = False
        (path / "experiment.replay.json").write_text(json.dumps(replay))
        with pytest.raises(ValueError, match="eligibility"):
            analysis.export(root, report)
    assert all(p.read_bytes() == value for p, value in originals.items())
    assert len(wire.sent) == 2


def test_sealed_replay_marks_parser_drift(tmp_path, wire, monkeypatch):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    wire.answer = "north"
    matrix.execute(report, root, tmp_path / "fixture")
    monkeypatch.setattr(scoring, "public_check", lambda task, text: (text, "changed"))
    matrix.execute(report, root, tmp_path / "fixture", replay=True)
    assert len(wire.sent) == 4
    analysis.export(root, report)
    for row in analysis.read_rows(root / "analysis/tasks.jsonl"):
        assert row["retry_policy_changed"] and row["score"] is None


def test_grade_and_replay_provenance(tmp_path, wire, monkeypatch):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    cell = report["cells"][0]
    cell["rule"]["assets_sha256"] = "contract-assets"
    report.update(cells=[cell], planned=1, tracks={cell["track"]: dict(release_hash="fixture")})
    matrix.execute(report, root, tmp_path / "fixture")
    path = matrix.cell_path(root, cell)
    grade_file = path / "experiment.grades.jsonl"
    replay_file = path / "experiment.replay.json"
    grade, = analysis.read_rows(grade_file)
    analysis.export(root, report)
    task, = analysis.read_rows(root / "analysis/tasks.jsonl")
    assert task["reference_ref"] == grade["reference_ref"] == ["fixture", "fixture"]
    assert task["assets_sha256"] == "contract-assets"
    with pytest.raises(ValueError, match="release"):
        analysis.export(root, dict(report, tracks={cell["track"]: dict(release_hash="other")}))

    # A valid replay must never hide a mismatched original grade.
    matrix.execute(report, root, tmp_path / "fixture", replay=True)
    replay = json.loads(replay_file.read_text())
    for field, value in {
        "complete": not grade["complete"], "extracted_answer": "changed",
        "split": "train", "reference_ref": ["fixture", "nonexistent"],
        "metric": "foreign_metric", "scorer_version": "a" * 64, "parser_version": "b" * 64,
        "artifact_hash": "other", "task_attempt_id": "other",
    }.items():
        grade_file.write_bytes(journals.json_line(dict(grade, **{field: value})))
        with pytest.raises(ValueError, match="grade"):
            analysis.export(root, report)
        with pytest.raises(ValueError, match="grade"):
            matrix.execute(report, root, tmp_path / "fixture", replay=True)
    grade_file.write_bytes(journals.json_line(grade))
    original, = replay["grades"]
    changed = dict(original, grade=dict(original["grade"], correct=not original["grade"]["correct"]))
    replay_file.write_text(json.dumps(dict(replay, grades=[changed])))
    with pytest.raises(ValueError, match="grade_changed"):
        analysis.export(root, report)
    for field in ("dataset", "release_hash", "grader_method", "metric", "signature", "run_id",
                  "code_sha256", "selected", "submitted", "graded"):
        replay_file.write_text(json.dumps(dict(replay, **{field: "a" * 64})))
        with pytest.raises(ValueError, match="grade|replay"):
            analysis.export(root, report)
    for field in ("metric", "reference_ref", "artifact_hash", "scorer_version", "task_attempt_id"):
        entry = dict(replay["grades"][0], **{field: "other"})
        replay_file.write_text(json.dumps(dict(replay, grades=[entry])))
        with pytest.raises(ValueError, match=field):
            analysis.export(root, report)
    replay_file.write_text(json.dumps(replay))
    analysis.export(root, report)
    assert len(wire.sent) == 2


def test_offline_output_preflight(tmp_path, wire, monkeypatch):
    report = {"commit": "test", "cells": [{"track": "gsm8k"}]}
    root = tmp_path / "existing"
    root.write_text("untouched")
    monkeypatch.setattr(las, "parse_args", lambda *a: (_ for _ in ()).throw(ValueError("invalid settings")))
    monkeypatch.setattr(matrix, "child_args", lambda *a: [])
    matrix.preflight(report, tmp_path / "missing", root)
    assert report["blocked_cells"] == 1 and root.read_text() == "untouched"
    assert {b.split(":")[0] for b in report["cells"][0]["blockers"]} == {
        "output root", "gate", "child configuration"
    }
    matrix.check_output(tmp_path / "fresh")
    assert not list((tmp_path / "fresh").iterdir()) and not wire.sent


def test_deployment_probes_before_admission(tmp_path, wire):
    registry, manifest = deployments(LOCAL_MODELS)
    report = dict(deployments=manifest, cells=[dict(blockers=[])])
    path = tmp_path / "probes.jsonl"

    def echo(payload, reply):
        prompt = payload["messages"][-1]["content"]
        if prompt.startswith("First code:"):
            first, padding, last, _ = prompt.splitlines()
            assert len(padding) > 20000
            reply["choices"][0]["message"]["content"] = first.split()[-1] + " " + last.split()[-1]

    wire.edit_reply = echo
    assert matrix.probe_deployments(report, registry, path)
    rows = analysis.read_rows(path)
    assert len(rows) == len(wire.sent) == 12
    assert {r["observed"] for r in rows if r["kind"] == "long"} == set(LOCAL_MODELS)
    assert "First code" not in path.read_text()
    wire.edit_reply = lambda *args: None
    assert not matrix.probe_deployments(report, registry)
    assert report["blocked_cells"] == 1 and len(report["cells"][0]["blockers"]) == 6


@pytest.mark.parametrize("options", [
    {"max_gen_len": 2}, {"extra": {"max_gen_len": None}}, {"extra": [{"unknown": 0}]},
    {"temperature": {"max_gen_len": 1}}, {"custom_ceiling": 0},
])
def test_wire_extensions_fail_closed(wire, monkeypatch, options):
    monkeypatch.setattr(local_models, "generation_options", lambda *a, **k: options)
    with pytest.raises(BindingError):
        chat()
    assert not wire.sent


def test_clipped_prompt_is_not_a_length_stop(wire):
    def clip_first(payload, reply):
        if len(wire.sent) == 1:
            reply["prompt_truncated"] = True

    wire.edit_reply = clip_first
    task, wire.answer = sample("gsm8k")
    wire.action = "early_exit"
    result, trace = invoke(task, Gate(1), "original")
    attempt = next(e for e in trace.events if e["event"] == "http_result")
    assert attempt["prompt_clipped"] and not attempt["truncated"]
    assert attempt["error_class"] == "prompt_clipped" and attempt["parameters"] == {"temperature": 0.7}
    assert result[3]["output_attempts"][0]["execution_error"] and len(wire.sent) == 2


@pytest.mark.parametrize("failure", [httpx.ConnectTimeout, httpx.PoolTimeout])
def test_pre_send_timeouts_may_retry(wire, failure):
    def fail(*_):
        if len(wire.sent) < 3:
            raise failure("before dispatch")

    wire.fail = fail
    assert chat()["ok"] and len(wire.sent) == 3


@pytest.mark.parametrize("failure", [httpx.ReadTimeout, httpx.WriteError, httpx.RemoteProtocolError])
def test_uncertain_dispatch_requires_receipt(tmp_path, wire, monkeypatch, failure):
    # The CLI forces local-only mode. Restore the caller's environment after this test.
    monkeypatch.setenv("LAS_LOCAL_ONLY", "1")
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    path = matrix.cell_path(root, report["cells"][0]) / "experiment.events.jsonl"

    def fail(*_):
        raise failure("possible server execution")

    wire.fail = fail
    with pytest.raises(local_models.UncertainDelivery):
        matrix.execute(report, root, tmp_path / "fixture")
    wire.fail = None
    with pytest.raises(ValueError, match="Unresolved dispatch"):
        matrix.execute(report, root, tmp_path / "fixture")
    assert len(wire.sent) == 1
    analysis.export(root, report)
    summary = json.loads((root / "analysis/summary.json").read_text())
    assert summary["pending_work"] == 1 and summary["chat"]["sends"] == 1
    assert summary["chat"]["raw_total_tokens"]["total"] is None
    result = next(e for e in analysis.read_rows(path) if e["event"] == "http_result")
    receipt = {k: result[k] for k in ("run_id", "work_id", "call_id", "wire_sha256")}
    receipt.update(decision="not_executed", evidence="test server lookup")
    (root / "campaign.json").write_text(json.dumps(report))
    file = tmp_path / "receipt.json"
    cmd = ["reconcile", "--campaign", str(root), "--receipt", str(file)]
    file.write_text(json.dumps(dict(receipt, wire_sha256="different")))
    with pytest.raises(ValueError):
        matrix.main(cmd)
    file.write_text(json.dumps(receipt))
    matrix.main(cmd)
    with pytest.raises(ValueError):
        matrix.main(cmd)
    assert len(wire.sent) == 1
    matrix.execute(report, root, tmp_path / "fixture")
    analysis.export(root, report)
    work = analysis.read_rows(root / "analysis/requests.jsonl")
    assert len(work) == 5 and work[0]["reconciled"] and work[0]["abandoned"]
    assert work[1]["predecessor"] == work[0]["work_id"] and work[1]["remaining"] == 1
    assert work[1]["recovered"] and work[1]["ordinal"] == 2


def test_last_uncertain_attempt_cannot_reopen_budget(tmp_path, wire, monkeypatch):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    path = matrix.cell_path(root, report["cells"][0]) / "experiment.events.jsonl"
    wire.statuses = [503, 503]

    def fail(*_):
        if len(wire.sent) == 3:
            raise httpx.ReadTimeout("lost reply")

    wire.fail = fail
    with pytest.raises(local_models.UncertainDelivery):
        matrix.execute(report, root, tmp_path / "fixture")
    result = [e for e in analysis.read_rows(path) if e["event"] == "http_result"][-1]
    receipt = {k: result[k] for k in ("run_id", "work_id", "call_id", "wire_sha256")}
    receipt.update(decision="not_executed", evidence="test server lookup")
    journals.confirm_not_executed(path, receipt, digest(receipt), "test")
    matrix.execute(report, root, tmp_path / "fixture")
    analysis.export(root, report)
    work = analysis.read_rows(root / "analysis/requests.jsonl")
    assert [w["ordinal"] for w in work if w["call_id"] == result["call_id"]] == [1, 2, 3]
    cell = json.loads((root / "analysis/summary.json").read_text())["cells"][0]
    assert cell["timed_out"] == 1 and cell["invalid"] == 0 and cell["failure_rate"] == 1


@pytest.mark.parametrize("first", ["", "   ", "answer"])
def test_repair_recovery_is_an_operation(tmp_path, wire, monkeypatch, first):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    wire.responses = [first, "ignored", "answer", "valid but wrong"]
    matrix.execute(report, root, tmp_path / "fixture")
    assert [s for s, _, _ in wire.sent[:4]] == [
        "debate_initial", "router_decision", "format_repair", "format_repair"
    ]
    analysis.export(root, report)
    summary = json.loads((root / "analysis/summary.json").read_text())
    assert summary["chat"]["retries"] == 2 and summary["chat"]["retried_operations"] == 1
    for row in (summary["chat"], summary["cells"][0]):
        assert row["format_recovered"] == row["recovered"] == 1
        assert row["transport_recovered"] == 0 and row["retry_recovery_rate"] == 1
    assert summary["cells"][0]["score"] == 0
    assert summary["cells"][1]["retry_recovery_rate"] is None


def test_export_rejects_missing_success_and_tampering(tmp_path, wire, monkeypatch):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    wire.statuses = [503, 200]
    matrix.execute(report, root, tmp_path / "fixture")
    path = matrix.cell_path(root, report["cells"][0]) / "experiment.events.jsonl"
    rows = analysis.read_rows(path)
    retry = next(r for r in rows if r["event"] == "http_result" and r["ordinal"] == 2)
    path.write_bytes(b"".join(journals.json_line(r) for r in rows if r.get("work_id") != retry["work_id"]))
    with pytest.raises(ValueError, match="physical evidence"):
        analysis.export(root, report)
    retry["raw_usage"]["prompt_tokens"] += 1
    path.write_bytes(b"".join(map(journals.json_line, rows)))
    with pytest.raises(ValueError, match="transport history"):
        analysis.export(root, report)


def test_distinct_terminal_rates(tmp_path, wire, monkeypatch):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    wire.statuses = [400]
    wire.answer = ""
    matrix.execute(report, root, tmp_path / "fixture")
    analysis.export(root, report)
    failed, invalid = json.loads((root / "analysis/summary.json").read_text())["cells"]
    assert failed["failure_rate"] == 1 and failed["invalid_output_rate"] == 0
    assert invalid["failure_rate"] == 0 and invalid["invalid_output_rate"] == 1
    assert invalid["retried_operations"] == 1 and invalid["retry_recovery_rate"] == 0
    empty = analysis.quality([])
    assert empty["failure_rate"] is empty["invalid_output_rate"] is empty["retry_recovery_rate"] is None


def test_transport_and_format_recovery_have_distinct_owners(tmp_path, wire, monkeypatch):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    wire.statuses = [200, 200, 503, 503, 200]
    wire.responses = ["", "ignored", "ignored", "ignored", "north"]
    matrix.execute(report, root, tmp_path / "fixture")
    analysis.export(root, report)
    chat = json.loads((root / "analysis/summary.json").read_text())["chat"]
    assert chat["retries"] == 3 and chat["retried_operations"] == 2
    assert chat["transport_recovered"] == chat["format_recovered"] == 1
    assert chat["retry_recovery_rate"] == 1


def test_finished_campaign_requires_every_unblocked_key(tmp_path, wire, monkeypatch):
    root, report = fixture_campaign(tmp_path, wire, monkeypatch)
    with pytest.raises(ValueError, match="Missing terminal task"):
        analysis.export(root, dict(report, status="finished"))


def test_common_c11_workflows(tmp_path):
    import subprocess
    import sys

    report = tmp_path / "workflow.json"
    subprocess.run([sys.executable, "-B", "tests/c11/workflow.py", "--driver", "tests/c11_driver.py",
                    "--json", str(report)], cwd=Path(__file__).resolve().parents[1], check=True)
    result = json.loads(report.read_text())
    assert result["passed"] == result["total"] == 31 and not result["failures"]


@pytest.mark.parametrize("dataset", ["hiddenbench-hidden", "hiddenbench-full"])
def test_c11_strict_post_only_and_replay(dataset, tmp_path, monkeypatch, wire):
    from c11_driver import campaign
    from las_mbpp.choice_policy import POLICY

    root, report, _, _ = campaign(tmp_path, wire, monkeypatch, dict(
        mode="ballot", options="ABCD", private_key="B", responses=[]))
    cell = report["cells"][0]
    cell["track"] = dataset
    if dataset.endswith("full"):
        cell["rule"]["primary_metric"] = "full_information_strict_majority"
    report["tracks"] = {dataset: dict(release_hash="fixture")}
    task = las.select_tasks(None)[0][0]
    task["dataset"] = dataset
    task["private_marker"] = "reference-marker"

    def edit(payload, reply):
        stage, agent, _ = wire.sent[-1]
        if stage == "vote_post" and agent != "debate_agent_C":
            reply["choices"][0]["message"]["content"] = " <answer>b</answer>\r\n"

    wire.edit_reply = edit
    matrix.execute(report, root, tmp_path / "gate")
    path = matrix.cell_path(root, cell)
    original = (path / "experiment.tasks.jsonl").read_bytes()
    before = len(wire.sent)
    matrix.execute(report, root, tmp_path / "gate", replay=True)
    replay = json.loads((path / "experiment.replay.json").read_text())
    entry, = replay["grades"]
    assert replay["choice_policy"] == replay["original_choice_policy"] == POLICY
    assert not entry["grade_changed"] and not entry["requires_fresh_inference"]
    assert not entry["grade"]["coordinator_correct"] and entry["grade"]["correct"]
    votes = entry["grade"]["vote_outcomes"]
    assert not votes["pre"]["strict_majority"]
    assert votes["post"]["complete"] and votes["post"]["correct_votes"] == 2
    assert len(wire.sent) == before and (path / "experiment.tasks.jsonl").read_bytes() == original
    assert "reference-marker" not in json.dumps(wire.sent)
    assert [a for s, a, _ in wire.sent if s == "vote_post"] == [f"debate_agent_{a}" for a in "ABC"]
    analysis.export(root, report)
    row, = analysis.read_rows(root / "analysis/tasks.jsonl")
    assert row["choice_policy"] == POLICY and row["score"] == 1
    assert row["option_labels"] == list("ABCD")
    assert row["response_sha256"] == json.loads(original)["output_attempts"][-1]["response_sha256"]
    # A previously accepted third vote now needs a repair. Even a two-vote
    # majority cannot stand in for a missing post-voter.
    old = scoring.ballot_result
    monkeypatch.setattr(scoring, "ballot_result",
                        lambda raw, opts: (None, False) if raw == "A" else old(raw, opts))
    matrix.execute(report, root, tmp_path / "gate", replay=True)
    changed, = json.loads((path / "experiment.replay.json").read_text())["grades"]
    assert changed["retry_path_changed"] and changed["requires_fresh_inference"]
    assert changed["grade"]["correct"] is None and len(wire.sent) == before


@pytest.mark.parametrize("responses,retry,gate", [
    (["?", "B / C", "B"], True, False),  # previously accepted repair is unreachable
    (["?", "?", "B / C"], False, False),  # conflict on last attempt, no fourth send
    (["Final Answer: B\nAlternative: C"], False, True),  # unchanged stop, changed gate signal
])
def test_c11_replay_reachable_history(tmp_path, monkeypatch, wire, responses, retry, gate):
    from c11_driver import campaign
    from las_mbpp.validation_history import inspect_history

    root, report, path, _ = campaign(tmp_path, wire, monkeypatch, dict(
        mode="answer", options="ABCD", private_key="B", responses=responses))
    with monkeypatch.context() as legacy:
        legacy.setattr(scoring, "choice_result", scoring._legacy_choice_result)
        matrix.execute(report, root, tmp_path / "gate")
    files = [path / f"experiment.{name}.jsonl" for name in ("tasks", "grades")]
    original = [f.read_bytes() for f in files]
    before = len(wire.sent)
    matrix.execute(report, root, tmp_path / "gate", replay=True)
    replay = json.loads((path / "experiment.replay.json").read_text())
    item, = replay["grades"]
    assert item["public_decision_changed"]
    assert item["retry_path_changed"] is retry and item["suppressed_repair"] is retry
    assert item["gate_path_changed"] is gate and item["requires_fresh_inference"] is gate
    assert len(wire.sent) == before and [f.read_bytes() for f in files] == original
    analysis.export(root, report)
    row, = analysis.read_rows(root / "analysis/tasks.jsonl")
    assert row["gate_path_changed"] is gate and row["retry_policy_changed"] is retry
    if retry or gate:
        assert json.loads(original[1])["score"]["correct"]
        assert item["grade"]["correct"] is None and row["score"] is None
        assert replay["diagnostic_only"] and replay["metrics"]["complete_score"] is None
    else:
        assert item["grade"]["correct"] is False and row["score"] == 0
    record = json.loads(original[0])
    task = las.select_tasks(None)[0][0]
    producer = record["output_attempts"][0]["producer_call_id"]
    call = next(c for c in record["calls"] if c["call_id"] == producer)
    call["response"] += "!"
    with pytest.raises(ValueError, match="digest"):
        inspect_history(task, record)
    del call["response"]
    assert inspect_history(task, record)[0]["missing_evidence"]


@pytest.mark.parametrize("finish", ["length", "max_tokens", "max_output_tokens", "timeout"])
def test_c11_incomplete_response_is_not_a_vote_or_answer(finish, wire):
    wire.answer = "A"
    wire.action = "early_exit"

    def edit(payload, reply):
        if wire.sent[-1][0] in ("debate_initial", "vote_post"):
            reply["choices"][0]["finish_reason"] = finish

    def late(stage, agent):
        if stage in ("debate_initial", "vote_post"):
            # Connection timeouts have known delivery status. Read timeouts
            # require reconciliation and are covered by the dispatch tests.
            raise httpx.ConnectTimeout("fixture")

    if finish == "timeout":
        wire.fail = late
    else:
        wire.edit_reply = edit
    task, _ = sample("mmlu")
    result, _ = invoke(task, Gate(1), "original")
    assert result[3]["score"]["execution_error"] == ("timeout" if finish == "timeout" else "provider_error")
    assert len(result[3]["output_attempts"]) == 1
    task, _ = sample("hiddenbench-hidden")
    result, _ = invoke(task, Gate(1), "original")
    group = result[3]["output_attempts"][0]["votes"]["post"]
    assert group and all(v["label"] is None for v in group)
    assert not scoring.tally(task["agents"], group, "A")["strict_majority"]
