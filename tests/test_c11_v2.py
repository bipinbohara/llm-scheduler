"""Scheduler integration checks independent of the external acceptance runner."""

from copy import deepcopy
import os

import pytest

from c11_v2_driver import Campaign
from test_matched import Gate, invoke, scripted_wire
from las_mbpp import analysis, benchmarks, math_code_policy as policy, scoring
from las_mbpp.matched import WORKER, digest, observation, placement
from las_mbpp.validation_history import inspect_history, review_decision
from las_mbpp.workflows import mbpp_baseline, mbpp_las_distilbert as las

PUBLIC = dict(dataset="humaneval-plus", evalplus="humaneval", matched=True,
              function_name="solve", prompt_stub="def solve(x, y):\n")


def test_missing_suite_and_candidate_timeout(monkeypatch):
    task = dict(PUBLIC, private=dict(base_input=[[1, 2]]))
    assert scoring.grade_prediction(task, "return x+y")["evaluation_error"] == "grader_failure"
    task["private"]["plus_input"] = []
    monkeypatch.setattr(scoring, "grade_plus", lambda *a: {
        "base": dict(status="timeout", passed=0, total=1), "plus": dict(status="pass", passed=0, total=0)})
    score = scoring.grade_prediction(task, "while True: pass")
    assert score["valid_answer"] and not score["correct"] and score["execution_status"] == "timeout"


def test_no_fallback_checker_or_private_repair():
    public = dict(dataset="math500", matched=True)
    assert scoring.grade_prediction(dict(public, private="2"), "2")["evaluation_error"] == "grader_failure"
    assert review_decision(public, "[2", 1, False)["retry_now"]
    assert not review_decision(public, "[2", 3, False)["retry_path_changed"]
    assert not review_decision(PUBLIC, "pass", 1, True)["retry_now"]


@pytest.mark.parametrize("direct", [True, False])
def test_ungated_submission_uses_correction_owner(monkeypatch, direct):
    wire = scripted_wire(monkeypatch)
    wire.answer = "    return x + y\n"
    task = dict(PUBLIC, split="test", task_id="public", description="Add two numbers.", tests=[],
                private={"never": "private-canary"})
    if direct:
        def baseline(**kwargs):
            names = ("task", "run_id", "client", "model", "eval_timeout_sec", "tests_preview_limit")
            return mbpp_baseline.run_pipeline_for_task(**{k: kwargs[k] for k in names})

        monkeypatch.setattr(las, "run_pipeline_for_task", baseline)
    result, _ = invoke(task, Gate(0), "original")
    attempt, = result[3]["output_attempts"]
    assert attempt["validator_input"] == wire.answer
    assert attempt["artifact_kind"] == "body" and result[2] == "def solve(x, y):\n    return x + y"
    assert "error_correction_agent" in attempt["operation_id"]
    assert all("private-canary" not in str(payload) for _, _, payload in wire.sent)


@pytest.mark.skipif(not os.getenv("BENCHMARK_DATA_ROOT"), reason="needs the pinned HumanEval+ release")
def test_loader_to_grade_and_offline_replay(monkeypatch, tmp_path):
    wire = scripted_wire(monkeypatch)
    raw = "\n    a, b = 0, 1\n    for _ in range(n): a, b = b, a+b\n    return a\n\n"
    q = dict(track=policy.HUMAN, kind="submit", public=dict(entry_point="fib", prompt="def fib(n):\n"),
             responses=[raw])
    campaign = Campaign(q, tmp_path, monkeypatch, wire)

    def load():
        task, = benchmarks.load_tasks("humaneval-plus", "test", task_ids=["HumanEval/55"],
                                      native_loader=None, limit=None)
        assert task["prompt_stub"] == task["private"]["prompt"]
        assert task["description"].count(task["prompt_stub"]) == 1
        task.update(matched=True, observation_sha256=observation(task),
                    debate_models=placement(dict.fromkeys("ABC", WORKER), "original"))
        return task

    task = load()
    ids = [task["task_id"]]
    campaign.report["cells"][0].update(ids=ids, selection_sha256=digest(ids))
    campaign.report["tracks"][policy.HUMAN]["release_hash"] = task["release_hash"]
    monkeypatch.setattr(las, "select_tasks", lambda *a: [[load()]])
    result = campaign.submit()
    assert result["credit"] == 1 and not result["graded_before_seal"]
    record, = analysis.read_rows(campaign.seal)
    sealed, = record["output_attempts"]
    assert sealed["validator_input"] == record["raw_response"] == raw
    assert sealed["prediction"].count(task["prompt_stub"].rstrip()) == 1
    assert sealed["artifact_sha256"] != sealed["response_sha256"]
    before = campaign.archived()
    report, = campaign.regrade()
    assert report["grade"]["correct"] and not report["gate_path_changed"]
    assert report["grade"]["executed_sha256"] == sealed["artifact_sha256"]
    assert campaign.archived() == before
    for field in ("validator_input", "validator_input_sha256", "operation_id"):
        changed = deepcopy(record)
        changed["output_attempts"][0][field] += "!"
        with pytest.raises(ValueError, match="sealed validator"):
            inspect_history(task, changed, stamped=True)
    assert inspect_history(dict(task, prompt_stub=""), record, stamped=True)[0]["missing_evidence"]
    # A changed raw response on a separate copy must fail even if the code is unchanged.
    changed = deepcopy(record)
    changed["raw_response"] = raw.strip()
    with pytest.raises(ValueError, match="Sealed response"):
        inspect_history(task, changed, stamped=True)


def test_math_gate_keeps_graph_text(monkeypatch):
    wire = scripted_wire(monkeypatch)
    wire.action = "early_exit"
    wire.answer = "  " + r"\boxed{2}" + "  "
    task = dict(dataset="math500", matched=True, split="test", task_id="math", description="One expression",
                function_name="", prompt_stub="", private="3")
    gate = Gate(1)
    result, _ = invoke(task, gate, "original")
    assert gate.inputs == [wire.answer.strip()]
    assert result[2] == "2"
    attempt, = result[3]["output_attempts"]
    assert attempt["validator_input"] == wire.answer and not attempt["retry_scheduled"]


def test_method_failure_and_unavailable_checker_are_distinct():
    from las_mbpp.experiment_report import benchmark_metrics

    summary = dict(dataset="mbpp-plus", math_code_policy=policy.VERSION)
    grades = [dict(valid_answer=True, correct=True, evalplus_base_correct=True,
                   suites={k: {"status": "pass"} for k in ("base", "plus")}),
              dict(execution_error="timeout", valid_answer=None, correct=None)]
    rows = [dict(summary=summary, grade=g, method_status=g.get("execution_error", "submitted")) for g in grades]
    report = benchmark_metrics(rows, 2)
    assert report["complete_score"] == report["base_pass_at_1"] == 0.5
    assert report["unresolved"] == 0
    rows[1].update(grade=dict(evaluation_error="grader_timeout", valid_answer=None, correct=None),
                   method_status="submitted")
    report = benchmark_metrics(rows, 2)
    assert report["complete_score"] is None and report["unresolved"] == 1
