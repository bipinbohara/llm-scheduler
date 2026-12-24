"""Native adapter for the shared workflow runner. No oracle or scenario IDs."""

from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory

import pytest

from las_mbpp import analysis, choice_policy, journals, scoring
from las_mbpp.benchmarks import task_row
from las_mbpp.cli import matrix
from las_mbpp.matched import WORKER, placement
from las_mbpp.validation_history import review_decision
from las_mbpp.workflows import mbpp_las_distilbert as las

# workflow.py loads the driver by file path, outside pytest's import path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from test_matched import Gate, fixture_campaign, scripted_wire
finally:
    sys.path.pop(0)


def campaign(tmp, wire, patch, request):
    root, report = fixture_campaign(tmp, wire, patch)
    cell = report["cells"][0]
    ballot = request["mode"] == "ballot"
    dataset = "hiddenbench-hidden" if ballot else "mmlu"
    cell.update(track=dataset, choice_policy=choice_policy.POLICY)
    cell["rule"]["primary_metric"] = "post_strict_majority_accuracy" if ballot else "generated_choice_accuracy"
    report.update(cells=[cell], planned=1, tracks={dataset: dict(release_hash="fixture")})
    private = request["private_key"] if ballot else dict(label=request["private_key"], subject="fixture")
    task = task_row("fixture", "Public question", private, split="test", dataset=dataset,
                    matched=True, options=request["options"], source_id="fixture",
                    observation_sha256="fixture", release_hash="fixture",
                    debate_models=placement(dict.fromkeys("ABC", WORKER), cell["condition"]))
    if ballot:
        task.update(agents=list("ABC"), facts=["fact-A", "fact-B", "fact-C"], vote_mode="strict")
        patch.setattr(las, "get_or_create_gate_scorer", lambda **kw: Gate(0))
    patch.setattr(las, "select_tasks", lambda *args: [[task]])
    wire.answer = "A"
    replies = iter(request["responses"] if "responses" in request else [request["raw"]])
    targeted = []

    def reply(payload, body):
        stage, agent, _ = wire.sent[-1]
        if (stage == "vote_post" and agent == "debate_agent_A" if ballot
                else stage in ("debate_initial", "format_repair")):
            targeted.append((stage, agent, payload["model"]))
            body["choices"][0]["message"]["content"] = next(replies)

    wire.edit_reply = reply
    return root, report, matrix.cell_path(root, cell), targeted


def submit(q, tmp, patch, wire):
    root, report, path, targeted = campaign(tmp, wire, patch, q)
    ballot = q["mode"] == "ballot"
    resumed = False
    if q["restart_after"]:
        append = journals.append

        def interrupt(file, entry):
            append(file, entry)
            if (entry.get("event") == ("ballot_attempt" if ballot else "output_attempt")
                    and entry["retry_scheduled"] and len(targeted) == q["restart_after"]):
                raise KeyboardInterrupt

        with patch.context() as interruption:
            interruption.setattr(journals, "append", interrupt)
            with pytest.raises(KeyboardInterrupt):
                matrix.execute(report, root, tmp / "gate")
        assert (path / "run_config.json").exists()
        resumed = True
    matrix.execute(report, root, tmp / "gate")
    records = analysis.read_rows(path / "experiment.tasks.jsonl")
    record, = records
    result, = analysis.read_rows(path / "experiment.grades.jsonl")
    assert result["choice_policy"] == choice_policy.POLICY
    score = result["score"]
    attempts = record["output_attempts"]
    if ballot:
        vote, = [v for v in attempts[-1]["votes"]["post"] if v["agent"] == "A"]
        history = vote["attempts"]
        label = vote["label"]
        credit = score["vote_outcomes"]["post"]["individual_correct"]["A"]
        conflict = history[-1]["conflicting_choices"]
        ordinals = [a["ordinal"] for a in history]
        owners = [a["call_id"] for a in history]
    else:
        label, credit = score["parsed_prediction"], score["correct"]
        conflict = attempts[-1]["output_format_error"] == scoring.CHOICE_CONFLICT
        ordinals = [a["index"] for a in attempts]
        owners = [a["producer_call_id"] for a in attempts]
    assert len(set((agent, model) for _, agent, model in targeted)) == 1
    calls = {c["call_id"]: c for c in record["calls"]}
    assert [calls[k]["repair_of"] for k in owners] == [None, *owners[:-1]]
    raw = calls[owners[-1]]["response"]
    assert sha256(raw.encode()).hexdigest() == calls[owners[-1]]["response_sha256"]
    return dict(sends=len(targeted), ordinals=ordinals, commits=len(records),
                status="conflict" if conflict else "accepted" if label else "malformed",
                label=label, credit=int(credit), committed_sha256=sha256(raw.encode()).hexdigest(),
                resumed=resumed)


def regrade(q, tmp, patch, wire):
    root, report, path, _ = campaign(tmp, wire, patch, q)
    if q["prior_error"]:
        with patch.context() as failure:
            failure.setattr(scoring, "grade", lambda *a: (_ for _ in ()).throw(RuntimeError("grader down")))
            with pytest.raises(RuntimeError, match="Unresolved evaluation error"):
                matrix.execute(report, root, tmp / "gate")
    else:
        matrix.execute(report, root, tmp / "gate")
    before = len(wire.sent)
    seal = path / "experiment.tasks.jsonl"
    grades = path / ("experiment.grade_errors.jsonl" if q["prior_error"] else "experiment.grades.jsonl")
    originals = {p: p.read_bytes() for p in (seal, grades)}
    scores = []
    rejected = False
    if q["tamper"]:
        # Mutate only a scratch copy of the full campaign.
        import shutil
        copy = tmp / "copy" / root.name
        shutil.copytree(root, copy)
        other = copy / seal.relative_to(root)
        changed = json.loads(originals[seal])
        changed["output_attempts"][-1]["prediction"] += "!"
        other.write_bytes(journals.json_line(changed))
        with pytest.raises(ValueError, match="Sealed artifact changed"):
            matrix.execute(report, copy, tmp / "gate", replay=True)
        rejected = True
    else:
        components = []
        for _ in range(2):
            matrix.execute(report, root, tmp / "gate", replay=True)
            report_row, = json.loads((path / "experiment.replay.json").read_text())["grades"]
            components.append(report_row["grade"])
            scores.append(int(report_row["grade"]["correct"]))
        assert components[0] == components[1]
    return dict(inference_calls=len(wire.sent)-before, tamper_rejected=rejected, scores=scores,
                original_retained=all(p.read_bytes() == data for p, data in originals.items()))


def summarize(outcomes):
    rows = []
    for index, outcome in enumerate(outcomes):
        status = {"BLOCKED": "blocked", "TIMEOUT": "timeout", "INFERENCE_FAILED": "failed"}.get(outcome, "sealed")
        unresolved = outcome == "EVALUATION_FAILED"
        rows.append(dict(task_key=index, admitted=status != "blocked", submitted=status != "blocked",
                         metric="generated_choice_accuracy", status=status, paired=False, early_exit=False,
                         elapsed_s=None, grade_status="unresolved" if unresolved else "graded" if status == "sealed"
                         else "method_failure", score=None if unresolved else int(outcome == "CORRECT"),
                         valid=None if unresolved else outcome in {"CORRECT", "INCORRECT"}))
    report = analysis.quality(rows)
    return dict(admitted=report["admitted"], valid=report["valid"], primary=report["score"],
                conditional=report["conditional_accuracy"])


def run_case(request):
    with pytest.MonkeyPatch.context() as patch, TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
        patch.setattr(socket.socket, "connect", lambda *a: pytest.fail("Unexpected network call"))
        wire = scripted_wire(patch)
        if request["kind"] == "summary":
            return summarize(request["outcomes"])
        if request["kind"] == "history":
            original = deepcopy(request)
            public = dict(dataset="mmlu", options=request["options"], matched=True)
            review = review_decision(public, request["raw"], request["ordinal"], request["retry_scheduled"],
                                     ballot=request["mode"] == "ballot")
            return dict(retry_now=review["retry_now"], retry_path_changed=review["retry_path_changed"],
                        input_unchanged=original == request, inference_calls=len(wire.sent))
        return {"submit": submit, "regrade": regrade}[request["kind"]](request, Path(tmp), patch, wire)
