"""Native offline C11 exercises. No scenario IDs, expected grades or model endpoints."""

from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import shutil
import socket
import sys
from tempfile import TemporaryDirectory

import pytest

from las_mbpp import analysis, benchmarks, evaluation, journals, math_code_policy as policy, run_artifacts, scoring
from las_mbpp.cli import matrix
from las_mbpp.matched import WORKER, digest, placement
from las_mbpp.releases import PRM
from las_mbpp.run_artifacts import RunArtifacts
from las_mbpp.workflows import mbpp_las_distilbert as las, submission

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from test_matched import Gate, fixture_campaign, scripted_wire
finally:
    sys.path.pop(0)


def checksum(text):
    return sha256(text.encode()).hexdigest()


def metric(track):
    return "prm800k_accuracy" if track == policy.MATH else "plus_pass_at_1"


def task_fixture(q, key):
    """Synthetic release boundary. Only the grader gets the addition oracle."""
    track = q["track"]
    dataset = benchmarks.dataset_name(track)
    public, oracle = q.get("public", {}), q.get("private", {})
    stub = public.get("prompt", "")
    if track == policy.MATH:
        private = oracle.get("key", "2")
        question = "Give one expression."
    else:
        question = "Return the sum." if not stub else stub
        if "canonical_solution" in oracle:
            private = dict(oracle)
        else:
            def inputs(suite):
                triples = oracle.get(suite, [[2, 3, 5]])
                assert all(x + y == expected for x, y, expected in triples)
                return [[x, y] for x, y, _ in triples]

            signature = "" if stub else f"def {public['entry_point']}(x, y):\n"
            private = dict(task_id="HumanEval/0" if stub else "Mbpp/3", atol=0,
                           canonical_solution=signature + "    return x + y\n",
                           base_input=inputs("base"), plus_input=inputs("extra"))
        private.update(prompt=stub, entry_point=public["entry_point"], marker="private-oracle-canary")
    task = benchmarks.task_row(key, question, private, matched=True, dataset=dataset, split="test",
                               source_id=key, observation_sha256=digest(question), release_hash="fixture",
                               debate_models=placement(dict.fromkeys("ABC", WORKER), "original"))
    if track == policy.MATH:
        task["checker"] = str(Path(os.environ["C11_RELEASE_ROOT"]) / "prm800k" / "grading")
    else:
        task.update(function_name=public["entry_point"], evalplus=benchmarks.PLUS_NAMES[dataset],
                    prompt_stub=stub)
    return task


class Campaign:
    def __init__(self, q, tmp, patch, wire):
        self.q, self.tmp, self.wire, self.patch = q, tmp, wire, patch
        self.root, self.report = fixture_campaign(tmp, wire, patch)
        cell = self.report["cells"][0]
        history = q["kind"] == "history"
        ids = ["fixture", "sibling"] if history else ["fixture"]
        cell.update(track=q["track"], ids=ids, selection_sha256=digest(ids))
        cell["rule"]["primary_metric"] = metric(q["track"])
        self.report.update(cells=[cell], planned=len(ids), tracks={q["track"]: dict(release_hash="fixture")})
        self.path = matrix.cell_path(self.root, cell)
        self.seal = self.path / "experiment.tasks.jsonl"
        tasks = [task_fixture(q, key) for key in ids]
        patch.setattr(las, "select_tasks", lambda *args: [tasks])
        # The ungated correction path owns the final response in historical
        # cells. Other submissions follow the scheduler's selected worker.
        if history:
            patch.setattr(las, "get_or_create_gate_scorer", lambda **kw: Gate(0))
        target = "error_correction" if history else "debate_initial"
        ordinary = "2" if q["track"] == policy.MATH else "def solve(x, y): return x + y"
        if history:
            responses = [*q["earlier_attempts"], q["raw"] if q["history_complete"] else ordinary]
            if q["previous_retry"]:
                responses.append(ordinary)
            responses.append(ordinary)
        else:
            responses = q["responses"] if "responses" in q else [q["raw"]]
        replies = iter(responses)
        self.targeted = []
        self.seals = []
        self.checks = []
        self.isolated = []
        self.exposed = False
        self.before_seal = False
        self.fail_checker = q.get("inject") == "checker_failure"
        wire.answer = ordinary

        def reply(payload, body):
            stage, actor, _ = wire.sent[-1]
            self.exposed |= "private-oracle-canary" in json.dumps(payload)
            if stage in (target, "format_repair"):
                raw = next(replies)
                if stage == "format_repair":
                    prompt = payload["messages"][-1]["content"]
                    assert "submission format was invalid" in prompt
                self.targeted.append((actor, payload["model"], checksum(raw), digest(payload)))
                body["choices"][0]["message"]["content"] = raw

        wire.edit_reply = reply
        inspect = policy.inspect_submission
        pipeline = las.run_pipeline_for_task

        def guarded(public, raw):
            self.exposed |= bool(set(public) - {"matched", "dataset", "function_name", "prompt_stub", "evalplus"})
            return inspect(public, raw)

        def graph(**kwargs):
            task = kwargs["task"]
            self.exposed |= "private" in task or bool(task["tests"]) or "private-oracle-canary" in str(task)
            return pipeline(**kwargs)

        patch.setattr(policy, "inspect_submission", guarded)
        patch.setattr(las, "run_pipeline_for_task", graph)
        append = journals.append

        def persist(path, entry):
            if path == self.seal and history and not q["history_complete"] and entry["task_id"] == ids[0]:
                # Simulate a legacy writer that retained a terminal result but
                # discarded its producer response. Leave the seal intact.
                entry = deepcopy(entry)
                owner = entry["output_attempts"][-1]["producer_call_id"]
                next(c for c in entry["calls"] if c["call_id"] == owner).pop("response")
            append(path, entry)
            if path == self.seal:
                self.seals.append((entry["task_id"], len(wire.sent), entry["artifact_hash"]))

        patch.setattr(journals, "append", persist)
        grade, invoke = scoring.grade, evaluation._invoke

        def observe(task, *args, **kwargs):
            self.before_seal |= task["task_id"] not in {key for key, _, _ in self.seals}
            self.checks.append((task["task_id"], len(wire.sent)))
            if self.fail_checker:
                self.fail_checker = False
                raise RuntimeError("Injected checker outage")
            return grade(task, *args, **kwargs)

        def isolate(runtime, data, timeout):
            result = invoke(runtime, data, timeout)
            if "problem" in data:
                self.isolated.append((runtime, checksum(data["code"]), result))
            return result

        patch.setattr(scoring, "grade", observe)
        patch.setattr(evaluation, "_invoke", isolate)

    def execute(self, *, replay=False, root=None):
        matrix.execute(self.report, root or self.root, self.tmp / "gate", replay=replay)

    def regrade(self):
        self.execute(replay=True)
        return json.loads((self.path / "experiment.replay.json").read_text())["grades"]

    def original(self):
        filename = "grade_errors" if self.q.get("inject") == "checker_failure" else "grades"
        return analysis.read_rows(self.path / f"experiment.{filename}.jsonl")

    def archived(self):
        return {p.name: sha256(p.read_bytes()).hexdigest() for p in self.path.glob("*.jsonl")}

    def submit(self):
        point = self.q.get("restart_after", 0)
        if point:
            append = journals.append

            def interrupt(path, entry):
                append(path, entry)
                if entry.get("event") == "output_attempt" and entry["index"] == point:
                    raise KeyboardInterrupt

            with self.patch.context() as interruption:
                interruption.setattr(journals, "append", interrupt)
                with pytest.raises(KeyboardInterrupt):
                    self.execute()
            assert not self.seals

        self.execute()
        record, = analysis.read_rows(self.seal)
        row, = self.original()
        config = json.loads((self.path / "run_config.json").read_text())
        attempts = record["output_attempts"]
        terminal = attempts[-1]
        score = row["score"]
        assert row["artifact_hash"] == digest(terminal)
        assert [a["response_sha256"] for a in attempts] == [t[2] for t in self.targeted]
        assert len({t[:2] for t in self.targeted}) == 1
        assert checksum(record["raw_response"]) == terminal["validator_input_sha256"]
        assert record["raw_response"] == terminal["validator_input"]
        assert row["math_code_policy"] == terminal["math_code_policy"]
        if self.q["track"] != policy.MATH and terminal["public_valid"]:
            runtime, source, suites = self.isolated[-1]
            assert runtime == row["sandbox"]["runtime"]
            assert source == score["executed_sha256"] == terminal["artifact_sha256"]
            assert suites == score["suites"]
        if self.q["kind"] == "polynomial":
            before = len(self.wire.sent)
            count = len(self.isolated)
            result, = self.regrade()
            grade = result["grade"]
            assert grade == score
            return dict(base_pass=grade["evalplus_base_correct"], augmented_pass=grade["evalplus_plus_correct"],
                        credit=int(grade["correct"]), base_count=grade["suites"]["base"]["total"],
                        extra_count=grade["suites"]["plus"]["total"], inference_calls=len(self.wire.sent)-before,
                        isolated=len(self.isolated) > count and row["sandbox"]["backend"] in ("bwrap", "docker"),
                        graded_before_seal=self.before_seal)
        expected = f"prm800k@{PRM}" if self.q["track"] == policy.MATH else "evalplus@0.3.1"
        return dict(attempts=len(self.targeted), ordinals=[a["index"] for a in attempts],
                    operation_ids=len({a["operation_id"] for a in attempts}), commits=len(self.seals),
                    raw_sha256=checksum(record["raw_response"]), resumed=bool(config["resume_history"]),
                    public_valid=terminal["public_valid"], credit=int(score["correct"]),
                    secret_exposed=self.exposed, graded_before_seal=self.before_seal,
                    parser_version=terminal["math_code_policy"], grader_version_recorded=row["grader_version"] == expected,
                    post_seal_sends=len(self.wire.sent)-self.seals[0][1])

    def offline(self):
        if self.fail_checker:
            with pytest.raises(RuntimeError, match="Unresolved evaluation error"):
                self.execute()
        else:
            self.execute()
        original, = self.original()
        before = len(self.wire.sent)
        archive = self.archived()
        scores = []
        rejected = False
        after_tamper = 0
        if self.q["inject"] == "tamper":
            copy = self.tmp / "corrupt" / self.root.name
            shutil.copytree(self.root, copy)
            seal = copy / self.seal.relative_to(self.root)
            row, = analysis.read_rows(seal)
            row["output_attempts"][-1]["prediction"] += "!"
            seal.write_bytes(journals.json_line(row))
            count = len(self.checks)
            with pytest.raises(ValueError, match="Sealed artifact changed"):
                self.execute(root=copy, replay=True)
            rejected = True
            after_tamper = len(self.checks) - count
        else:
            for _ in range(2):
                replay, = self.regrade()
                scores.append(int(replay["grade"]["correct"]))
        initial = original["score"]["correct"]
        return dict(inference_calls=len(self.wire.sent)-before, original_retained=self.original() == [original],
                    archive_unchanged=archive == self.archived(), tamper_rejected=rejected,
                    offline_scores=scores, initial_credit=None if initial is None else int(initial),
                    grade_calls_after_tamper=after_tamper)

    def history(self):
        q = self.q
        # Write an archived cell with the historical retry bit at the selected
        # operation. Restore the real policy before inspecting any history.
        configure = RunArtifacts.configure
        stage_check = las.stage_check
        identity = run_artifacts.identity

        def legacy_config(run, settings, tasks):
            settings.pop("math_code_policy")
            return configure(run, settings, tasks)

        def legacy_identity(task):
            # Older HumanEval+ rows only included the stub in the description.
            if task["dataset"] == "humaneval-plus":
                return identity(dict(task, prompt_stub=""))
            return identity(task)

        def previous(task, text, stage):
            check = stage_check(task, text, stage)
            if (stage in ("error_correction", "format_repair") and task["task_id"] == "fixture"
                    and len(self.targeted) == q["ordinal"] and q["history_complete"]):
                reason = "previous_format" if q["previous_retry"] else None
                check.update(output_format_error=reason, passed_all=not reason, code=text)
            return check

        with self.patch.context() as legacy:
            legacy.setattr(RunArtifacts, "configure", legacy_config)
            legacy.setattr(run_artifacts, "identity", legacy_identity)
            legacy.setattr(las, "stage_check", previous)
            legacy.setattr(submission, "stage_check", previous)
            self.execute()
        records = analysis.read_rows(self.seal)
        attempts = records[0]["output_attempts"]
        assert len(records) == 2 and attempts[q["ordinal"]-1]["retry_scheduled"] == q["previous_retry"]
        before = len(self.wire.sent)
        archive = self.archived()
        focal, sibling = self.regrade()
        assert not sibling["retry_path_changed"]
        analysis.export(self.root, self.report)
        rows = analysis.read_rows(self.root / "analysis/tasks.jsonl")
        decisions = focal["decisions"]
        current = None if focal["missing_evidence"] else decisions[q["ordinal"]-1]["retry_now"]
        if focal["missing_evidence"]:
            trajectory = "unknown"
        elif focal["suppressed_repair"]:
            trajectory = "shorter"
            assert focal["diagnostic_ordinal"] == len(decisions) < len(attempts)
            assert focal["grade"]["correct"] is None
            diagnostic = focal["diagnostic_grade"]
            if q["track"] == policy.MATH:
                assert diagnostic["parsed_prediction"] == decisions[-1]["prediction"]
            else:
                assert diagnostic["executed_sha256"] == checksum(decisions[-1]["prediction"])
            assert attempts[-1]["producer_call_id"] != attempts[len(decisions)-1]["producer_call_id"]
        elif focal["additional_send_required"]:
            trajectory = "longer"
        else:
            trajectory = "unchanged"
        return dict(current_retry=current, trajectory=trajectory, allowed_pairs=sum(r["paired"] for r in rows),
                    inference_calls=len(self.wire.sent)-before, archive_unchanged=archive == self.archived())

    def evidence(self):
        records = analysis.read_rows(self.seal)
        return dict(sends=self.targeted, seals=self.seals, grades=self.checks, isolated=self.isolated,
                    secret_exposed=self.exposed, graded_before_seal=self.before_seal,
                    archives=self.archived(), attempts=[
                        {k: a[k] for k in ("index", "operation_id", "producer_call_id", "predecessor",
                                          "retry_scheduled", "response_sha256", "validator_input_sha256",
                                          "artifact_sha256", "public_valid", "remaining_allowance")}
                        for r in records for a in r["output_attempts"]
                    ])


def coverage(q):
    rows = []
    for i, state in enumerate(q["states"]):
        status = {"blocked": "blocked", "timeout": "timeout", "inference_failed": "failed"}.get(state, "sealed")
        unresolved = state == "unresolved"
        rows.append(dict(task_key=i, status=status, admitted=status != "blocked", submitted=status != "blocked",
                         score=None if unresolved else int(state == "correct"), valid=state in ("correct", "wrong"),
                         grade_status="unresolved" if unresolved else "graded" if status == "sealed" else "method_failure",
                         metric=metric(q["track"]), early_exit=False, paired=False, elapsed_s=None,
                         base_pass=state == "correct"))
    before = analysis.quality(rows)
    for row in rows:
        if row["grade_status"] == "unresolved":
            row.update(grade_status="graded", score=1, valid=True, base_pass=True)
    after = analysis.quality(rows)
    return dict(planned=before["planned"], admitted=before["admitted"], blocked=before["blocked"],
                unresolved=before["unresolved"], primary=before["score"],
                provisional_numerator=before["provisional_numerator"],
                after_resolving_as_correct=[after["provisional_numerator"], after["admitted"]])


def run_case(request):
    with pytest.MonkeyPatch.context() as patch, TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
        patch.setattr(socket.socket, "connect", lambda *a: pytest.fail("Unexpected network call"))
        wire = scripted_wire(patch)
        kind = request["kind"]
        evidence = {}
        if kind == "summary":
            result = coverage(request)
        else:
            campaign = Campaign(request, Path(tmp), patch, wire)
            result = {"submit": campaign.submit, "polynomial": campaign.submit,
                      "history": campaign.history, "regrade": campaign.offline}[kind]()
            if os.getenv("C11_V2_EVIDENCE"):
                evidence = campaign.evidence()
        if output := os.getenv("C11_V2_EVIDENCE"):
            journals.append(Path(output), dict(request_sha256=digest(request), kind=kind, track=request["track"],
                                               result=result, **evidence))
        return result
