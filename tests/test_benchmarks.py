"""Boundary fixtures for public contracts, private grades and the native report."""

import json
import os
import subprocess
import sys

import pytest

from las_mbpp import benchmarks, evaluation, planning, scoring
from las_mbpp.experiment_report import benchmark_metrics, call_metrics, distribution, excel_cell, plus_reports
from las_mbpp.math_grader import expression
from las_mbpp.prompts import evidence
from las_mbpp.releases import stage_database
from las_mbpp.scoring import ballot, choice, grade, number, public_check, tally


def metrics(dataset, grades):
    rows = [{"summary": {"dataset": dataset}, "grade": g, "output_attempts": [{}]} for g in grades]
    return benchmark_metrics(rows, len(rows))


def test_strict_choice_decimal_and_medical():
    assert choice("I considered A\nFinal choice: (b)", "ABCD") == "B"
    assert choice("Answer:\nB", "ABCD") == "B"
    for text in ("Answer: C.", "B because", "Answer: A\nAnswer: B", "<answer>B</answer>", "E"):
        assert choice(text, "ABCD") is None
    assert number("−.50") == number("-0.5")
    assert number("1,200.00") == number("1200")
    for text in ("12,00", "1e3", "5.", "about 42", "$2", "5 days", ""):
        assert number(text) is None
    with pytest.raises(ValueError):
        grade({"dataset": "gsm8k", "private": "bad"}, "1")
    task = dict(dataset="medxpertqa-text", options="ABCDE", private=dict(label="E", question_type="Reasoning"))
    a, b = grade(task, "(e)"), grade(task, "F")
    assert a["correct"] and not b["valid_answer"]
    assert metrics(task["dataset"], [a, b])["by_question_type"]["Reasoning"]["accuracy"] == 0.5


@pytest.mark.parametrize("other", [
    "A", "A.", "A)", "(a).", "**A**", r"\boxed{A}", "Choice: A",
    "Option A is my answer", "Answer: A", "Final choice: A", "<answer>A</answer>", "A or B",
    ">A", "C and D", "(A) .", "A:", "(A)?", "A。",
])
def test_single_choice_rejects_competing_declarations(other):
    for text in (other + "\r\nFinal answer: B", "Final answer: B\n" + other):
        assert ballot(text, "ABCD") is None
        for dataset in ("mmlu", "medxpertqa-text"):
            task = dict(dataset=dataset, options="ABCD", private=dict(label="B"))
            assert public_check(task, text)[1]
            result = grade(task, text)
            assert result["parsed_prediction"] is None
            assert not result["valid_answer"] and not result["correct"]


@pytest.mark.parametrize("other", [
    "C", "C!", "- C", "Answer C", "I choose option C.", "C is my final answer.",
    "My final answer is C.", "I choose C.", "My answer is C", "1. C", "Answer: C",
])
def test_agreement_depends_on_the_label_not_the_key(other):
    for dataset in ("mmlu", "medxpertqa-text"):
        task = dict(dataset=dataset, matched=True, options="ABCD", private=dict(label="B"))
        for label, expected in (("B", None), ("C", "C")):
            field = "Final Answer: " + label
            for text in (field + "\n" + other, other + "\r\n" + field):
                assert choice(text, "ABCD") == ballot(text, "ABCD") == expected
                assert scoring.stage_check(task, text, "debate")["passed_all"] is bool(expected)
                score = grade(task, text)
                assert score["parsed_prediction"] == expected
                assert score["valid_answer"] is bool(expected)
                assert score["correct"] is False
        assert grade(task, "Final Answer: B\nC is wrong.")["correct"]
        assert grade(dict(task, private=dict(label="C")), "Final Answer: C\n" + other)["correct"]
        assert choice("Final Answer: C\n" + other, "AB") is None


def test_single_choice_allows_rationale_and_an_item_specific_key():
    for text in ("A is unlikely.\nFinal answer: (J)", "Final choice:\nJ\nA is unlikely."):
        assert choice(text, "ABCDEFGHIJ") == ballot(text, "ABCDEFGHIJ") == "J"
        assert choice(text, "ABCD") is None


def test_selection_and_balanced_sampling(monkeypatch):
    tasks = [dict(task_id=i, private={"subject": i % 57}) for i in range(57 * 30)]
    selected = benchmarks.balanced_mmlu(tasks)
    assert len({t["task_id"] for t in selected}) == 1425
    assert set(benchmarks.Counter(t["private"]["subject"] for t in selected[:500]).values()) == {8, 9}
    monkeypatch.setattr(benchmarks, "release", lambda _: (None, "hash"))
    monkeypatch.setattr(benchmarks, "project", lambda *_: [benchmarks.task_row(x, x, "3") for x in "ab"])
    monkeypatch.setitem(benchmarks.SIZES, "gsm8k", 2)
    kwargs = dict(dataset="gsm8k", split="test", native_loader=None)
    ordered = benchmarks.load_tasks(**kwargs, limit=0, task_ids=["b", "a"])
    assert [r["task_id"] for r in ordered] == ["b", "a"]
    for ids, limit in ((["b", "b"], 0), (["x"], 0), (["a"], 1), ([], 0), (None, -1)):
        with pytest.raises(ValueError):
            benchmarks.load_tasks(**kwargs, limit=limit, task_ids=ids)


def test_vote_channel_complete_roster_and_task_weighting():
    for raw in ("<think>a</think><answer>b</answer>", "draft</think>B", "Answer: B"):
        assert ballot(raw, "AB") == "B"
    for raw in ("<think>a</think>(B)", "</think></think>B", "a</think>Answer: B", "<think>B"):
        assert ballot(raw, "AB") is None
    votes = [dict(agent=a, label=v) for a, v in zip("ABC", "AAB", strict=True)]
    assert tally("ABC", votes, "A")["strict_majority"]
    assert not tally("ABC", votes[:2], "A")["complete"]
    duplicate = tally("ABC", [*votes, votes[0]], "A")
    assert duplicate["missing"] == 1 and duplicate["duplicates"] == ["A"]
    assert not tally("ABC", votes + [dict(agent="D", label="A")], "A")["complete"]
    assert tally("ABCD", votes + [dict(agent="D", label="B")], "A")["tie"]
    grades = []
    for agents, label in (("ABC", "A"), ("ABCD", "B")):
        task = dict(dataset="hiddenbench-hidden", private="A", agents=agents, options="AB", vote_mode="strict")
        group = [dict(agent=a, label=label) for a in agents]
        grades.append(grade(task, "A", {"pre": group, "post": group}))
    post = metrics(task["dataset"], grades)["post"]
    assert post["mean"] == post["strict_majority"] == 0.5
    assert post["pooled"] == 3 / 7


def test_evidence_is_positional_and_separate_from_gold():
    task = dict(dataset="hiddenbench-hidden", agents=["A", "B"], facts=["canary-a", "canary-b"])
    assert evidence(task, "B", 2).endswith("\n- canary-b")
    assert "canary-a" not in evidence(task, "B", 1)
    task.update(dataset="hiddenbench-full")
    assert evidence(task, "A", 0).endswith("canary-a\ncanary-b")
    task.update(agents=["A"])
    with pytest.raises(ValueError):
        evidence(task, "A", 1)


def test_reasoning_and_scheduling():
    task = dict(dataset="masbench-reasoning", private="red red blue")
    scores = metrics(task["dataset"], [grade(task, "red blue"), grade(task, "")])
    assert scores["all_task_f1"] == .4 and scores["answered_f1"] == .8 and scores["exact_match"] == 0
    assert grade(dict(task, private="red"), "Final answer: red")["f1"] == .5
    assert not grade(task, "Final answer")["valid_answer"]
    calendars = [[[1900, 1920]], [], [], [], []]
    task = dict(dataset="masbench-scheduling", private=dict(calendars=calendars, solutions=[[192, 194]]))
    assert grade(task, "Day 2 08:00–08:20")["correct"]
    assert scoring.slot("Day 1 23:40-24:00") == 1420
    assert scoring.slot("Day 1 8:00-8:20") is None
    assert scoring.slot("Day 2 08:01-08:21") is None
    calendars[-1].append([1939, 1940])
    outcome = grade(task, "Day 2 08:00-08:20")
    assert outcome["reference_slot_correct"] and not outcome["calendar_feasible"] and not outcome["correct"]


def test_meeting_format_does_not_consult_constraints():
    start = "You start at Park at 9:00AM."
    meet = " You meet Lee for 10 minutes from 9:00AM to 9:10AM."
    row = dict(constraints=[["Park", "9:00AM"], ["Lee", "Park", "9:00AM to 9:30AM", 10]],
               golden_plan=[start, meet], dist_matrix={})
    task = dict(dataset="natural-plan-meeting", private=row)
    assert grade(task, start + meet.replace("10", "15"))["correct"]
    invalid = grade(task, start + meet + " Broken.")
    assert invalid["released_count_match"] and not invalid["correct"]
    wrong = start.replace("Park", "Station")
    assert public_check(task, wrong)[1] is None and not grade(task, wrong)["valid_answer"]
    assert not grade(task, None)["correct"]


def test_itinerary_shape_and_skipped_constraints(tmp_path):
    day = dict.fromkeys(planning.FIELDS, "-")
    day.update(days=1, current_city="From X To Y")
    text = json.dumps([day])
    assert planning.itinerary(text, 1)
    for bad in (text.replace("1", "true"), text.replace("From X To Y", "from X"),
                text.replace('"days": 1', '"days": 1, "days": 1'), "x" * 64001):
        assert planning.itinerary(bad, 1) is None
    query = dict(days=1, local_constraint=dict.fromkeys(planning.HARD))
    common = dict.fromkeys(planning.COMMON, (True, "ok"))
    result = planning.grade_travel([day], query, lambda *_: common, lambda *_: {"valid_cost": (False, "expensive")})
    assert result["delivered"] and not result["correct"]
    common["is_valid_information_in_sandbox"] = (False, "missing")
    skipped = planning.grade_travel([day], query, lambda *_: common, lambda *_: pytest.fail("must skip"))
    counts = metrics("travelplanner-sole", [result, skipped])["constraints"]
    assert counts["valid_cost"]["failed"] == counts["valid_cost"]["not_checked"] == 1
    assert counts["valid_cuisine"]["applicable"] == 0
    import zipfile

    path = tmp_path / "db.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for prefix in ("a", "b"):
            archive.writestr(f"{prefix}/database/accommodations/clean_accommodations_2022.csv", "")
    with pytest.raises(ValueError):
        stage_database(path, tmp_path / "db")


def test_math_screen_and_timeout(monkeypatch):
    assert expression(r"\boxed{\frac{1}{2}}") == r"\frac{1}{2}"
    assert expression("(-1,5]") == "(-1,5]" and expression("[0,1)") == "[0,1)"
    for invalid in ("(x]", "[", "$$3$$", "x)", "1\n2", r"$\boxed{2}$", "a" * 4001, "{" * 26 + "}" * 26):
        assert expression(invalid) is None

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("math", 10)

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        grade(dict(dataset="math500", private="3"), "2")


def test_plus_preserves_generator_and_refuses_bad_entry():
    pytest.importorskip("evalplus.sanitize")
    code = "def gen():\n    yield 42\ndef target():\n    return next(gen())"
    assert scoring.inspect_code("```python\n" + code + "\n```", "target") == (code, None)
    for bad in ("", "def f(): pass", "async def target(): pass", "def target("):
        assert scoring.inspect_code(bad, "target")[1]


def test_sandbox_unavailable_fails_closed(monkeypatch):
    evaluation._probe_grader.cache_clear()
    monkeypatch.setenv("LAS_GRADER_BACKEND", "docker")
    monkeypatch.setattr(evaluation, "DOCKER", ["/nonexistent-docker"])
    with pytest.raises(RuntimeError, match="isolated Docker"):
        evaluation.probe_grader()
    monkeypatch.setenv("LAS_GRADER_BACKEND", "bwrap")
    monkeypatch.setattr(evaluation.shutil, "which", lambda *a, **kw: None)
    with pytest.raises(RuntimeError, match="Bubblewrap"):
        evaluation.probe_grader()
    monkeypatch.setenv("LAS_GRADER_BACKEND", "host")
    with pytest.raises(ValueError, match="LAS_GRADER_BACKEND"):
        evaluation.probe_grader()


def test_pinned_image_never_falls_back(monkeypatch):
    evaluation._probe_grader.cache_clear()
    monkeypatch.setenv("LAS_GRADER_BACKEND", "auto")
    monkeypatch.setenv("LAS_OFFLINE", "1")
    monkeypatch.setattr(evaluation, "_bubblewrap_command", lambda: pytest.fail("unexpected fallback"))
    calls = []

    def probe(image, data, timeout):
        calls.append((image, data))
        return {"ready": 1}

    monkeypatch.setattr(evaluation, "_invoke", probe)
    monkeypatch.setenv("LAS_EVALPLUS_IMAGE", "sha256:" + "x" * 64)
    with pytest.raises(RuntimeError, match="isolated Docker"):
        evaluation.probe_grader(True)
    assert not calls
    image = "sha256:" + "a" * 64
    monkeypatch.setenv("LAS_EVALPLUS_IMAGE", image)
    with pytest.raises(RuntimeError, match="isolated Docker"):
        evaluation.probe_grader(True)
    assert calls == [(image, {"probe": True})]


def test_offline_docker_probes_are_bound_to_the_image(monkeypatch):
    monkeypatch.setenv("LAS_GRADER_BACKEND", "auto")
    monkeypatch.setenv("LAS_OFFLINE", "1")
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("offline build or pull"))
    calls = []

    def ready(image, data, timeout):
        calls.append(image)
        return {"ready": True}

    monkeypatch.setattr(evaluation, "_invoke", ready)
    images = ["sha256:" + digit * 64 for digit in "bc"]
    try:
        for image in images:
            monkeypatch.setenv("LAS_EVALPLUS_IMAGE", image)
            assert evaluation.grader_metadata(True) == dict(
                grader_backend="docker", grader_runtime=image, grader_image=image)
            assert evaluation.probe_grader(True) == image
        assert calls == images
    finally:
        evaluation._probe_grader.cache_clear()


def test_docker_grade_boundary_and_timeout_cleanup(monkeypatch):
    commands = []

    def docker(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="container-id\n")

    def expire(command, payload, timeout):
        assert command == [*evaluation.DOCKER, "start", "-ai", "container-id"]
        assert json.loads(payload) == {"code": "candidate-marker"} and timeout == 2
        raise TimeoutError

    monkeypatch.setattr(subprocess, "run", docker)
    monkeypatch.setattr(evaluation, "_exchange", expire)
    with pytest.raises(TimeoutError):
        evaluation._invoke(evaluation.BASE, {"code": "candidate-marker"}, 2)
    create, cleanup = commands
    assert {"--network=none", "--read-only", "--user=65534:65534", "--cap-drop=ALL",
            "--security-opt=no-new-privileges", "--pull=never", "--pids-limit=128",
            "--memory=4g", "--cpus=1", evaluation.BASE} <= set(create)
    assert "candidate-marker" not in str(create) and create[-1] == "docker"
    assert cleanup == [*evaluation.DOCKER, "rm", "-f", "container-id"]


def test_native_grade_is_disposable(tmp_path, monkeypatch):
    marker = tmp_path / "host-only"
    marker.touch()
    monkeypatch.setenv("LAS_HOST_SENTINEL", "private")
    checks = [
        "assert 'LAS_HOST_SENTINEL' not in os.environ",
        f"assert not os.path.exists({str(marker)!r})",
        "assert (os.getuid(), os.getgid()) == (65534, 65534)",
        "assert {name for _, name in socket.if_nameindex()} == {'lo'}",
        "assert os.statvfs('/').f_flag & os.ST_RDONLY",
        "assert not os.path.exists('/tmp/las-previous-grade')",
        "with open('/tmp/las-previous-grade', 'x') as out: out.write('created')",
    ]
    if evaluation.grader_metadata(False)["grader_backend"] == "bwrap":
        checks += [
            "assert resource.getrlimit(resource.RLIMIT_AS) == (4 * 1024**3,) * 2",
            "assert resource.getrlimit(resource.RLIMIT_NPROC) == (128, 128)",
            "assert resource.getrlimit(resource.RLIMIT_CPU) == (180, 180)",
        ]
    for _ in range(2):
        result = evaluation.run_native_evaluation("import os, socket, resource", "", checks, 10)
        assert result["passed_all"], result["feedback_text"]


def test_measurement_coverage_and_spreadsheet():
    calls = [dict(provider_usage=dict(input_tokens=7, output_tokens=0), http_attempts=[{}, {}], retry_waits=[1])]
    result = call_metrics(calls)
    assert result["known_input_tokens"] == 7 and result["measured_total_tokens"] is None
    assert result["provider_retry_seconds"] == 1 and result["http_retries"] == 1
    counts = [{"attributes": {"provider_usage": dict(input_tokens=1, output_tokens=0)}}, {}]
    result = call_metrics([{**calls[0], "http_attempts": counts}])
    assert result["measured_total_tokens"] == 8 and result["known_input_tokens_covered_attempts"] == 2
    assert distribution([False, 2])["mean"] == 2
    assert excel_cell("=1") == "'=1" and len(excel_cell("x" * 40000)) == 32767


def test_paired_plus_denominators():
    items = [dict(split="test", task_id=k) for k in range(4)]
    settings = dict(dataset="mbpp-plus", workflow="las_distilbert", model="worker",
                    matched=dict(seed=1234, condition="original", method_variant="fixture"))
    good = dict(valid_answer=True, correct=True, evalplus_base_correct=True, evalplus_plus_correct=True,
                suites=dict(base=dict(status="pass"), plus=dict(status="pass")))
    invalid = dict(valid_answer=False, correct=False, evalplus_base_correct=False, evalplus_plus_correct=False,
                   suites=dict(base=dict(status="invalid"), plus=dict(status="invalid")))
    records = {("test", k): dict(grade=g) for k, g in enumerate((
        good, invalid, dict(execution_error="timeout"), dict(execution_error="provider_error")
    ))}

    def reports(replay=None):
        return plus_reports("run", settings, items, records, "digest", {}, replay).values()

    for report in reports():
        assert report["pass_at_1"] == 0.25 and report["unresolved"] == 0
        assert report["condition"] == "original" and report["seed"] == 1234
    replay = dict(code_sha256="fixture", grades=[
        dict(item=items[0], grade=good, requires_fresh_inference=True),
        dict(item=items[1], grade=dict(correct=None, evaluation_error="grader_timeout")),
        dict(item=items[2], grade=dict(execution_error="timeout")),
    ])
    records.pop(("test", 3))
    for report in reports(replay):
        assert report["pass_at_1"] is None and report["unresolved"] == 3
        assert [r["passed"] for r in report["tasks"]] == [None, None, False, None]
    good["evalplus_plus_correct"] = False
    with pytest.raises(ValueError, match="Inconsistent EvalPlus"):
        reports()


@pytest.mark.skipif(not os.getenv("BENCHMARK_DATA_ROOT"), reason="requires isolated EvalPlus runtime")
def test_polynomial_oracle_and_augmented_failure():
    problem = dict(task_id="HumanEval/32", entry_point="find_zero", prompt="", atol=1e-6,
                   canonical_solution="def find_zero(xs): return -xs[0] / xs[1]",
                   base_input=[[[-1., 1.]]], plus_input=[[[-2., 1.]]])
    task = dict(dataset="humaneval-plus", private=problem, function_name="find_zero", evalplus="humaneval")
    both = grade(task, problem["canonical_solution"])
    assert both["correct"] and both["suites"]["plus"]["passed"] == 1
    base_only = grade(task, "def find_zero(xs): return 1.0")
    assert base_only["evalplus_base_correct"] and not base_only["correct"]
    assert base_only["suites"]["plus"]["status"] == "fail"


@pytest.mark.skipif(not os.getenv("BENCHMARK_DATA_ROOT"), reason="requires the pinned EvalPlus release")
def test_isolated_empty_augmentation():
    task, = benchmarks.load_tasks("mbpp-plus", "test", limit=None, task_ids=["Mbpp/793"], native_loader=None)
    problem = task["private"]
    result = grade(task, problem["prompt"] + problem["canonical_solution"])
    assert result["correct"]
    assert result["suites"] == {
        "base": dict(status="pass", passed=3, total=3),
        "plus": dict(status="pass", passed=0, total=0),
    }


@pytest.mark.skipif(not os.getenv("BENCHMARK_DATA_ROOT"), reason="requires isolated EvalPlus runtime")
def test_isolated_candidate_timeout_and_exception():
    from las_mbpp.controls import cases

    task, *_ = cases("humaneval-plus")
    for body, status in (("raise ValueError()", "fail"), ("while True: pass", "timeout")):
        result = scoring.grade_prediction(task, "def find_zero(xs):\n    " + body)
        assert result["correct"] is False and "evaluation_error" not in result
        assert [result["suites"][name]["status"] for name in ("base", "plus")] == [status, status]


@pytest.mark.skipif(not os.getenv("BENCHMARK_DATA_ROOT"), reason="requires pinned PRM800K sources")
def test_pinned_math_graders():
    directory = str(benchmarks.release("prm800k")[0])
    task = dict(dataset="math500", private=r"(3,\frac{\pi}{2})", checker=directory)
    assert grade(task, "(3,π/2)")["correct"]
    assert not grade(task, "(π/2,3)")["correct"]
    assert not grade(dict(task, private=r"\frac{1}{3}"), "0.333")["correct"]
    assert grade(dict(dataset="math500", private="2"), "2")["correct"]


def test_prepare_continues_once_per_release_and_rejects_unmarked_data(monkeypatch, tmp_path):
    from las_mbpp.cli import prepare_data
    from las_mbpp.releases import release

    selected = []

    def prepare(name, path):
        selected.append(name)
        if name == "mmlu":
            raise ValueError("unavailable")

    monkeypatch.setattr(sys, "argv", ["prepare_data", "mmlu", "gsm8k", "gsm8k"])
    monkeypatch.setattr(prepare_data, "prepare", prepare)
    with pytest.raises(SystemExit) as error:
        prepare_data.main()
    assert error.value.code and selected == ["mmlu", "gsm8k"]
    monkeypatch.setenv("BENCHMARK_DATA_ROOT", str(tmp_path))
    path = tmp_path / "mmlu" / "test.parquet"
    path.parent.mkdir()
    path.write_bytes(b"foreign")
    with pytest.raises(ValueError, match="Unexpected"):
        release("mmlu")
    assert path.read_bytes() == b"foreign" and not (path.parent / ".prepared").exists()


def test_worker_extraction_does_not_relax_direct_grades():
    from las_mbpp.scoring import stage_check, worker_answer

    marked = "<answer>A</answer>\n<answer><answer>B</answer>\nAnswer: A"
    task = dict(dataset="mmlu", options="AB", private={"label": "B"})
    assert stage_check(task, marked, "debate")["code"] == "B"
    assert not grade(task, "<answer>B</answer>")["valid_answer"]
    assert grade(task, "Answer: B\nAnswer: B")["correct"]
    assert not grade(task, "Answer: B\nAnswer: A")["valid_answer"]
    assert worker_answer("draft\n<answer>B\nmore") == "B"
    assert worker_answer("draft\n- 'B'") == "B"
    assert worker_answer("Answer: A\nFinal answer: B") == "B"
    assert worker_answer("<answer>def f():\n    return 3", code=True) == "def f():\n    return 3"
    assert stage_check(dict(dataset="gsm8k"), "-13", "debate")["code"] == "-13"
    assert not stage_check(dict(dataset="gsm8k"), "draft\n13", "error_correction")["passed_all"]


def test_hidden_profile_comparison_joins_only_shared_measured_ids():
    from las_mbpp.experiment_report import compare_profiles

    def report(profile, phase, rows):
        grades = [dict(item={"task_id": task_id}, submitted=True,
                       grade={"vote_outcomes": {phase: {"fraction": fraction}}})
                  for task_id, fraction in rows]
        return dict(dataset=profile, release_hash="fixed", grades=grades)

    hidden = report("hiddenbench-hidden", "post", [(1, .5), (2, .5), (3, 0)])
    full = report("hiddenbench-full", "pre", [(2, None), (1, .75), (4, 1)])
    result = compare_profiles(full, hidden)
    assert result["mean_difference"] == .25 and result["measured_pairs"] == 1
    assert [r["difference"] for r in result["pairs"]] == [.25, None]
    with pytest.raises(ValueError):
        compare_profiles(full, dict(hidden, release_hash="changed"))
    full["grades"].append(full["grades"][0])
    with pytest.raises(ValueError):
        compare_profiles(hidden, full)


def test_grader_crash_is_not_a_wrong_answer(monkeypatch):
    def unavailable(*args):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(scoring, "subprocess_grade", unavailable)
    score = scoring.grade_prediction(dict(dataset="math500", private="1"), "1")
    assert score["correct"] is None and score["evaluation_error"] == "grader_failure"


def test_isolated_grades_require_exact_typed_outputs(monkeypatch):
    monkeypatch.setattr(evaluation, "probe_grader", lambda *args: "fixture")
    suite = dict(total=1, status="pass", passed=1)
    task = dict(evalplus="humaneval", private=dict(base_input=[[1]], plus_input=[[2]]))
    for bad in (dict(suite, total=True), dict(suite, status="unknown"), dict(suite, passed=0),
                dict(suite, unexpected="private")):
        monkeypatch.setattr(evaluation, "_invoke", lambda *args, row=bad: dict(base=suite, plus=row))
        with pytest.raises(RuntimeError, match="Inconsistent"):
            evaluation.grade_plus(task, "")


def test_matched_natural_plan_release_rules():
    calendar = dict(dataset="natural-plan-calendar", private={"golden_plan": "Monday, 9:00 - 9:30"})
    result = grade(calendar, "Monday, 9:15 - 9:30 or Tuesday, 9:00 - 9:30")
    assert result["correct"] and result["multiple_slots"] and result["off_grid"]
    assert not result["strict_valid"]
    assert not grade(calendar, "Monday, 9:30 - 10:00")["correct"]
    assert not grade(calendar, "")["valid_answer"]
    trip = dict(dataset="natural-plan-trip", private={"cities": "Rome**Paris", "durations": "3**4"})
    answer = "Day 1-3: Visit Rome\nDay 3: Fly from Rome to Paris\nDay 3-6: Visit Paris"
    assert grade(trip, answer)["structurally_valid"]
    extended = grade(trip, answer + "\nDay 6: Fly from Paris to Oslo\nDay 6-7: Visit Oslo")
    assert extended["correct"] and not extended["exact_plan_match"] and not extended["matches_horizon"]
    assert not grade(trip, answer.replace("3-6", "3-7"))["correct"]
    assert not grade(trip, "Paris")["valid_answer"]


def test_matched_single_answers():
    for value in ("1 or 2", "Final answer: 4 or 5", r"\boxed{1} and \boxed{2}"):
        assert expression(value) is None
    assert choice("J", "ABCDEFGHIJ") == "J"
    assert choice("A\nAnswer: J", "ABCDEFGHIJ") is None
    assert scoring.slot("Day 5 23:40-24:00") == 7180
    assert scoring.slot("Day 5 23:40-00:00") is None
    assert scoring.inspect_code("def f(): pass\ndef f(): pass", "f")[1]


def test_matched_hidden_ids_are_integers(monkeypatch):
    monkeypatch.setattr(benchmarks, "release", lambda _: (None, "hash"))
    monkeypatch.setattr(benchmarks, "project", lambda *_: [benchmarks.task_row(1, "test", "A")])
    monkeypatch.setitem(benchmarks.SIZES, "hiddenbench-hidden", 1)
    with pytest.raises(ValueError, match="integer"):
        benchmarks.load_tasks("hiddenbench-hidden", "test", limit=0, task_ids=["1"], native_loader=None)


def test_evalplus_oracle_pin():
    from las_mbpp.code_grader import prepare_plus
    pytest.importorskip("evalplus.eval")
    assert callable(prepare_plus())


def test_common_c11_acceptance(tmp_path):
    from pathlib import Path
    from las_mbpp.choice_policy import POLICY

    root = Path(__file__).resolve().parents[1]
    report = tmp_path / "panel.json"
    subprocess.run([sys.executable, "-B", "tests/c11/verify.py", "--project", "LLM-as-Scheduler",
                    "--repo", str(root), "--json", str(report)], cwd=root, check=True)
    data = json.loads(report.read_text())
    assert data["policy"] == POLICY == "c11-choice-v1.0.0"
    assert data["field_checks"] == 17898
    assert {k: v["passed"] for k, v in data["summary"].items()} == dict(core=354, guards=28, rosters=12)


def test_c11_legacy_channel_and_invalid_schema():
    text = "<think>draft</think>\nFinal Answer: C\nC!"
    task = dict(dataset="mmlu", options="ABCD", private=dict(label="C"))
    assert grade(task, text)["correct"]  # The legacy raw channel accepted this suffix.
    assert not grade(dict(task, matched=True), text)["valid_answer"]
    assert scoring.ballot_result("<answer>A</answer><answer>B</answer>", "ABCD", matched=False) == (None, False)
    assert scoring.ballot_result("<answer>A</answer><answer>B</answer>", "ABCD") == (None, True)
    for bad in ("", "ABA", ["AA"], "Ab", ["Σ"], ["A", None]):
        with pytest.raises(ValueError):
            public_check(dict(task, matched=True, options=bad), "A")
    for key in ("", "BC", "E"):
        result = scoring.grade_prediction(dict(task, matched=True, private={"label": key}), "B")
        assert result["evaluation_error"] == "grader_failure" and result["correct"] is None
