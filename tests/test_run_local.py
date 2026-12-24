import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from las_mbpp.checkpoints import checkpoint_identity
from las_mbpp.cli import run_from_config
from las_mbpp.local_models import LOCAL_MODELS, BindingError, LocalChatClient, bindings, reply_text
from las_mbpp.workflows import mbpp_baseline, mbpp_las_distilbert


MODEL = "openai/gpt-oss-20b"
ROUTER = "openai/gpt-oss-120b"


@pytest.fixture
def replies():
    return {}


@pytest.fixture
def local_endpoint(monkeypatch, replies):
    pytest.importorskip("httpx")
    requests = []
    response = replies

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers.get("Authorization"), request))
            if request["model"] == ROUTER:
                content = '{"action": "early_exit"}'
            else:
                content = "import math\n\ndef helper(x):\n    return x\n\ndef increment(x):\n    return math.floor(helper(x)) + 1"
                if "consensus" in request["messages"][0]["content"].lower():
                    content = '{"selected_agent": "A"}'
            if response.get("content") is not None and request["model"] != ROUTER:
                content = response["content"](request)
            status = response["statuses"].pop(0) if response.get("statuses") else 200
            body = json.dumps({
                "model": response.get("identity", request["model"]),
                "choices": [{"message": response.get("message", {"content": content}),
                             "finish_reason": response.get("finish", "stop")}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            }).encode()
            self.send_response(status)
            if status == 302:
                self.send_header("Location", "/unexpected")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    for model in LOCAL_MODELS.values():
        monkeypatch.setenv(f"{model.env_prefix}_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
        monkeypatch.delenv(f"{model.env_prefix}_API_KEY", raising=False)
    try:
        yield requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def fixture_tasks(*, split, limit, task_ids):
    return [
        {"split": split, "task_id": task_id, "function_name": "increment",
         "description": "Add one.", "prompt_stub": "def increment(x): ...",
         "tests": ["assert increment(10) == 11"], "reference_code": "def increment(x): return x + 1"}
        for task_id in (1, 2)
    ][:limit]


def launch(monkeypatch, config, *options):
    monkeypatch.setattr(sys, "argv", ["run_from_config", str(config), *map(str, options)])
    run_from_config.main()


def test_every_local_profile_uses_its_own_endpoint_and_optional_key(monkeypatch, local_endpoint):
    client = LocalChatClient(max_tokens=42, temperature=0.2)
    for name, spec in LOCAL_MODELS.items():
        if name == ROUTER:
            monkeypatch.setenv(f"{spec.env_prefix}_API_KEY", "sample-local-test-key")
        result = client.call(system_prompt="system", user_prompt="user", model=name)
        assert result["ok"]
        assert result["usage"]["total_tokens"] == 5
        endpoint, authorization, request = local_endpoint[-1]
        assert endpoint == "/v1/chat/completions"
        assert authorization == ("Bearer sample-local-test-key" if name == ROUTER else None)
        assert request["max_tokens"] == 42
        assert request["model"] == name
        assert client.probe(name)["reported_model"] == name


def journal_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_baseline_config_resumes_after_interruption(monkeypatch, tmp_path, local_endpoint):
    monkeypatch.setattr(mbpp_baseline, "load_mbpp_sanitized_tasks", fixture_tasks)
    real_pipeline = mbpp_baseline.run_pipeline_for_task

    def interrupt(**kwargs):
        if kwargs["task"]["task_id"] == 2:
            config, = (tmp_path / "mbpp").glob("*/run_config.json")
            directory = config.parent
            assert json.loads((directory / "experiment.json").read_text())["tasks"] == []
            assert json.loads((directory / "experiment.summary.json").read_text())["summary"]["completed_tasks"] == 1
            assert len(journal_rows(directory / "experiment.tasks.jsonl")) == 1
            raise KeyboardInterrupt
        return real_pipeline(**kwargs)

    monkeypatch.setattr(mbpp_baseline, "run_pipeline_for_task", interrupt)
    try:
        from openpyxl import load_workbook
    except ImportError:
        load_workbook = None
    args = ("--output_dir", tmp_path, "--limit_per_split", 2, "--export_every", 25)
    if load_workbook is not None:
        args += ("--excel",)
    with pytest.raises(KeyboardInterrupt):
        launch(monkeypatch, "configs/mbpp_local_baseline.yaml", *args)

    run, = (tmp_path / "mbpp").iterdir()
    first = run / "test/task_1.json"
    existing = first.read_bytes()
    record = json.loads(existing)
    assert record["summary"]["final_is_correct"]
    assert record["summary"]["logical_calls"] == len(local_endpoint) == 10
    assert record["summary"]["total_tokens"] == 50
    assert len(json.loads((run / "run_config.json").read_text())["selected_items"]) == 2
    assert "Interrupted" in (run / "run.log").read_text()
    (run / "test/task_1.csv").unlink()
    commit_journal = run / "experiment.tasks.jsonl"
    with commit_journal.open("ab") as stream:
        stream.write(b'{"partial":')
    before_resume = journal_rows(run / "experiment.events.jsonl")
    assert any(row["event"] == "task_interrupted" for row in before_resume)
    monkeypatch.setattr(mbpp_baseline, "run_pipeline_for_task", real_pipeline)
    launch(monkeypatch, "configs/mbpp_local_baseline.yaml", *args, "--resume", run.name)
    assert first.read_bytes() == existing
    assert (run / "test/task_1.csv").exists()
    assert (run / "test/task_2.json").exists()
    assert len(local_endpoint) == 20
    assert next(run.glob("experiment.tasks.jsonl.tail-*.bak")).read_bytes() == b'{"partial":'
    report = json.loads((run / "experiment.json").read_text())
    assert report["status"] == "completed"
    assert report["summary"]["uncommitted_work"]["task_attempts"] == 1
    assert report["summary"]["uncommitted_work"]["logical_calls"] == 0
    assert report["summary"]["known_total_tokens"] == 100
    assert report["summary"]["logical_calls"] == report["summary"]["http_attempts"] == 20
    assert report["summary"]["accuracy"] == 1
    assert [(row["task_id"], row["evaluation_index"]) for row in journal_rows(commit_journal)] == [(1, 0), (2, 1)]
    live = journal_rows(run / "experiment.events.jsonl")
    attempts = [row["task_attempt"] for row in live if row["event"] == "task_started" and row["task_id"] == 2]
    assert len(set(attempts)) == 2
    assert live[:len(before_resume)] == before_resume
    parent_ids = {row["span_id"] for row in report["tasks"][0]["spans"]}
    assert all(row["parent_span_id"] is None or row["parent_span_id"] in parent_ids for row in report["tasks"][0]["spans"])
    calls = {call["call_id"]: call for call in report["tasks"][0]["calls"]}
    assert set(calls) >= {row["attributes"]["source_call_id"] for row in report["tasks"][0]["spans"]
                          if row["attributes"].get("source_call_id")}
    for call in calls.values():
        attempt, = call["http_attempts"]
        assert attempt["attributes"]["call_id"] == call["call_id"]
        assert attempt["parent_span_id"] == call["span_id"]
        assert attempt["inclusive_seconds"] >= attempt["exclusive_seconds"]
    assert json.loads((run / "experiment.trace.json").read_text())["traceEvents"]
    assert json.loads((run / "experiment.checkpoint.json").read_text())["last_committed_task_id"] == 2
    assert len((run / "summary.csv").read_text().splitlines()) > 2
    if load_workbook is not None:
        workbook = load_workbook(run / "summary.xlsx")
        assert workbook.active.max_row == 3
        workbook.close()
        workbook = load_workbook(run / "experiment.xlsx", read_only=True)
        assert workbook["tasks"].max_row == 3
        assert workbook["http_attempts_1"].max_row == 21
        assert "latency_metrics" in workbook.sheetnames
        workbook.close()
    with pytest.raises(ValueError, match="settings differ"):
        launch(monkeypatch, "configs/mbpp_local_baseline.yaml", *args, "--resume", run.name, "--max_tokens", 77)


@pytest.fixture
def local_gate(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import DistilBertConfig, DistilBertForSequenceClassification, DistilBertTokenizerFast

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    vocab = model_dir / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ndef\n")
    DistilBertTokenizerFast(vocab_file=str(vocab)).save_pretrained(model_dir)
    model = DistilBertForSequenceClassification(DistilBertConfig(
        vocab_size=6, n_layers=1, n_heads=2, dim=8, hidden_dim=16, num_labels=2,
    ))
    model.save_pretrained(model_dir)
    checkpoint = tmp_path / "trained.pt"
    torch.save(model.state_dict(), checkpoint)
    return model_dir, checkpoint, model


def test_las_config_uses_separate_router_and_strict_checkpoint(monkeypatch, tmp_path, local_endpoint, replies, local_gate):
    import torch

    model_dir, checkpoint, model = local_gate
    monkeypatch.setattr(mbpp_las_distilbert, "load_mbpp_sanitized_tasks", fixture_tasks)
    out = tmp_path / "results"
    args = ("--output_dir", out, "--gate_model_name", model_dir, "--gate_threshold", 0,
            "--max_tokens", 100, "--las_max_tokens", 20)
    launch(monkeypatch, "configs/mbpp_local_las.yaml", *args, "--gate_checkpoint_path", checkpoint)

    run, = (out / "mbpp").iterdir()
    config = json.loads((run / "run_config.json").read_text())
    assert config["checkpoint"]["sha256"] == checkpoint_identity(checkpoint, 0)["sha256"]
    assert config["checkpoint"]["load_outcome"] == "strict_load_succeeded"
    result = json.loads((run / "test/task_1.json").read_text())
    assert result["summary"]["final_is_correct"]
    assert result["summary"]["final_route_action"] == "early_exit"
    assert {req["model"]: req["max_tokens"] for _, _, req in local_endpoint} == {MODEL: 100, ROUTER: 20}
    assert any(call["attribution"] == "routing" for call in result["calls"])
    assert any(row["event"] == "router_decision" and row["action"] == "early_exit" and row["call_id"]
               for row in result["events"])
    router_file = run / "experiment.router.pth"
    cursor = json.loads((run / "experiment.checkpoint.json").read_text())
    assert checkpoint_identity(router_file, 0)["sha256"] == cursor["router_snapshot"]["sha256"]
    original_calls = len(local_endpoint)
    launch(monkeypatch, "configs/mbpp_local_las.yaml", *args, "--gate_checkpoint_path", checkpoint, "--resume", run.name)
    assert len(local_endpoint) == original_calls
    with router_file.open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="different SHA-256"):
        launch(monkeypatch, "configs/mbpp_local_las.yaml", *args, "--gate_checkpoint_path", checkpoint, "--resume", run.name)
    from las_mbpp.benchmarks import task_row
    from las_mbpp.workflows import submission

    task = task_row("id", "Name a color", "red", dataset="masbench-reasoning", split="test",
                    facts=["private-canary-1", "private-canary-2"], agents=["A", "B"])
    monkeypatch.setattr(submission, "load_tasks", lambda *a, **k: [task])
    replies["content"] = lambda request: "red"
    launch(monkeypatch, "configs/mbpp_local_las.yaml", *args, "--gate_checkpoint_path", checkpoint,
           "--dataset", task["dataset"])
    path, = (out / task["dataset"]).iterdir()
    record, = journal_rows(path / "experiment.tasks.jsonl")
    assert record["grade"]["f1"] == 1 and record["summary"]["final_route_action"] == "early_exit"
    assert record["execution"]["allocated_workers"] == 2
    assert record["execution"]["participating_workers"] == ["debate_agent_A"]
    assert "private-canary-1" in json.dumps(local_endpoint[-2])
    assert "private-canary" not in json.dumps(local_endpoint[-1])
    for file in (*path.glob("*.json*"), path / "run.log"):
        assert "private-canary" not in file.read_text()
    control = mbpp_las_distilbert.get_or_create_gate_scorer(
        model_name=str(model_dir), checkpoint_path=None, max_length=32, seed=7,
    )
    assert control.checkpoint["condition"] == "untrained_gate"
    assert not torch.equal(control._model.classifier.weight, model.classifier.weight)


def test_gate_pointer_and_native_timeout(tmp_path):
    pointer = tmp_path / "checkpoint.pt"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 123\n")
    with pytest.raises(ValueError, match="Git LFS pointer"):
        checkpoint_identity(pointer, 0)
    task = {"function_name": "increment", "tests": ["assert increment(0) == 1"]}
    from las_mbpp.evaluation import probe_grader

    probe_grader()  # The one-time sandbox preflight precedes timed execution.
    start = time.perf_counter()
    result = mbpp_baseline.evaluate_code(task, "while True: pass", timeout_sec=0.05)
    assert result["exec_error"] == "Timeout"
    assert time.perf_counter() - start < 5


@pytest.mark.skipif(not os.getenv("BENCHMARK_DATA_ROOT"), reason="requires pinned benchmark cache and grader runtimes")
@pytest.mark.parametrize("dataset", [
    "mmlu", "gsm8k", "masbench-reasoning", "masbench-scheduling", "hiddenbench-hidden", "hiddenbench-full",
    "natural-plan-meeting", "natural-plan-trip", "natural-plan-calendar", "medxpertqa-text", "travelplanner-sole", "math500", "mbpp-plus", "humaneval-plus",
])
def test_release_through_native_runner(monkeypatch, tmp_path, local_endpoint, replies, dataset):
    from las_mbpp.benchmarks import load_tasks

    task, = load_tasks(dataset, "test", limit=1, task_ids=None, native_loader=None)
    private = task["private"]
    options = []
    if dataset.startswith("hiddenbench"):
        answer = private
        options = ["--vote_mode", "strict"]
    elif dataset.endswith("-plus"):
        answer = private["prompt"] + private["canonical_solution"]
    elif dataset in ("natural-plan-trip", "natural-plan-calendar"):
        answer = private["golden_plan"]
    elif dataset == "natural-plan-meeting":
        answer = " ".join(private["golden_plan"])
    elif dataset == "masbench-scheduling":
        start = private["solutions"][0][0] * 10
        hour, minute = divmod(start % 1440, 60)
        end_hour, end_minute = divmod(start % 1440 + 20, 60)
        answer = f"Day {start // 1440 + 1} {hour:02}:{minute:02}-{end_hour:02}:{end_minute:02}"
    elif dataset == "travelplanner-sole":
        answer = "[]"
    elif dataset in ("mmlu", "medxpertqa-text"):
        answer = private["label"]
    else:
        answer = private
        if dataset == "math500":
            options = ["--math_grader", "prm800k"]
    replies["content"] = lambda req: '{"selected_agent":"A"}' if "strict JSON" in req["messages"][0]["content"] else answer
    args = ("--dataset", dataset, "--output_dir", tmp_path, *options)
    launch(monkeypatch, "configs/mbpp_local_baseline.yaml", *args)
    run, = (tmp_path / dataset).iterdir()
    results = json.loads((run / "experiment.json").read_text())
    row, = results["tasks"]
    assert row["grade"]["correct"] is (dataset != "travelplanner-sole")
    assert results["summary"]["benchmark_scores"]["denominator"] == 1
    assert results["summary"]["benchmark_scores"]["complete_score"] == int(dataset != "travelplanner-sole")
    assert row["item"]["task_id"] == task["task_id"]
    assert row["execution"]["allocated_workers"] == len(task.get("agents", "ABC"))
    if "facts" in task:
        for fact in task["facts"]:
            assert fact not in json.dumps(row, ensure_ascii=False)
    before = len(local_endpoint)
    journal = run / "experiment.tasks.jsonl"
    original = journal.read_bytes()
    launch(monkeypatch, "configs/mbpp_local_baseline.yaml", *args, "--resume", run.name)
    assert len(local_endpoint) == before and journal.read_bytes() == original
    if dataset.endswith("-plus"):
        from las_mbpp.evaluation import grader_metadata

        expected = grader_metadata(True)
        launch(monkeypatch, "configs/mbpp_local_baseline.yaml", *args, "--resume", run.name, "--grade_only")
        assert len(local_endpoint) == before and journal.read_bytes() == original
        for source in ("", "replay."):
            for suite in ("base", "augmented"):
                report = json.loads((run / f"experiment.{source}{suite}.json").read_text())
                assert report["pass_at_1"] == 1
                assert report["original_grader_image"] == expected["grader_image"]
                for key in ("grader_backend", "grader_runtime"):
                    assert report[key] == report["original_" + key] == expected[key]


@pytest.mark.parametrize("dataset", ["mbpp-plus", "humaneval-plus"])
@pytest.mark.parametrize("workflow", ["baseline", "las", "untrained"])
def test_paired_plus_reports(monkeypatch, tmp_path, local_endpoint, replies, local_gate, dataset, workflow):
    from las_mbpp import scoring
    from las_mbpp.benchmarks import task_row
    from las_mbpp.cli.plus_reports import rebuild
    from las_mbpp.controls import cases
    from las_mbpp.workflows import submission

    problem, _, wrong, _ = cases(dataset)
    key = problem["private"]["task_id"]
    task = task_row(key, "Find the root.", problem["private"], split="test", release_hash="fixture")
    task.update(problem, source_id=key)
    monkeypatch.setattr(submission, "load_tasks", lambda *a, **k: [task])
    monkeypatch.setattr("las_mbpp.evaluation.probe_grader", lambda plus: "synthetic-fixture-no-execution")
    calls = []

    def suites(task, program):
        calls.append(program)
        return dict(base=dict(status="pass", passed=1, total=1), plus=dict(status="fail", passed=0, total=1))

    monkeypatch.setattr(scoring, "grade_plus", suites)
    replies["content"] = lambda req: '{"selected_agent":"A"}' if "strict JSON" in req["messages"][0]["content"] else wrong
    config = "configs/mbpp_local_baseline.yaml"
    args = ["--dataset", dataset, "--output_dir", tmp_path, "--run_name", "synthetic-fixture"]
    if workflow != "baseline":
        config = "configs/mbpp_local_las.yaml"
        args.extend(["--gate_model_name", local_gate[0], "--gate_threshold", 0])
        args.extend(["--untrained_gate"] if workflow == "untrained" else ["--gate_checkpoint_path", local_gate[1]])
    launch(monkeypatch, config, *args)
    run, = (tmp_path / dataset).iterdir()
    snapshot = json.loads((run / "experiment.json").read_text())
    row, = snapshot["tasks"]
    assert calls == [row["summary"]["final_code"]]
    assert snapshot["summary"]["benchmark_scores"]["plus_pass_at_1"] == 0
    before = len(local_endpoint)
    journal = run / "experiment.tasks.jsonl"
    original = journal.read_bytes()
    paths = [run / f"experiment.{name}.json" for name in ("base", "augmented")]
    base, augmented = reports = [json.loads(path.read_text()) for path in paths]
    assert base["pass_at_1"] == 1 and augmented["pass_at_1"] == 0
    assert not base["primary"] and augmented["primary"]
    assert base["tasks"][0]["artifact_hash"] == augmented["tasks"][0]["artifact_hash"] == row["artifact_hash"]
    assert "additional" not in base["tasks"][0] and augmented["tasks"][0]["additional"]["status"] == "fail"
    assert "def " not in json.dumps(reports) and str(tmp_path) not in json.dumps(reports)
    if workflow == "las":
        assert base["checkpoint"]["sha256"] == checkpoint_identity(local_gate[1], 0)["sha256"]
        assert base["checkpoint"]["load_outcome"] == "strict_load_succeeded"
    elif workflow == "untrained":
        assert base["checkpoint"]["condition"] == "untrained_gate"
    else:
        assert base["checkpoint"] == {}
    for path in paths:
        path.unlink()
    rebuild(run)
    assert [json.loads(path.read_text()) for path in paths] == reports
    assert len(calls) == 1
    launch(monkeypatch, config, *args, "--resume", run.name, "--grade_only")
    assert len(calls) == 2 and len(local_endpoint) == before and journal.read_bytes() == original
    for path, report in zip(paths, reports):
        replay = json.loads((run / path.name.replace("experiment.", "experiment.replay.")).read_text())
        assert replay == dict(report, grade_source="replay")
        assert json.loads(path.read_text()) == report
    with (run / "experiment.grades.jsonl").open("a") as stream:
        stream.write((run / "experiment.grades.jsonl").read_text())
    with pytest.raises(ValueError, match="duplicate"):
        rebuild(run)


def test_aliases_retry_identity_and_redirect(monkeypatch, tmp_path, local_endpoint, replies):
    import las_mbpp.local_models as models

    path = tmp_path / "workers.json"
    url = os.environ["GPT_OSS_20B_BASE_URL"]
    qwen = "Qwen/Qwen3.5-35B-A3B-FP8"
    path.write_text(json.dumps({"A": dict(model=qwen, base_url=url), "glm-5": dict(model=MODEL, base_url=url)}))
    monkeypatch.setenv("LAS_WORKERS", str(path))
    client = LocalChatClient(max_tokens=77, temperature=0)
    waits = []
    monkeypatch.setattr(models.time, "sleep", waits.append)
    replies["statuses"] = [503, 429, 200]
    result = client.call(model="a", system_prompt="", user_prompt="prompt")
    assert waits == [1, 2] and result["attempts"] == 3 and result["ok"]
    _, key, request = local_endpoint[-1]
    assert key is None and request["model"] == qwen and request["enable_thinking"] is False
    assert request["max_tokens"] == 77
    client.probe("glm-5")
    assert local_endpoint[-1][2]["model"] == MODEL and "thinking" not in local_endpoint[-1][2]
    replies["statuses"] = [302]
    result = client.call(model="A", system_prompt="", user_prompt="prompt")
    assert result["http_status"] == 302 and not result["ok"] and len(local_endpoint) == 5
    for identity in ("another-model", None):
        replies["identity"] = identity
        with pytest.raises(BindingError):
            client.probe("A")
    assert len(local_endpoint) == 7
    message = {"content": "", "reasoning": "A"}
    assert reply_text(message)[0] == "A" and not reply_text(message, final_only=True)[0]
    mixed = {"content": [{"type": "reasoning", "text": "B"}, {"type": "text", "text": "A"}]}
    assert reply_text(mixed, final_only=True)[0] == "A"


def test_validate_whole_map_and_mode(monkeypatch, tmp_path):
    path = tmp_path / "bindings.json"
    monkeypatch.setenv("LAS_WORKERS", str(path))
    good = {"base_url": "http://127.0.0.1:8123/v1"}
    for bad in ("https://8.8.8.8", "http://localhost", "http://user@127.0.0.1", "http://127.0.0.1:99999",
                "http://127.0.0.1?", "http://127.0.0.1#key", "http://127.0.0.1:0"):
        path.write_text(json.dumps({"a": good, "b": {"base_url": bad}}))
        with pytest.raises(BindingError):
            bindings()
    for data in (json.dumps({"a": good, "A": good}), '{"a": {}, "a": {}}'):
        path.write_text(data)
        with pytest.raises(ValueError):
            bindings()
    monkeypatch.delenv("WORKER_FIXTURE_TOKEN", raising=False)
    path.write_text(json.dumps({"a": {**good, "api_key_env": "WORKER_FIXTURE_TOKEN"}}))
    with pytest.raises(BindingError):
        bindings()
    monkeypatch.setenv("LAS_WORKER_MODE", "hosted")
    monkeypatch.setenv("WORKER_FIXTURE_TOKEN", "do-not-log")
    with pytest.raises(BindingError):
        bindings()
    path.write_text(json.dumps({"a": dict(api_key_env="WORKER_FIXTURE_TOKEN", base_url="https://example.org/v1")}))
    assert "do-not-log" not in json.dumps(bindings()["a"].manifest())
    monkeypatch.setenv("LAS_LOCAL_ONLY", "1")
    with pytest.raises(BindingError):
        bindings()


@pytest.mark.parametrize(("first", "second", "expected", "count"), [
    ("bad", "5", "correct", 2), ("bad", "bad", "invalid", 2), ("4", "5", "incorrect", 1),
])
def test_public_format_retry(monkeypatch, tmp_path, local_endpoint, replies, first, second, expected, count):
    from las_mbpp.benchmarks import task_row
    from las_mbpp.workflows import submission

    task = task_row("question", "Add two and three.", "5.000000000000", dataset="gsm8k", split="test")
    monkeypatch.setattr(submission, "load_tasks", lambda *a, **k: [task])
    replies["content"] = lambda req: first if len(local_endpoint) <= 10 else second
    launch(monkeypatch, "configs/mbpp_local_baseline.yaml", "--dataset", "gsm8k", "--output_dir", tmp_path,
           "--format_retries", 1)
    run, = (tmp_path / "gsm8k").iterdir()
    record, = journal_rows(run / "experiment.tasks.jsonl")
    assert len(record["output_attempts"]) == count and len(local_endpoint) == 9 + count
    assert record["summary"]["outcome"] == expected
    assert task["private"] not in json.dumps(local_endpoint)
    assert task["private"] not in json.dumps(record)
    assert record["summary"]["total_tokens"] == 5 * (9 + count)
    assert {call["output_attempt"] for call in record["calls"]} == set(range(1, count + 1))


def test_deferred_grade_timeout_and_signature(monkeypatch, tmp_path, local_endpoint, replies):
    from las_mbpp import scoring
    from las_mbpp.benchmarks import task_row
    from las_mbpp.workflows import submission

    task = task_row("id", "Choose one.", {"label": "B"}, dataset="medxpertqa-text", split="test", options="AB")
    monkeypatch.setattr(submission, "load_tasks", lambda *a, **k: [task])
    replies["content"] = lambda req: "B"
    args = ("configs/mbpp_local_baseline.yaml", "--dataset", task["dataset"], "--output_dir", tmp_path)

    def timeout(*a):
        raise TimeoutError

    with monkeypatch.context() as m:
        m.setattr(scoring, "grade", timeout)
        with pytest.raises(RuntimeError, match="Resume"):
            launch(m, *args)
    run, = (tmp_path / task["dataset"]).iterdir()
    result = json.loads((run / "experiment.json").read_text())
    assert result["summary"]["benchmark_scores"]["complete_score"] is None
    assert result["tasks"][0]["summary"]["outcome"] == "evaluation_error"
    launch(monkeypatch, *args, "--resume", run.name)
    source = run / "experiment.tasks.jsonl"
    original = source.read_bytes()
    launch(monkeypatch, *args, "--resume", run.name, "--grade_only")
    replay = json.loads((run / "experiment.replay.json").read_text())
    assert replay["metrics"]["complete_score"] == 1 and source.read_bytes() == original
    grade, = journal_rows(run / "experiment.grades.jsonl")
    assert grade["score"]["correct"] and len(local_endpoint) == 10
    with monkeypatch.context() as m:
        m.setattr(scoring, "grade", timeout)
        with pytest.raises(RuntimeError, match="Unresolved evaluation"):
            launch(m, *args, "--resume", run.name, "--grade_only")
        failed = json.loads((run / "experiment.replay.json").read_text())
        assert failed["metrics"]["complete_score"] is None
        assert failed["grades"][0]["grade"]["evaluation_error"] == "grader_timeout"
    modified = json.loads(original)
    modified["task_id"] = "foreign"
    source.write_text(json.dumps(modified) + "\n")
    with pytest.raises(ValueError, match="prediction identity"):
        launch(monkeypatch, *args, "--resume", run.name, "--grade_only")
    modified = json.loads(original)
    modified["summary"]["final_code"] = "A"
    source.write_text(json.dumps(modified) + "\n")
    with pytest.raises(ValueError, match="attempt history"):
        launch(monkeypatch, *args, "--resume", run.name, "--grade_only")
    source.write_bytes(b"")
    launch(monkeypatch, *args, "--resume", run.name, "--grade_only")
    partial = json.loads((run / "experiment.replay.json").read_text())
    saved = [json.loads(path.read_text()) for path in run.glob("experiment.replay.*.json")]
    assert len(saved) == 2 and replay in saved and failed in saved
    assert partial["submitted"] == 0 and partial["graded"] == 1
    assert partial["metrics"]["answer_key_accuracy"] == 0 and partial["metrics"]["complete_score"] is None
    source.write_bytes(original)
    path = run / "experiment.tasks.jsonl"
    path.write_text(path.read_text().replace('"Choose one."', '"Changed question."'))
    with pytest.raises(ValueError, match="Stale"):
        launch(monkeypatch, *args, "--resume", run.name)
    assert len(local_endpoint) == 10


def test_failed_invocation_never_regenerates(monkeypatch, tmp_path, local_endpoint, replies):
    from las_mbpp.benchmarks import task_row
    from las_mbpp.workflows import submission

    task = task_row("question", "Add two and three.", "5", dataset="gsm8k", split="test")
    monkeypatch.setattr(submission, "load_tasks", lambda *a, **k: [task])
    replies.update(content=lambda req: "invalid", statuses=[400])
    launch(monkeypatch, "configs/mbpp_local_baseline.yaml", "--dataset", "gsm8k", "--output_dir", tmp_path,
           "--format_retries", 1)
    run, = (tmp_path / "gsm8k").iterdir()
    row, = journal_rows(run / "experiment.tasks.jsonl")
    assert len(local_endpoint) == 10 and len(row["output_attempts"]) == 1
    assert row["summary"]["outcome"] == "execution_error" and row["grade"]["correct"] is None
    assert json.loads((run / "experiment.json").read_text())["summary"]["accuracy"] is None


def test_private_test_failure_does_not_return_hidden_assertions():
    task = {"function_name": "increment", "tests": [], "evaluation_tests": ["assert increment(13791) == 13792"]}
    grade = mbpp_baseline.evaluate_code(task, "def increment(x): return 0", timeout_sec=10)
    assert not grade["passed_all"] and grade["feedback_text"] == "Private checks failed."
    assert "13791" not in json.dumps(grade)


def test_baseline_and_routed_channels_and_options(local_endpoint, replies):
    from las_mbpp.local_models import LocalModel

    url = os.environ["GPT_OSS_20B_BASE_URL"]
    registry = {key: LocalModel(None, key, base_url=url) for key in ("org/qwen", "o1-mini")}
    replies["message"] = {"content": "", "reasoning": "B"}
    for baseline in (False, True):
        client = LocalChatClient(max_tokens=77, temperature=0.2, registry=registry, baseline=baseline)
        result = client.call(model="org/qwen", system_prompt="", user_prompt="question")
        assert result["ok"] is not baseline and result["output_text"] == ("" if baseline else "B")
        assert ("enable_thinking" in local_endpoint[-1][2]) is not baseline
        client.call(model="o1-mini", system_prompt="", user_prompt="question")
        request = local_endpoint[-1][2]
        assert ("temperature" in request) is baseline
        assert request["max_tokens" if baseline else "max_completion_tokens"] == 77
        vote = client.call(model="org/qwen", system_prompt="", user_prompt="question", ballot="prior")
        assert not vote["output_text"] and vote["ok"]
        assert local_endpoint[-1][2]["messages"][-2] == {"role": "assistant", "content": "prior"}
    replies["finish"] = ["bad"]
    result = client.call(model="org/qwen", system_prompt="", user_prompt="question")
    assert result["failure_category"] == "malformed_response" and result["finish_reason"] is None


@pytest.mark.parametrize(("phase", "mode", "correct"), [
    ("pre", "strict", True), ("post", "strict", False), ("post", "measure", True),
])
def test_vote_error_is_separate_from_worker_failure(monkeypatch, tmp_path, local_endpoint, replies, phase, mode, correct):
    from las_mbpp.benchmarks import task_row
    from las_mbpp.workflows import submission

    task = task_row("case", "Choose A or B.", "A", dataset="hiddenbench-hidden", split="test",
                    agents=list("ABC"), facts=["secretZ1", "secretZ2", "secretZ3"], options="AB", vote_mode=mode)
    monkeypatch.setattr(submission, "load_tasks", lambda *a, **k: [task])
    replies.update(content=lambda req: "A", statuses=[200] * (13 if phase == "post" else 0) + [400])
    launch(monkeypatch, "configs/mbpp_local_baseline.yaml", "--dataset", task["dataset"], "--output_dir", tmp_path,
           "--format_retries", 1, "--vote_mode", mode)
    run, = (tmp_path / task["dataset"]).iterdir()
    record, = journal_rows(run / "experiment.tasks.jsonl")
    assert len(local_endpoint) == 16
    assert record["grade"]["correct"] is correct
    assert record["grade"]["vote_outcomes"][phase]["invalid"] == 1
    assert record["grade"]["coordinator_correct"]
    assert record["output_attempts"][0]["output_format_error"] is None
    assert record["output_attempts"][0]["vote_errors"] == 1


def test_replay_compares_hidden_profiles_without_inference(monkeypatch, tmp_path, local_endpoint, replies):
    from las_mbpp.benchmarks import task_row
    from las_mbpp.workflows import submission

    def fixture(dataset, *a, **kwargs):
        return [task_row("case", "Choose.", "A", dataset=dataset, split="test", release_hash="pinned",
                         agents=list("ABC"), facts=["first-canary", "second-canary", "third-canary"],
                         options="AB", vote_mode=kwargs["vote_mode"])]

    monkeypatch.setattr(submission, "load_tasks", fixture)
    other = []
    for dataset, answer in (("hiddenbench-hidden", "B"), ("hiddenbench-full", "A")):
        replies["content"] = lambda req, label=answer: label
        args = ("configs/mbpp_local_baseline.yaml", "--output_dir", tmp_path, "--dataset", dataset, "--vote_mode", "measure")
        launch(monkeypatch, *args)
        run, = (tmp_path / dataset).iterdir()
        count = len(local_endpoint)
        launch(monkeypatch, *args, "--resume", run.name, "--grade_only", *other)
        assert len(local_endpoint) == count
        other = ["--compare_profile", run / "experiment.replay.json"]
    result = json.loads(other[1].read_text())
    assert result["comparison"]["mean_difference"] == result["comparison"]["measured_pairs"] == 1


@pytest.mark.parametrize(("method", "denominator"), [("prm800k", 2), ("math-verify", 1)])
def test_replay_math_population(monkeypatch, tmp_path, local_endpoint, replies, method, denominator):
    from las_mbpp import scoring
    from las_mbpp.benchmarks import task_row
    from las_mbpp.workflows import submission

    tasks = [task_row(i, "Compute one plus one.", "2", dataset="math500", split="test",
                      checker="pinned" if method == "prm800k" else None) for i in (1, 2)]
    monkeypatch.setattr(submission, "load_tasks", lambda *a, **k: tasks)
    monkeypatch.setattr(submission, "subprocess_grade", lambda *a: True)
    monkeypatch.setattr(scoring, "subprocess_grade", lambda kind, checker, gold, answer: gold == answer)
    replies["content"] = lambda req: "2"
    args = ("configs/mbpp_local_baseline.yaml", "--dataset", "math500", "--math_grader", method,
            "--output_dir", tmp_path, "--limit_per_split", 2)
    launch(monkeypatch, *args)
    run, = (tmp_path / "math500").iterdir()
    journal = run / "experiment.tasks.jsonl"
    first = journal.read_bytes().splitlines(keepends=True)[0]
    journal.write_bytes(first)
    count = len(local_endpoint)
    launch(monkeypatch, *args, "--resume", run.name, "--grade_only")
    replay = json.loads((run / "experiment.replay.json").read_text())
    assert replay["graded"] == denominator and replay["metrics"]["complete_score"] is None
    assert replay["metrics"][replay["metrics"]["primary_metric"]] == 1 / denominator
    assert journal.read_bytes() == first and len(local_endpoint) == count
    path = run / "run_config.json"
    saved = json.loads(path.read_text())
    saved["settings"]["math_grader"] = "other"
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="math grader"):
        launch(monkeypatch, *args, "--resume", run.name, "--grade_only")


def test_distinct_workers_reserve_first_choices_and_ignore_aliases():
    from las_mbpp.local_models import LocalModel, distinct_workers

    registry = {key: LocalModel(None, name) for key, name in (
        ("A", "first"), ("alias", "FIRST"), ("B", "second"), ("C", "third"))}
    planned = {"x": "A", "y": "alias", "z": "B"}
    assert distinct_workers(planned, registry) == {"x": "A", "y": "C", "z": "B"}
    assert planned["y"] == "alias"
    with pytest.raises(BindingError, match="distinct"):
        distinct_workers(dict(planned, extra="B"), registry)


def test_pilot_grid_and_sample_guard():
    import subprocess
    from pathlib import Path

    from las_mbpp.benchmarks import SIZES
    from las_mbpp.cli.pilot import TRACKS

    script = Path(__file__).resolve().parents[1] / "scripts/run_pilot.sh"
    result = subprocess.run(["bash", script, "--dry-run", "--samples", "2"], capture_output=True, text=True, check=True)
    *lines, total = result.stdout.splitlines()
    assert len(lines) == len(set(lines)) == 96 and "192 submissions" in total
    assert set(TRACKS) == set(SIZES) - {"natural-plan-calendar", "natural-plan-trip"}
    for dataset in TRACKS:
        cells = [line.split() for line in lines if line.split()[1] == dataset]
        assert [cell[0] for cell in cells[:2]] == ["original", "full-heterogeneous"]
        assert [cell[2] for cell in cells[2:]] == list(LOCAL_MODELS)
    for bad in ("0", "-1", "66"):
        assert subprocess.run(["bash", script, "--dry-run", "--samples", bad], capture_output=True, check=False).returncode == 2


def test_sampled_pilot_preparation_uses_legacy_settings(tmp_path, monkeypatch):
    from las_mbpp.cli import pilot

    def freeze(root, samples, settings, saved):
        assert settings["max_tokens"] == settings["las_max_tokens"] == 4096
        assert settings["export_excel"]
        return {"selection": {}, "blocked": {}}

    monkeypatch.setattr(pilot, "freeze", freeze)
    monkeypatch.setattr(pilot, "load_env_file", lambda *args: None)
    assert pilot.pilot("prepare-only", tmp_path, 2) == 0


def test_pilot_checks_assignments_votes_and_logs(tmp_path, monkeypatch, local_gate, local_endpoint, replies):
    pytest.importorskip("openpyxl")
    from las_mbpp.benchmarks import task_row
    from las_mbpp.cli import pilot
    from las_mbpp.workflows import submission

    model_dir, checkpoint, _ = local_gate
    monkeypatch.setenv("GATE_MODEL_NAME", str(model_dir))
    monkeypatch.setenv("GATE_CHECKPOINT_PATH", str(checkpoint))
    dataset = "hiddenbench-hidden"
    task = task_row("case", "Choose.", "A", dataset=dataset, split="test", release_hash="pinned",
                    agents=list("ABC"), facts=["private-fact-a", "private-fact-b", "private-fact-c"],
                    options="AB", vote_mode="strict")
    monkeypatch.setattr(submission, "load_tasks", lambda *a, **k: [task])
    replies["content"] = lambda request: "A"
    plan = {
        "samples": 1, "selection": {dataset: {"items": [pilot.identity(task)], "rosters": [task["agents"]]}},
        "config": {"llm_api": "local", "las_llm_api": "local", "model": MODEL, "las_model": ROUTER,
                   "gate_threshold": 1, "task_concurrency": 1, "export_excel": True, "max_tokens": 64},
    }
    setup = pilot.prepare_workers(tmp_path, plan)
    snapshots = {}
    for arm, model, count in (("original", None, 1), ("full-heterogeneous", None, 3),
                              ("homogeneous", next(iter(LOCAL_MODELS)), 1)):
        directory = tmp_path / arm / dataset
        pilot.run_cell(directory, plan, arm, model, dataset, setup, snapshots)
        metrics = pilot.check_cell(directory, plan, arm, model, dataset)
        assert metrics["models_seen"] == count and metrics["score"] == 1
        report = json.loads((directory / "experiment.json").read_text())
        calls = report["tasks"][0]["calls"]
        for letter in "ABC":
            own = [c for c in calls if c["agent_name"] == "debate_agent_" + letter]
            assert {c["stage_name"] for c in own} == {"debate_initial", "debate_final", "vote_pre", "vote_post"}
            assert len({c["reported_model"] for c in own}) == 1
        assert (directory / "experiment.router.pth").samefile(tmp_path / "original" / dataset / "experiment.router.pth")
    before = len(local_endpoint)
    pilot.run_cell(directory, plan, arm, model, dataset, setup, snapshots)
    assert len(local_endpoint) == before
    (directory / "experiment.events.jsonl").write_text("")
    with pytest.raises(ValueError, match="Empty"):
        pilot.check_cell(directory, plan, arm, model, dataset)


def test_matched_uncapped_and_distinct():
    from las_mbpp.local_models import generation_options
    from las_mbpp.matched import placement

    models = list(LOCAL_MODELS)
    assert generation_options(MODEL, MODEL, 0, None) == {"temperature": 0}
    native = {"A": models[1], "B": models[1], "C": models[0]}
    assert list(placement(native, "full-heterogeneous").values()) == [models[1], models[2], models[0]]
    assert placement(native, "original") == native
    with pytest.raises(ValueError):
        placement(dict.fromkeys("ABCDEFG", MODEL), "full-heterogeneous")
