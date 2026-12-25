"""Official benchmark inputs, public projections and deterministic selection."""

from __future__ import annotations

import ast
import csv
import gzip
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from string import ascii_uppercase

from las_mbpp import planning
from las_mbpp.releases import release
from las_mbpp.scoring import feasible, number

PLUS_NAMES = {"mbpp-plus": "mbpp", "humaneval-plus": "humaneval"}
SELECTED_GRADES = {"math500", "natural-plan-meeting", "natural-plan-calendar", "natural-plan-trip", "medxpertqa-text", "travelplanner-sole"}
SIZES = {
    "mbpp-plus": 378, "humaneval-plus": 164, "mmlu": 14042, "gsm8k": 1319, "math500": 500,
    "masbench-reasoning": 300, "masbench-scheduling": 200, "natural-plan-meeting": 1000,
    "natural-plan-calendar": 1000, "natural-plan-trip": 1600,
    "travelplanner-sole": 1000, "medxpertqa-text": 2450, "hiddenbench-hidden": 65, "hiddenbench-full": 65,
}
DATASETS = ("mbpp", "humaneval", *SIZES)


MBPP_RELEASE_URL = (
    "https://raw.githubusercontent.com/google-research/google-research/"
    "3f540f420bfae7e6ce48365a68d0ae003feb2f87/mbpp/sanitized-mbpp.json"
)
MBPP_RELEASE_SHA256 = "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9"
MBPP_SPLITS = {"prompt": (1, 10), "test": (11, 510), "validation": (511, 600), "train": (601, 974)}


def read_mbpp_release(path: Path) -> dict:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != MBPP_RELEASE_SHA256:
        raise ValueError(f"{path} is not the pinned Google Research sanitized MBPP release.")
    rows = json.loads(data)
    return {
        split: [row for row in rows if interval[0] <= row["task_id"] <= interval[1]]
        for split, interval in MBPP_SPLITS.items()
    }


def sanitized_mbpp_records(split, hub_loader):
    local = os.environ.get("MBPP_SANITIZED_JSON")
    if local:
        try:
            return read_mbpp_release(Path(local))[split]
        except (KeyError, OSError, ValueError) as exc:
            raise RuntimeError(
                f"Cannot load sanitized MBPP split {split!r} from MBPP_SANITIZED_JSON. "
                "Prepare the pinned copy with python -m las_mbpp.cli.prepare_data mbpp --mbpp-json PATH."
            ) from exc
    return hub_loader("google-research-datasets/mbpp", "sanitized", split=split)


def dataset_name(name):
    return {"mbppplus": "mbpp-plus", "humanevalplus": "humaneval-plus"}.get(name, name)


def add_dataset_argument(parser):
    parser.add_argument("--dataset", type=dataset_name, choices=DATASETS, default="mbpp")
    parser.add_argument("--balanced_mmlu", action="store_true", help="Use the seeded 57 × 25 MMLU cohort.")
    parser.add_argument("--vote_mode", choices=("decision", "measure", "strict"), default="decision",
                        help="HiddenBench coordinator decision, diagnostic ballots or strict post majority.")
    parser.add_argument("--format_retries", type=int, choices=range(4), default=0)
    parser.add_argument("--math_grader", choices=("math-verify", "prm800k"), default="math-verify")
    parser.add_argument("--probe", action="store_true", help="Check configured worker identities and exit.")


def generation_args(parser, native_limit, argv=None, matched=None):
    args = parser.parse_args(argv)
    args.matched = matched
    if args.compare_profile and (not args.grade_only or not args.dataset.startswith("hiddenbench-")
                                 or args.vote_mode == "decision"):
        parser.error("--compare_profile needs --grade_only on HiddenBench with measured or strict votes")
    if args.grade_only and (not args.resume or args.probe or args.dataset not in SIZES):
        parser.error("--grade_only needs --resume with a benchmark dataset and cannot be combined with --probe")
    if matched:
        from las_mbpp.matched import check_child
        check_child(args)
    elif args.max_tokens is None:
        extended = (*PLUS_NAMES, "natural-plan-meeting", "travelplanner-sole", "medxpertqa-text")
        args.max_tokens = native_limit if args.dataset not in SIZES else (4096 if args.dataset in extended else 1024)
    return args


def load_official_problems(dataset):
    if dataset in PLUS_NAMES:
        root, digest = release(dataset)
        with gzip.open(root / "test.gz") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        problems = {row["task_id"]: row for row in rows}
        if len(rows) != SIZES[dataset] or len(problems) != len(rows):
            raise ValueError(f"Unexpected {dataset} release")
        return problems, digest
    from evalplus.data.humaneval import get_human_eval

    return get_human_eval(), None


def balanced_mmlu(tasks):
    by_subject = defaultdict(list)
    for task in tasks:
        by_subject[task["private"]["subject"]].append(task)
    if len(by_subject) != 57 or min(map(len, by_subject.values())) < 25:
        raise ValueError("Expected 57 MMLU subjects with at least 25 items")
    rng = random.Random(20260906)
    samples = [rng.sample(by_subject[key], 25) for key in sorted(by_subject)]
    return [task for group in zip(*samples, strict=True) for task in group]


def options_text(options):
    return "\n".join(f"{letter}. {value}" for letter, value in options.items())


def task_row(identifier, description, private, **extra):
    if type(identifier) not in (int, str) or not str(identifier).strip() or not description.strip():
        raise ValueError("Missing benchmark ID or question")
    return dict(task_id=identifier, benchmark_id=identifier, description=description, private=private,
                tests=[], prompt_stub="", function_name="", **extra)


def mas_row(identifier, question, facts, answer, difficulty):
    if any(not fact.strip() for fact in facts):
        raise ValueError("Missing MASBench evidence")
    query = (f"Question: {question}\n\nDesign a team with exactly {len(facts)} workers. "
             "Each worker will receive separate private information during execution. "
             "The final decision is based on their public responses.")
    return task_row(identifier, query, answer, facts=facts, difficulty=difficulty)


def calendar_rows(root):
    question = ("Find one common 20-minute meeting for five participants on any ONE day from Day 1 through Day 5. "
                "Use 10-minute increments. Every participant is unavailable 00:00–08:00, "
                "12:00–14:00, and 18:00–20:00 each day. Use the private calendars. "
                "Workers propose possible starts from their own calendars. Choose a start supported by all five. "
                "The final decision must be one slot, formatted as `Day N HH:MM-HH:MM`.")

    def minute(day, value):
        hour, minute = map(int, value.split(":"))
        return (day - 1) * 1440 + 60 * hour + minute

    def available(busy):
        occupied = {tick for a, b in busy for tick in range(a // 10, b // 10)}
        return {t for t in range(720) if t % 144 < 143 and t not in occupied and t + 1 not in occupied}

    for count in range(2, 6):
        for folder in sorted((root / str(count)).iterdir(), key=lambda p: int(p.name)):
            facts, calendars = [], []
            for member in range(1, 6):
                data = json.loads((folder / f"Member{member}_final_schedule.json").read_text())
                busy = []
                for activity in data["activities"]:
                    day = activity["date"]
                    start, end = [minute(day, value) for value in activity["duration"].split("-")]
                    if end == (day - 1) * 1440:
                        end += 1440
                    if not (1 <= day <= 5 and start < end <= day * 1440 and start % 10 == end % 10 == 0):
                        raise ValueError("Invalid calendar interval")
                    busy.append([start, end])
                calendars.append(busy)
                starts = sorted(available(busy))
                lines = []
                for d in range(5):
                    slots = [f"{t % 144 // 6:02}:{t % 6 * 10:02}" for t in starts if t // 144 == d]
                    lines.append(f"Day {d + 1} possible starts: {', '.join(slots) or 'none'}")
                facts.append("\n".join(lines))
            meetings = json.loads((folder / "task_plans").read_text())["meeting"]["solutions"]
            solutions = [[s["start_time"], s["end_time"]] for s in meetings]
            expected = set.intersection(*map(available, calendars))
            if (not solutions or sorted(solutions) != [[a, a + 2] for a in sorted(expected)]
                    or not all(feasible(a * 10, calendars) for a in expected)):
                raise ValueError("Inconsistent MASBench reference slot")
            yield mas_row(f"{count}/{folder.name}", question, facts, dict(calendars=calendars, solutions=solutions),
                          "complex" if count < 4 else "simple")


def travel_rows(root):
    with (root / "test.csv").open(newline="", encoding="utf8") as stream, (
        root / "database/test_ref_info.jsonl"
    ).open(encoding="utf8") as refs:
        for i, (query, line) in enumerate(zip(csv.DictReader(stream), refs, strict=True), 1):
            if query.get("idx") and int(query["idx"]) != i:
                raise ValueError("TravelPlanner query order differs")
            for key in ("days", "visiting_city_number", "people_number"):
                query[key] = int(query[key])
            query["budget"] = float(query["budget"])
            for key in ("date", "local_constraint"):
                query[key] = ast.literal_eval(query[key])
            prompt = (query["query"] + "\n\nSole-Planning reference information:\n"
                      + json.dumps(json.loads(line), ensure_ascii=False)
                      + "\nSubmit only a JSON array with one object per trip day. Each object has the keys "
                      + ", ".join(planning.FIELDS)
                      + ". Use integer days starting at 1 and strings for the other fields. Return to the origin on the last day. "
                      'On travel days use "from ORIGIN to DESTINATION" for current_city and include that route in '
                      'transportation, e.g. "Flight Number: ID, from ORIGIN to DESTINATION, Departure Time: HH:MM, '
                      'Arrival Time: HH:MM". Otherwise use just the city. Copy exact names from the reference in '
                      '"NAME, CITY" format. Separate attractions with semicolons. Do not repeat restaurants or '
                      'attractions. Include lodging for every night. Use "-" only for inapplicable fields.')
            yield task_row(f"travelplanner:test:{i}", prompt, query, days=query["days"], checker=str(root))


def project(dataset, root):
    if dataset == "masbench-scheduling":
        yield from calendar_rows(root / "calendars")
    elif dataset == "masbench-reasoning":
        for row in json.loads((root / "reasoning.json").read_text()):
            facts = ["\n".join(f"{title}: {' '.join(parts)}" for title, parts in row["context"][agent])
                     for agent in ("agent_a", "agent_b")]
            yield mas_row(row["id"], row["question"] + "\nReturn only the concise answer.",
                          facts, row["answer"], row["level"])
    elif dataset.startswith("hiddenbench-"):
        for row in json.loads((root / "benchmark.json").read_text()):
            for key in ("hidden_information", "shared_information", "possible_answers"):
                if not isinstance(row[key], list) or not row[key] or any(not s.strip() for s in row[key]):
                    raise ValueError("Invalid HiddenBench facts or choices")
            facts, answers = row["hidden_information"], row["possible_answers"]
            if not row["description"].strip() or len(set(answers)) != len(answers) or len(answers) > 26:
                raise ValueError("Invalid HiddenBench description or choices")
            options = dict(zip(ascii_uppercase[:len(answers)], answers, strict=True))
            shared = "\n".join("- " + fact for fact in row["shared_information"])
            prompt = (f"Question: {row['description']}\n\nShared information:\n{shared}\n\nChoices:\n"
                      f"{options_text(options)}\n\nDesign a team with exactly {len(facts)} workers. "
                      "Each worker will receive its evidence during execution. "
                      "Use the worker outputs to choose an answer. Return only the choice label.")
            yield task_row(row["id"], prompt, ascii_uppercase[answers.index(row["correct_answer"])],
                           options=options, facts=facts, scenario_family_id=row.get("scenario_family_id"))
    elif dataset == "travelplanner-sole":
        yield from travel_rows(root)
    elif dataset.startswith("natural-plan-"):
        name = dataset.split("-")[-1]
        for key, row in json.loads((root / f"{name}.json").read_text()).items():
            private = {k: v for k, v in row.items() if not k.startswith(("prompt_", "pred_"))}
            if name == "trip":
                private["flight_rules"] = row["prompt_0shot"].partition("direct flights:")[2].split("\n\n")[0]
            yield task_row(key, row["prompt_5shot"], private)
    elif dataset == "mmlu":
        from pyarrow.parquet import read_table

        for index, row in enumerate(read_table(root / "test.parquet").to_pylist()):
            question = row["question"].strip()
            if not question or len(row["choices"]) != 4 or type(row["answer"]) is not int or row["answer"] not in range(4):
                raise ValueError("Malformed MMLU input")
            options = dict(zip("ABCD", row["choices"], strict=True))
            query = f"{question}\nChoices:\n{options_text(options)}\nReturn only the choice label."
            yield task_row(f"mmlu:test:{index}", query, dict(label="ABCD"[row["answer"]], subject=row["subject"]),
                           options=options)
    else:
        with (root / "test.jsonl").open(encoding="utf8") as stream:
            for i, row in enumerate(map(json.loads, stream)):
                if dataset == "math500":
                    yield task_row(row.get("unique_id") or f"math500:test:{i}",
                                   row["problem"] + "\nReturn only the final mathematical answer.", row["answer"])
                elif dataset == "gsm8k":
                    match = re.search(r"(?m)^####\s*([-+\d,.]+)\s*$", row["answer"])
                    if not row["question"].strip() or not match or number(match[1]) is None:
                        raise ValueError("Invalid GSM8K reference or question")
                    yield task_row(f"gsm8k:test:{i}", row["question"].strip() + "\nReturn only the final number.",
                                   match[1].replace(",", ""))
                elif dataset == "medxpertqa-text":
                    if not row["question"].strip() or row["label"] not in row["options"]:
                        raise ValueError("Invalid MedXpertQA question or answer key")
                    prompt = row["question"].strip() + "\nSubmit only the final choice label."
                    yield task_row(row["id"], prompt, {k: row.get(k) for k in ("label", "question_type", "medical_task")},
                                   options=row["options"])


def load_tasks(dataset, split, *, limit, task_ids, native_loader, balanced=False, vote_mode="decision", math_grader="math-verify"):
    if limit is not None and limit < 0:
        raise ValueError("Negative sample limits are invalid")
    if dataset == "mbpp":
        if split not in MBPP_SPLITS:
            raise ValueError("Unsupported MBPP split")
        return native_loader(split=split, limit=limit or None, task_ids=task_ids)
    if dataset.startswith("masbench-"):
        levels = ("easy", "hard") if dataset.endswith("reasoning") else ("simple", "complex")
        if split not in ("test", *levels):
            raise ValueError("Unknown MASBench difficulty")
    elif split != "test":
        raise ValueError(f"{dataset} has only an official test split")
    if dataset in PLUS_NAMES or dataset == "humaneval":
        problems, digest = load_official_problems(dataset)
        tasks = []
        for key, row in problems.items():
            entry, prompt = row["entry_point"], row["prompt"]
            if dataset == "humaneval":
                tasks.append(dict(task_id=int(key.split("/")[-1]), benchmark_id=key, split=split, tests=[],
                                  description=prompt.strip(), prompt_stub=prompt, function_name=entry,
                                  benchmark_name="HumanEval", reference_code=prompt + row["canonical_solution"],
                                  evaluation_tests=[row["test"] + f"\ncheck({entry})"]))
            else:
                query = ("Task domain: code_generation\nOutput contract: complete_executable_python3_program\n"
                         "Implement the Python function below. Return the entire Python solution.\n\n" + prompt)
                task = task_row(key, query, row, evalplus=PLUS_NAMES[dataset])
                task["function_name"] = entry
                if dataset == "humaneval-plus":
                    task["prompt_stub"] = prompt
                tasks.append(task)
    else:
        root, digest = release(dataset)
        tasks = list(project(dataset, root))
    index = {str(t["task_id"]): t for t in tasks}
    if len(index) != len(tasks) or len(tasks) != SIZES.get(dataset, 164):
        raise ValueError(f"Duplicate ID or incorrect {dataset} release size")
    if dataset.startswith("masbench-"):
        if Counter(t["difficulty"] for t in tasks) != dict(zip(levels, (200 if dataset.endswith("reasoning") else 100, 100), strict=True)):
            raise ValueError("Wrong MASBench difficulty counts")
        if split != "test":
            tasks = [t for t in tasks if t["difficulty"] == split]
    if dataset == "mmlu" and task_ids is None and (balanced or limit and limit <= 1425):
        tasks = balanced_mmlu(tasks)
    if task_ids is not None:
        if dataset.startswith("hiddenbench-") and any(type(k) is not int for k in task_ids):
            raise ValueError("Expected integer HiddenBench IDs")
        if any(type(k) not in (str, int) for k in task_ids):
            raise ValueError("Invalid task ID type")
        if limit:
            raise ValueError("Exact IDs conflict with a sample limit")
        lookup = {str(t["task_id"]): t for t in tasks}
        requested = [str(value) for value in task_ids]
        if dataset in PLUS_NAMES:
            prefix = "Mbpp" if dataset == "mbpp-plus" else "HumanEval"
            requested = [f"{prefix}/{key}" if key.isdigit() else key for key in requested]
        if not requested or len(set(requested)) != len(requested) or not set(requested) <= lookup.keys():
            raise ValueError("Empty, duplicate or foreign task IDs")
        tasks = [lookup[key] for key in requested]
    if limit:
        tasks = tasks[:limit]
    if dataset == "humaneval":
        return tasks
    if dataset == "math500" and math_grader == "prm800k":
        checker = str(release("prm800k")[0])
    for task in tasks:
        task.update(dataset=dataset, split=split, release_hash=digest, source_id=task["benchmark_id"])
        if "facts" in task:
            task["agents"] = list(ascii_uppercase[:len(task["facts"])])
        if dataset.startswith("hiddenbench"):
            task["vote_mode"] = vote_mode
        if dataset == "math500" and math_grader == "prm800k":
            task["checker"] = checker
    return tasks
