"""Small public controls for offline grader preflight, separate from evaluation IDs."""

import json

from las_mbpp import planning, scoring
from las_mbpp.benchmarks import PLUS_NAMES


def travel_control():
    query = dict(
        days=3,
        org="Grand Junction",
        dest="Denver",
        people_number=1,
        visiting_city_number=1,
        budget=5000,
        local_constraint=dict.fromkeys(planning.HARD),
    )
    meals = iter(
        (
            "The Fatty Bao - Asian Gastro Bar",
            "The Urban Socialite",
            "Tasty Fare",
            "Nukkadwala",
            "Woods Spice",
            "Al Yousuf",
            "Sweet Sensations",
            "Starve Stalkers",
            "Rain Tree Grill",
        )
    )
    plan = []
    for i, (city, flight, visit) in enumerate(
        (
            ("from Grand Junction to Denver", "F0000000", "Denver Zoo"),
            ("Denver", None, "Denver Botanic Gardens"),
            ("from Denver to Grand Junction", "F0460765", "Denver Art Museum"),
        ),
        1,
    ):
        plan.append(
            dict(
                days=i,
                current_city=city,
                transportation=f"Flight Number: {flight}, {city}" if flight else "-",
                breakfast=next(meals) + ", Denver",
                lunch=next(meals) + ", Denver",
                dinner=next(meals) + ", Denver",
                attraction=visit + ", Denver",
                accommodation="Quaint & Charming 2BR + Futon, Denver" if i < 3 else "-",
            )
        )
    return query, json.dumps(plan)


def cases(dataset, checker=None):
    """Return task, correct, valid wrong, malformed. Votes are added by the caller."""
    task = dict(dataset=dataset)
    if dataset in PLUS_NAMES:
        name = PLUS_NAMES[dataset]
        key = "HumanEval/32" if name == "humaneval" else "Mbpp/2"
        entry = "find_zero" if name == "humaneval" else "linear_root"
        positive = f"def {entry}(xs): return -xs[0] / xs[1]"
        problem = dict(
            task_id=key,
            entry_point=entry,
            prompt="",
            atol=1e-6,
            canonical_solution=positive,
            base_input=[[[-1.0, 1.0]]],
            plus_input=[[[-2.0, 1.0]]],
        )
        return (
            dict(task, evalplus=name, private=problem, function_name=entry,
                 prompt_stub=f"def {entry}(xs):\n" if name == "humaneval" else ""),
            positive,
            f"def {entry}(xs): return 1.",
            "!",
        )
    if dataset.startswith("hiddenbench"):
        return dict(task, agents=["A", "B"], options="AB", vote_mode="strict", private="A"), "A", "B", ""
    if dataset in ("mmlu", "medxpertqa-text"):
        options = "ABCD" if dataset == "mmlu" else "ABCDEFGHIJ"
        return dict(task, options=options, private={"label": options[-1]}), options[-1], "A", "A or B"
    if dataset == "masbench-reasoning":
        return dict(task, private="north bridge"), "the north bridge", "west", ""
    if dataset == "masbench-scheduling":
        data = dict(calendars=[[[500, 510]], [], [], [], []], solutions=[[48, 50]])
        return dict(task, private=data), "Day 1 08:00-08:20", "Day 1 08:10-08:30", "Day 1 08:12-08:32"
    if dataset == "gsm8k":
        return dict(task, private="-1050"), "−1,050.0", "1050", "#### -1050"
    if dataset == "math500":
        return dict(task, private=r"\frac{1}{2}", checker=checker), "1/2", "2", "1 or 2"
    if dataset == "natural-plan-meeting":
        start = "You start at Home at 9:00AM."
        meet = " You meet Sam for 10 minutes from 9:00AM to 9:10AM."
        row = dict(
            constraints=[["Home", "9:00AM"], ["Sam", "Home", "9:00AM to 10:00AM", 10]],
            dist_matrix={},
            golden_plan=[start, meet],
        )
        return dict(task, private=row), start + meet, start, "?"
    if dataset == "natural-plan-trip":
        answer = "Day 1-3: Visit Rome\nDay 3: Fly from Rome to Paris\nDay 3-6: Visit Paris"
        return dict(task, private=dict(cities="Rome**Paris", durations="3**4")), answer, answer + "\nDay 3-7", "?"
    if dataset == "natural-plan-calendar":
        answer = "Monday, 9:00 - 9:30"
        return dict(task, private=dict(golden_plan=answer)), answer, answer.replace("Monday", "Friday"), "?"
    if dataset == "travelplanner-sole":
        query, answer = travel_control()
        return dict(task, private=query, days=3, checker=checker), answer, answer, "[]"
    raise ValueError("Unknown control")


def validate_grader(dataset, checker=None):
    task, *answers = cases(dataset, checker)
    task["matched"] = True
    for index, answer in enumerate(answers):
        votes = {"post": [dict(agent=a, label=answer or None) for a in "AB"]}
        if index == 1 and dataset == "travelplanner-sole":
            task["private"]["budget"] = 1
        result = scoring.grade_prediction(task, answer, votes)
        if (
            result.get("evaluation_error")
            or result["correct"] is not (index == 0)
            or result["valid_answer"] is not (index != 2)
        ):
            raise RuntimeError(f"{dataset} grader control {index} failed: {result}")
        if dataset in PLUS_NAMES and index == 1 and not result["evalplus_base_correct"]:
            raise RuntimeError(f"{dataset} base-only pass control failed")
    if dataset in PLUS_NAMES:
        task["private"]["plus_input"] = []
        empty = scoring.grade_prediction(task, answers[0])
        if not empty["correct"] or empty["suites"]["plus"]["total"] != 0:
            raise RuntimeError(f"{dataset} zero-extra-tests control failed")
