"""Public planning grammars and private feasibility checks."""

import contextlib
import importlib
import io
import json
import os
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

from las_mbpp.local_models import unique_object
from las_mbpp.releases import TRAVEL_FILES, sha256

TIME = r"(\d{1,2}:\d{2}[AP]M)"
START = re.compile(rf"You start at (.+?) at {TIME}")
TRAVEL = re.compile(rf"You travel to (.+?) in (\d+) minutes and arrive at {TIME}")
WAIT = re.compile(rf"You wait until {TIME}")
MEET = re.compile(rf"You meet (.+?) for (\d+) minutes from {TIME} to {TIME}")


def clock(value):
    t = datetime.strptime(value.strip(), "%I:%M%p")
    return t.hour * 60 + t.minute


def steps(text):
    _, marker, plan = text.partition("SOLUTION:")
    return [part.strip() for part in (plan if marker else text).split(".") if part.strip()]


def valid_steps(text):
    plan = steps(text)
    if not plan or not START.fullmatch(plan[0]):
        return False
    try:
        for i, step in enumerate(plan):
            if i and not any(pattern.fullmatch(step) for pattern in (TRAVEL, WAIT, MEET)):
                return False
            for value in re.findall(TIME, step):
                clock(value)
    except ValueError:
        return False
    return True


def rules(row):
    (location, start), *people = row["constraints"]
    constraints = {}
    for name, place, window, duration in people:
        begin, end = map(clock, window.split("to"))
        constraints[name] = (place, begin, end, duration)
    return location, clock(start), constraints


def released_count(plan, row):
    # NATURAL PLAN's count ignores declared travel and meeting durations and accepts a prefix.
    location, now, people = rules(row)
    met = set()
    for step in plan:
        try:
            if step.startswith("You start"):
                continue
            if step.startswith("You travel"):
                dest = step.split("travel to ")[1].split(" in")[0].strip()
                now += row["dist_matrix"][location][dest]
                location = dest
            elif step.startswith("You wait"):
                until = clock(step.split("wait until ")[1])
                if until <= now:
                    break
                now = until
            elif step.startswith("You meet"):
                name = step.split("meet ")[1].split(" for")[0].strip()
                place, begin, end, duration = people[name]
                if name in met or location != place or now < begin or now + duration > end:
                    break
                met.add(name)
                now += duration
            else:
                break
        except ValueError:
            break
        except (IndexError, KeyError):
            return None
    return len(met)


def grade_meeting(text, row):
    plan = steps(text)
    reference = released_count(steps(" ".join(row["golden_plan"])), row)
    if reference is None:
        raise ValueError("Invalid reference meeting plan")
    count = released_count(plan, row) if plan else None
    location, now, people = rules(row)
    met = set()
    failure = None
    try:
        start = plan and START.fullmatch(plan[0])
        if not start or start[1] != location or clock(start[2]) != now:
            raise ValueError("invalid_start" if plan else "missing_plan")
        for step in plan[1:]:
            if match := TRAVEL.fullmatch(step):
                dest, duration, arrival = match.groups()
                if (row["dist_matrix"].get(location, {}).get(dest) != int(duration)
                        or now + int(duration) != clock(arrival)):
                    raise ValueError("invalid_travel")
                location, now = dest, clock(arrival)
            elif match := WAIT.fullmatch(step):
                if clock(match[1]) <= now:
                    raise ValueError("invalid_wait")
                now = clock(match[1])
            elif match := MEET.fullmatch(step):
                name, duration, start, finish = match.groups()
                if name not in people or name in met or people[name][0] != location:
                    raise ValueError("invalid_attendee_or_location")
                _, begin, end, minimum = people[name]
                if (clock(start) != now or now < begin or clock(finish) > end or int(duration) < minimum
                        or clock(finish) - now != int(duration)):
                    raise ValueError("invalid_meeting_time")
                met.add(name)
                now = clock(finish)
            else:
                raise ValueError("invalid_step")
    except ValueError as exc:
        failure = str(exc)
    correct = not failure and len(met) == reference
    return dict(valid_answer=not failure, correct=correct, reference_meetings=reference,
                valid_meetings=len(met), released_meetings=count, released_count_match=count == reference,
                exceeds_reference=not failure and len(met) > reference,
                evaluation_status=failure or ("ok" if correct else "different_meeting_count"))


FIELDS = ("days", "current_city", "transportation", "breakfast", "attraction", "lunch", "dinner", "accommodation")
ROUTE = re.compile(r"from\s+(.+?)\s+to\s+([^,]+)(?=[,\s]|$)")
COMMON = ("is_reasonable_visiting_city", "is_valid_restaurants", "is_valid_attractions", "is_valid_accommodation",
          "is_valid_transportation", "is_valid_information_in_current_city", "is_valid_information_in_sandbox",
          "is_not_absent")
HARD = {"house rule": "valid_room_rule", "cuisine": "valid_cuisine", "room type": "valid_room_type",
        "transportation": "valid_transportation"}


def itinerary(text, days):
    if len(text) > 64000:
        return None
    try:
        plan = json.loads(text, object_pairs_hook=unique_object)
    except (ValueError, RecursionError):
        return None
    if not isinstance(plan, list) or len(plan) != days:
        return None
    for number, day in enumerate(plan, 1):
        if not isinstance(day, dict) or day.keys() != set(FIELDS):
            return None
        if type(day["days"]) is not int or day["days"] != number:
            return None
        if any(not isinstance(day[k], str) or not day[k].strip() for k in FIELDS[1:]):
            return None
        city, transport = day["current_city"].strip(), day["transportation"]
        if city == "-" or ("from" in city and not ROUTE.search(city)):
            return None
        if "flight number" in transport.lower() and (
                not re.search(r"Flight Number: [^,\s]+", transport)
                or not (ROUTE.search(city) or ROUTE.search(transport))):
            return None
    return plan


def grade_travel(plan, query, commonsense, hard):
    required = {"valid_cost"} | {v for k, v in HARD.items() if query["local_constraint"][k] is not None}
    common, constraints = {}, {}
    if plan is not None:
        try:
            common = commonsense(query, plan)
        except ValueError as exc:
            if not str(exc).startswith("The transportation "):
                raise
            plan = None
        if plan is not None and common["is_not_absent"][0] and common["is_valid_information_in_sandbox"][0]:
            constraints = hard(query, plan)
    checks = {}
    for key in (*COMMON, "valid_cost", *HARD.values()):
        if key in COMMON:
            applicable = plan is None or common[key][0] is not None
            result = common
        else:
            applicable = key in required
            result = constraints
        value, reason = result.get(key, (None, "not_checked"))
        checked = applicable and value is not None
        checks[key] = dict(applicable=applicable, checked=checked, passed=bool(value) if checked else None, reason=reason)
    success = plan is not None and all(c["passed"] for c in checks.values() if c["applicable"])
    return dict(correct=success, valid_answer=plan is not None, delivered=plan is not None, constraints=checks)


def travel_worker(directory, query=None, plan=None):
    """Run once in a fresh interpreter. Import only the pinned checker modules."""
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        root = Path(tmp)
        (root / "database").symlink_to(directory / "database")
        for name, digest in TRAVEL_FILES.items():
            if not name.endswith(".py"):
                continue
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((directory / name).read_bytes())
            if sha256(target) != digest:
                raise ValueError("Unrecognized TravelPlanner checker")
        helper = root / "utils/func.py"
        code = helper.read_text()
        ui = "import gradio as gr\n"
        annotation = "def judge_submit_info(info, current_day, label, annotation_data, *tested_data):\n"
        if code.count(ui) != 1 or code.count(annotation) != 1:
            raise ValueError("Unexpected annotation helper")
        helper.write_text(code.replace(ui, "").replace(annotation, annotation + "    " + ui))
        sys.path.insert(0, tmp)
        os.chdir(root / "evaluation")
        try:
            from evaluation.commonsense_constraint import evaluation as common
            from evaluation.hard_constraint import evaluation as hard

            importlib.import_module("tools.googleDistanceMatrix.apis").eval = float
            for name in TRAVEL_FILES:
                if name.endswith(".py"):
                    module = sys.modules[name[:-3].replace("/", ".")]
                    if Path(module.__file__).resolve() != root / name:
                        raise RuntimeError("Wrong checker imported")
            return grade_travel(plan, query, common, hard) if query else {"ready": True}
        finally:
            os.chdir(directory)
            sys.path.pop(0)


# Public extraction follows the release. Structural diagnostics never feed back into generation.
CALENDAR_SLOT = re.compile(r"([A-Za-z]+), ([0-9]+):([0-9]+) - ([0-9]+):([0-9]+)")
FLIGHT = re.compile(r"Day (\d+).*from (\w+) to (\w+)")


def calendar_slot(text):
    match = CALENDAR_SLOT.search(text)
    if match:
        day, h, m, end, minutes = match.groups()
        if len(h) <= 3 and len(end) <= 3:
            return [day, int(h) + .5 * (m == "30"), int(end) + .5 * (minutes == "30")]


def grade_calendar(text, row):
    expected = calendar_slot(row["golden_plan"])
    if not expected:
        raise ValueError("Invalid calendar reference")
    parsed = calendar_slot(text)
    slots = CALENDAR_SLOT.findall(text)
    off_grid = any(m not in ("00", "30") or n not in ("00", "30") for _, _, m, _, n in slots)
    strict = bool(parsed and len(slots) == 1 and not off_grid and 0 <= parsed[1] < parsed[2] <= 24
                  and parsed[0] in ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"))
    return dict(valid_answer=bool(parsed), correct=parsed == expected, released_solve=parsed == expected,
                parsed_prediction=parsed, strict_valid=strict, off_grid=off_grid, multiple_slots=len(slots) > 1,
                exact_plan_match=strict and parsed == expected)


def trip_stays(text):
    cities, days = [], [1]
    last = horizon = None
    try:
        for line in text.splitlines():
            if header := re.search(r"European cities for (\d+) days", line):
                horizon = int(header[1])
            if visit := re.search(r"\d+-(\d+)", line):
                last = int(visit[1])
                if last == horizon:
                    break
            if flight := FLIGHT.search(line):
                if not cities:
                    cities.append(flight[2])
                cities.append(flight[3])
                days.append(int(flight[1]))
    except ValueError:
        return []
    if not cities or last is None:
        return []
    days.append(last)
    return [[city, days[i+1] - days[i] + 1] for i, city in enumerate(cities)]


def grade_trip(text, row):
    expected = [[city, int(n)] for city, n in zip(filter(None, row["cities"].split("**")),
                                                  filter(None, row["durations"].split("**")), strict=True)]
    if not expected:
        raise ValueError("Invalid trip reference")
    actual = trip_stays(text)
    flights = FLIGHT.findall(text)
    continuous = bool(flights) and all(a[2] == b[1] for a, b in zip(flights, flights[1:]))
    rules = row.get("flight_rules", "")
    possible = all(f"{a} and {b}" in rules or f"{b} and {a}" in rules or f"from {a} to {b}" in rules
                   for _, a, b in flights) if rules else None
    positive = bool(actual) and all(n > 0 for _, n in actual)
    complete = len(actual) == len(expected) == len(flights) + 1
    unique = len({city for city, _ in actual}) == len(actual)
    horizon = sum(n-1 for _, n in actual) == sum(n-1 for _, n in expected)
    structural = positive and complete and continuous and unique and horizon and possible is not False
    match = actual[:len(expected)] == expected
    return dict(valid_answer=bool(actual), parsed_prediction=actual, correct=match, released_solve=match,
                exact_plan_match=actual == expected, complete_stays=complete, positive_stays=positive,
                continuous_flights=continuous, possible_flights=possible, distinct_cities=unique,
                matches_horizon=horizon, structurally_valid=structural, strict_valid=structural)
