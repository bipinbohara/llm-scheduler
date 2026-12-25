"""Offline acceptance runner. Use --project reference or --project NAME --repo CHECKOUT."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from adapters import connect, ensure, PROJECTS

BASE = Path(__file__).resolve().parent
PINS = {
    "choices": "9dfe6c0cfff1089b0efd0632a98485f43856fb7b43838fa1067427f8827829ca",
    "guards": "b0055b62ac71d5734a35ea55f59b691412e9e371d552f03f0aae4c93d20babb1",
    "rosters": "a4d656d5b435f92bdf1a5c012e643ba8659954cfbd0348fc5c731c7dd47ef527",
}


def read(name):
    data = (BASE / "fixtures" / f"{name}.json").read_bytes()
    ensure(hashlib.sha256(data).hexdigest() == PINS[name], "Changed fixture: " + name)
    return json.loads(data)


def expected(token, options):
    if token in ("conflict", "malformed"):
        return None, token
    ensure(len(token) == 1 and token in options, f"Bad expectation {token!r}")
    return token, "accepted"


def check(api, track, opts, text, answer, ballot):
    errors = {}
    label, reason = expected(answer, opts)
    checks = 0

    def compare(field, got, wanted):
        nonlocal checks
        checks += 1
        if got != wanted or type(got) is not type(wanted):
            errors[field] = {"expected": wanted, "actual": got}

    compare("public", api.public(track, text, opts), reason)
    if ballot is not None:
        vote, decision = api.ballot(text, opts)
        vote_label, vote_status = expected(ballot, opts)
        compare("ballot.label", vote, vote_label)
        compare("ballot.status", decision, vote_status)
    # Test against every legal key twice, in opposite orders, without model traffic.
    for batch, keys in [("grade", opts), ("repeat", opts[::-1])]:
        for key in keys:
            parsed, valid, correct = api.grade(track, text, opts, key)
            compare(f"{batch}.{key}.label", parsed, label)
            compare(f"{batch}.{key}.valid", valid, label is not None)
            compare(f"{batch}.{key}.correct", correct, label == key)
    compare("public.after", api.public(track, text, opts), reason)
    if ballot is not None:
        new_vote, new_status = api.ballot(text, opts)
        compare("ballot.after.label", new_vote, vote_label)
        compare("ballot.after.status", new_status, vote_status)
    return errors, checks


def execute(api):
    corpus = read("choices")
    ids = [r["id"] for r in corpus["cases"]]
    ensure(ids == list(range(1, 178)), "Missing fixture ID")
    ensure(len({c["text"] for c in corpus["cases"]}) == 177, "Duplicate text")
    failures, totals, counts = [], Counter(), Counter()
    checks = 0

    def run(group, case, track, opts, raw, answer, ballot):
        nonlocal checks
        totals[group] += 1
        try:
            errors, num = check(api, track, opts, raw, answer, ballot)
            checks += num
        except Exception as exc:
            errors = {"exception": f"{type(exc).__name__}: {exc}"}
        if errors:
            counts[group] += 1
            failures.append(dict(group=group, id=case, track=track, options=opts, text=raw, errors=errors))

    for case in corpus["cases"]:
        for track, opts in corpus["profiles"].items():
            e = case["expected"][track]
            run("core", case["id"], track, opts, case["text"], e["answer"], e["ballot"])
    for entry in read("guards"):
        run("guards", *entry)
    for name, n, ballots, complete, wins in read("rosters"):
        totals["rosters"] += 1
        try:
            parsed = [(v, api.ballot(t, "ABCD")[0]) for v, t in ballots]
            valid, success = api.tally(list(range(n)), parsed, "B")
            checks += 2
            if valid is complete and success is wins:
                continue
            errors = dict(expected=[complete, wins], actual=[valid, success])
        except Exception as exc:
            errors = {"exception": f"{type(exc).__name__}: {exc}"}
        counts["rosters"] += 1
        failures.append(dict(group="rosters", id=name, errors=errors))
    summary = {k: dict(total=v, passed=v-counts[k], failed=counts[k]) for k, v in totals.items()}
    return dict(policy=corpus["policy"], corpus_sha256=PINS["choices"], summary=summary,
                field_checks=checks, failures=failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, choices=("reference", *PROJECTS))
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--json", type=Path, help="write full machine-readable report")
    args = parser.parse_args()
    if (args.repo is None) != (args.project == "reference"):
        parser.error("Use --repo only and always for a project checkout.")
    api = connect(args.project, args.repo)
    result = execute(api)
    result["project"] = args.project
    if args.repo:
        head = subprocess.run(["git", "-C", str(args.repo), "rev-parse", "HEAD"],
                              capture_output=True, text=True)
        result["checkout_head"] = head.stdout.strip() if head.returncode == 0 else None
    result["adapter_targets_sha256"] = {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                                        for m in api.modules}
    if args.json:
        args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print(args.project, result["policy"], f'{result["field_checks"]:,} field checks')
    for section, metric in result["summary"].items():
        print(f'  {section:8} {metric["passed"]}/{metric["total"]} passed')
    for failure in result["failures"][:5]:
        key = next(iter(failure["errors"]))
        print(f'  {failure["id"]} {failure.get("track","")} {key}: {failure["errors"][key]}')
    if result["failures"]:
        print("FAIL. Use --json FILE for all differences.")
        return 1
    print("PASS. Native workflow integration still requires separate evidence.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
