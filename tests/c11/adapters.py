"""Normalize native result fields only. Each run imports just one checkout."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace

PROJECTS = ("MASRouter-v2", "EvoRouter", "MASRubric", "LLM-as-Scheduler")


def ensure(ok, what):
    if not ok:
        raise ValueError(what)


def status(issue, conflict):
    if issue is None:
        return "accepted"
    ensure(isinstance(issue, str) and issue, f"Unexpected public issue {issue!r}")
    return "conflict" if issue == conflict else "malformed"


def normalize_tally(result):
    return result["complete"], result["strict_majority"]


def connect(name, repo=None):
    if name == "reference":
        import c11_choice as ref

        def public(track, text, opts):
            decision = ref.decide(text, opts)
            return "accepted" if decision in opts else decision

        def ballot(text, opts):
            decision = ref.decide(text, opts, ballot=True)
            return (decision, "accepted") if decision in opts else (None, decision)

        def grade(track, text, opts, key):
            return ref.grade(text, opts, key)

        return SimpleNamespace(public=public, ballot=ballot, grade=grade, tally=ref.tally,
                               modules=[ref])

    root = Path(repo).resolve(strict=True)
    # A project must resolve its own production parser. Do not accidentally
    # satisfy a missing import with the reference implementation beside this file.
    kit = Path(__file__).resolve().parent
    sys.path[:] = [str(root)] + [p for p in sys.path if Path(p).resolve() != kit]
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    if name == "MASRouter-v2":
        os.environ.update(MASROUTER_MATCHED_ANSWERS="1", MASROUTER_UNIFIED_VERSION="1.2.0")
        from MAR.Experiment import answer_extraction as a, heldout as h, replay, hiddenbench_access
        from MAR.Experiment.telemetry import fingerprint
        modules = [a, h, replay, hiddenbench_access]

        def public(track, text, opts):
            reason = h.format_error(track, text, dict(labels=opts), None)
            attempt = dict(call_id="check", ordinal=1, rejected=False, retry_eligible=False,
                           response_sha256=fingerprint(text))
            task = dict(benchmark=track, raw_answer=text, format_attempts=[attempt],
                        validation_inputs={"check": text})
            check, = replay.validation_history(task, dict(labels=opts), 2)
            ensure(check["current_cause"] == reason, "replay disagrees with validation")
            decision = status(reason, a.CONFLICT)
            ensure(check["current_retry_eligible"] is (decision == "malformed"), "replay eligibility")
            return decision

        def ballot(text, opts):
            label, reason = a.ballot_decision(text, opts)
            ensure(a.ballot_choice(text, opts) == label, "ballot helper disagrees")
            return label, status(reason, a.CONFLICT)

        def grade(track, text, opts, key):
            g = h.grade(dict(benchmark=track, raw_answer=text, status="success"),
                        dict(original={}, labels=opts, reference_answer=key), None, None)
            return g["predicted_answer"], g["valid_answer"], g["correct"]

        def tally(roster, entries, key):
            votes = [dict(agent_id=v, vote=l) for v, l in entries]
            return normalize_tally(hiddenbench_access.vote_counts(votes, roster, key))

    elif name == "EvoRouter":
        os.environ.update(EVOROUTER_UNIFIED_VERSION="1.2.0", EVOROUTER_INVALID_OUTPUT_RETRIES="2")
        from evorouter import benchmark_criteria as c, planning_benchmarks as p, hiddenbench as h
        from evorouter import replay_validation as rv
        modules = [c, p, h, rv]

        def public(track, text, opts):
            reason = (c.choice_decision(text, opts)[1] if track == "mmlu"
                      else p.public_format(p.MEDICAL, text, opts))
            decision = status(reason, c.CONFLICTING_CHOICE)
            source = dict(options=opts)
            ensure(rv.public_error(track, text, source) is (reason is not None), "replay decision")
            ensure(rv.public_error(track, text, source, retryable_only=True) is
                   (decision == "malformed"), "replay eligibility")
            return decision

        def ballot(text, opts):
            label, reason = h.ballot_decision(text, opts)
            ensure(h.ballot_choice(text, opts) == label, "ballot helper disagrees")
            return label, status(reason, c.CONFLICTING_CHOICE)

        def grade(track, text, opts, key):
            if track == "mmlu":
                g = c.heldout_grade(track, text, key)
                return g["parsed_prediction"], g["valid_answer"], g["success"]
            g = p.med_grade(text, dict(options=opts, label=key))
            return g["parsed_prediction"], g["valid_answer"], g["correct"]

        def tally(roster, entries, key):
            votes = [dict(agent_id=v, vote=l, vote_phase="post") for v, l in entries]
            return normalize_tally(c.grade_votes(votes, roster, len(roster), key, "post"))

    elif name == "MASRubric":
        os.environ.update(MASRUBRIC_MATCHED="1", MASRUBRIC_FORMAT_RETRIES="2")
        from scripts import pilot_scoring as s, pilot_grading as pg
        modules = [s, pg]

        def choices(track, opts):
            return list(opts) if track == "mmlu" else dict.fromkeys(opts, "option")

        def decision(reason):
            result = status(reason, "ambiguous_choice")
            ensure(s.retryable_format_error(reason) is (result == "malformed"), "retry classification")
            return result

        def public(track, text, opts):
            return decision(s.format_error(track, text, dict(choices=choices(track, opts))))

        def ballot(text, opts):
            ensure(opts == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:len(opts)], "count-based ballot requires contiguous options")
            label, reason = s.parse_ballot(text, len(opts), "stop")
            ensure(s.ballot_choice(text, len(opts), "stop") == label, "ballot helper disagrees")
            return label, decision(reason)

        def grade(track, text, opts, key):
            row = dict(choices=choices(track, opts), reference=key, subject="test", medical_task="test")
            online = s.grade_online(track, text, row)
            _, scorer = pg.evaluate(track, {"test": row}, None, {"revision": "test"})
            saved = scorer("test", text)
            fields = ("parsed", "valid_answer", "correct")
            ensure(all(saved[k] == online[k] for k in fields), "offline grade disagrees")
            return tuple(online[k] for k in fields)

        def tally(roster, entries, key):
            votes = [dict(worker=v, vote=l, phase="post") for v, l in entries]
            return normalize_tally(s.vote_outcome(votes, roster, key, "post", "ABCD"))

    elif name == "LLM-as-Scheduler":
        os.environ["LAS_OFFLINE"] = "1"
        from las_mbpp import scoring as s
        modules = [s]

        def public(track, text, opts):
            task = dict(dataset=track, options=opts, matched=True)
            reason = s.public_check(task, text)[1]
            stage = s.stage_check(task, text, "debate")
            ensure(stage["output_format_error"] == reason and
                   stage["passed_all"] is (reason is None), "debate stage disagrees")
            return status(reason, s.CHOICE_CONFLICT)

        def ballot(text, opts):
            label, conflict = s.ballot_result(text, opts)
            ensure(s.ballot(text, opts) == label, "ballot helper disagrees")
            return label, "conflict" if conflict else "malformed" if label is None else "accepted"

        def grade(track, text, opts, key):
            task = dict(dataset=track, options=opts, matched=True, private=dict(label=key))
            g = s.grade(task, text)
            return g["parsed_prediction"], g["valid_answer"], g["correct"]

        def tally(roster, entries, key):
            votes = [dict(agent=v, label=l) for v, l in entries]
            return normalize_tally(s.tally(roster, votes, key))
    else:
        raise ValueError(name)

    for module in modules:
        ensure(Path(module.__file__).resolve().is_relative_to(root), f"Imported outside checkout: {module}")
    return SimpleNamespace(public=public, ballot=ballot, grade=grade, tally=tally, modules=modules)
