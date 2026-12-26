"""Frozen local comparison policy. No model loading or network access."""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from las_mbpp import choice_policy, math_code_policy
from las_mbpp.benchmarks import PLUS_NAMES, dataset_name
from las_mbpp.local_models import LOCAL_MODELS, BindingError, distinct_workers, unique_object

CONTRACT = "bbdb229ade24c481bd10a1fe49f83f913e628144865d5ab8ad689a6d611f4181"
PROTOCOL = "las-text-only-v1.2-three-v1"
POOL = tuple(LOCAL_MODELS)
CONDITIONS = ("original", "full-heterogeneous", *(f"homogeneous-{i}" for i in range(6)))
WORKER, SCHEDULER = POOL[1], POOL[4]
VARIANTS = {"trained": "trained-las-text-only", "untrained": "untrained-las-text-only"}
GATE_REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"


def gate_profile(variant, seed, gate_seed=None):
    """The comparison block and the random head initialization are distinct controls."""
    if variant not in VARIANTS:
        raise ValueError("Unknown LAS variant")
    if variant == "trained":
        if gate_seed is not None:
            raise ValueError("--gate-seed requires --variant untrained")
        return dict(method_variant=VARIANTS[variant])
    gate_seed = seed if gate_seed is None else gate_seed
    if type(gate_seed) is not int or not 0 <= gate_seed < 2**63:
        raise ValueError("Expected a nonnegative 63-bit gate seed")
    return dict(method_variant=VARIANTS[variant], gate_seed=gate_seed, gate_revision=GATE_REVISION)


def check_campaign(campaign):
    """Keep a single gate and cohort across dispatch, replay and offline aggregation."""
    if "method_variant" not in campaign:  # Historical trained manifests stored it only on cells.
        if any(c.get("method_variant") == VARIANTS["untrained"] for c in campaign["cells"]):
            raise ValueError("Missing campaign variant")
        return
    identity = campaign["checkpoint"]
    if campaign["method_variant"] == VARIANTS["untrained"]:
        if (identity.get("condition") != "untrained_gate" or identity.get("seed") != campaign["gate_seed"]
                or identity.get("base_revision") != GATE_REVISION or campaign["gate_revision"] != GATE_REVISION):
            raise ValueError("Untrained campaign gate differs")
        fingerprint = identity["state_sha256"]
    elif campaign["method_variant"] == VARIANTS["trained"] and identity.get("condition") == "trained_gate":
        fingerprint = identity["sha256"]
    else:
        raise ValueError("Campaign variant differs from gate")
    fields = ("cohort", "method_variant", "seed", "gate_seed", "gate_revision", "operating_point")
    for cell in campaign["cells"]:
        if cell.get("gate_sha256") != fingerprint or any(cell.get(k) != campaign.get(k) for k in fields):
            raise ValueError("Mixed campaign gates, variants or cohorts")


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def frozen(directory):
    def read(name, expected):
        raw = (Path(directory) / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Changed frozen file {name}")
        return json.loads(raw, object_pairs_hook=unique_object)

    contract = read("contract.json", CONTRACT)
    pilot = read("pilot-selection.json", contract["pilot_file_sha256"])
    study = read("study-selection.json", contract["file_sha256"])
    if (
        tuple(c["id"] for c in contract["conditions"]) != CONDITIONS
        or tuple(c["served_model"] for c in contract["conditions"][2:]) != POOL
        or digest(study) != contract["ordered_selection_sha256"]
        or pilot.keys() != study.keys()
        or study.keys() != contract["tracks"].keys()
    ):
        raise ValueError("Contract mismatch")
    for track, rule in contract["tracks"].items():
        a, b = pilot[track], study[track]
        kind = int if rule["id_type"] == "integer" else str
        if (
            any(type(k) is not kind for k in a + b)
            or len(a) != 2
            or len(b) != rule["count"]
            or len(set(a + b)) != len(a + b)
            or digest(b) != rule["ids_sha256"]
        ):
            raise ValueError(f"Invalid selection for {track}")
    for ids in (pilot, study):
        if ids["hiddenbench-hidden"] != ids["hiddenbench-full"]:
            raise ValueError("Unpaired HiddenBench profiles")
    return contract, {"pilot": pilot, "study": study}


def placement(native, condition):
    if condition not in CONDITIONS or not set(native.values()) <= set(POOL):
        raise ValueError("Unknown placement or worker")
    if condition == "original":
        return dict(native)
    if condition.startswith("homogeneous-"):
        return dict.fromkeys(native, POOL[CONDITIONS.index(condition) - 2])
    return distinct_workers(native, LOCAL_MODELS)


def deployments(registry):
    """Resolve aliases once. All further binding uses the exact served name."""
    canonical, manifest = {}, {}
    for alias, spec in registry.items():
        if (
            spec.mode != "local"
            or spec.served not in POOL
            or spec.served in canonical
            or alias.casefold() in {name.casefold() for name in POOL}
            and alias.casefold() != spec.served.casefold()
        ):
            raise BindingError("Nonlocal, ambiguous or unexpected served identity")
        canonical[spec.served] = spec
        fingerprint = digest([spec.endpoint(), spec.served, spec.metadata])
        manifest[spec.served] = dict(alias=alias, deployment_id=fingerprint, **spec.metadata)
        spec.key()
    if set(canonical) != set(POOL):
        raise BindingError("All six local deployments are required")
    return canonical, manifest


def observation(row):
    facts = row.get("facts", [])
    owners = [digest(facts if row["dataset"] == "hiddenbench-full" else [fact]) for fact in facts]
    return digest(
        [
            row["description"],
            list(row.get("options", {}).items()),
            owners,
            row.get("function_name"),
            row.get("agents"),
            row["release_hash"],
        ]
    )


def projected_hash(rows):
    return digest(
        [
            [
                r["source_id"],
                r["task_id"],
                r["split"],
                observation(r),
                digest(json.dumps(r["private"], sort_keys=True)),
            ]
            for r in rows
        ]
    )


def bind_tasks(args, rows):
    profile = args.matched
    track, cohort = profile["track"], profile["cohort"]
    ids = profile["ids"]
    if (
        args.dataset != dataset_name(track)
        or args.splits != "test"
        or args.limit_per_split != 0
        or args.balanced_mmlu
        or digest(ids) != digest([row["source_id"] for row in rows])
        or any(
            row["split"] != "test" or row["dataset"] != args.dataset or row["task_id"] != row["source_id"]
            for row in rows
        )
    ):
        raise ValueError("Post-loader identity or order drift")
    rule = profile["rule"]
    if cohort == "study":
        if track == "mmlu":
            counts = Counter(row["private"]["subject"] for row in rows)
            if len(counts) != 57 or set(counts.values()) != {25}:
                raise ValueError("Unbalanced MMLU")
        if "strata" in rule:
            fields = rule.get("stratum_fields")
            strata = Counter(
                "|".join(str(row["private"][k]) for k in fields) if fields else row["difficulty"] for row in rows
            )
            if strata != rule["strata"]:
                raise ValueError("Stratum drift")
        if "prompts_sha256" in rule:
            prompts = [digest(" ".join(("Question: " + r["description"]).casefold().split())) for r in rows]
            if digest(prompts) != rule["prompts_sha256"]:
                raise ValueError("Public prompt drift")
    expected = json.loads(Path(__file__).with_name("projections.json").read_text())[cohort][track]
    if projected_hash(rows) != expected:
        raise ValueError("Release, question, observation or reference drift")
    for row in rows:
        if args.dataset in choice_policy.TRACKS:
            labels = choice_policy.allowed(row["options"])
            key = row["private"]["label"] if args.dataset in choice_policy.ANSWERS else row["private"]
            if key not in labels:
                raise ValueError("Invalid choice reference")
        roster = row.get("agents", list("ABC"))
        row.update(
            matched=True,
            observation_sha256=observation(row),
            debate_models=placement(dict.fromkeys(roster, args.model), profile["condition"]),
        )
    return rows


def profile(contract, cohort, track, ids, condition, seed, operating_point, *, variant="trained", gate_seed=None):
    rule = contract["tracks"][track]
    return dict(
        protocol=PROTOCOL,
        choice_policy=choice_policy.POLICY if dataset_name(track) in choice_policy.TRACKS else None,
        **({"math_code_policy": math_code_policy.VERSION} if dataset_name(track) in math_code_policy.TRACKS else {}),
        project="LLM-as-Scheduler",
        **gate_profile(variant, seed, gate_seed),
        gate_application="code/public-format-signal"
        if dataset_name(track) in PLUS_NAMES
        else "non-code transfer unverified",
        track=track,
        condition=condition,
        cohort=cohort,
        rule=rule,
        ids=ids,
        selection_sha256=digest(ids),
        contract_sha256=CONTRACT,
        sensitivity_exclusions=contract["acceptance"]["exposure_sensitivity_exclusions"].get(track, []),
        supplied_subset_seed=contract["supplied_subset_seed"],
        reference_selection_seed=contract["reference_selection_seed"],
        seed=seed,
        order_seed=None,
        order="frozen",
        generation_seed_policy="provider-managed",
        routing_seed_policy="deterministic eval, native history",
        operating_point=operating_point,
        attempts=3,
        format_retries=2,
        sdk_retries=0,
        controller_scope="fixed LAS, primary worker A revises",
        tools="text-only-v1",
        concurrency=1,
        warmup="identity and long-prompt probes",
        read_timeout_s=300,
        native_worker=WORKER,
        scheduler=SCHEDULER,
        pool=list(POOL),
        temperatures={"worker": 0.7, "vote": 1, "scheduler": 0},
        gate_model="distilbert-base-uncased",
        gate_window=512,
        gate_threshold=0.803,
        gate_training_overlap="unknown",
        reference_clients={
            "masrouter_read_s": 300 if track == "masbench-scheduling" else 120,
            "evorouter_deadline_s": 300,
            "evorouter_grace_s": 30,
        },
        answer_deadline_s=300,
        transport_grace_s=0,
        deadline_origin="per generation send",
        latency_comparable=False,
        cost_comparable=False,
    )


def check_child(args):
    p = args.matched
    untrained = p.get("method_variant") == VARIANTS["untrained"]
    if untrained and (p.get("gate_revision") != GATE_REVISION or p.get("gate_seed") != args.gate_seed):
        raise ValueError("Untrained gate initialization differs from plan")
    flags = (
        args.gate_model_name,
        args.gate_max_length,
        args.gate_threshold,
        args.weight_distillbert,
        args.weight_local_agreement,
        args.weight_adhere,
        args.weight_history,
    )
    if (
        flags != ("distilbert-base-uncased", 512, 0.803, 0.85, 0.07, 0.06, 0.02)
        or args.untrained_gate != untrained
        or not untrained and (args.gate_seed != 0 or "gate_seed" in p)
        or args.model_assignment is not None
        or args.probe
        or args.task_concurrency != 1
        or args.model != WORKER
        or args.las_model != SCHEDULER
        or (args.llm_api, args.las_llm_api) != ("local", "local")
        or (args.temperature, args.las_temperature) != (0.7, 0)
        or args.max_tokens is not None
        or args.las_max_tokens is not None
        or args.format_retries != 2
        or args.limit_per_split != 0
        or args.splits != "test"
        or args.balanced_mmlu
        or args.dataset != dataset_name(p["track"])
        or digest(json.loads(args.task_ids)) != p["selection_sha256"]
        or args.dataset == "math500"
        and args.math_grader != "prm800k"
        or args.dataset.startswith("hiddenbench")
        and args.vote_mode != "strict"
    ):
        raise ValueError("Incompatible matched child configuration")
    if not args.grade_only and (
        args.dataset in choice_policy.TRACKS and p.get("choice_policy", choice_policy.POLICY) != choice_policy.POLICY
        or args.dataset in math_code_policy.TRACKS
        and p.get("math_code_policy", math_code_policy.VERSION) != math_code_policy.VERSION
        or os.getenv("LAS_WORKER_ATTEMPTS", "3") != "3"
        or float(os.getenv("LAS_WORKER_TIMEOUT", "300")) != 300
        or os.getenv("LAS_WORKER_MODE", "local") != "local"
    ):
        raise ValueError("Incompatible local retry, deployment or timeout policy")
