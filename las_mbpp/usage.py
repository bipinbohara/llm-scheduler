"""Reconcile one physical send before coverage, aggregation or pricing."""


def _component(raw, *aliases):
    values = [raw[k] for k in aliases if raw.get(k) is not None]
    if not values:
        return None, False
    if any(type(v) is not int or v < 0 or v != values[0] for v in values):
        return None, True
    return values[0], False


def reconcile_usage(raw):
    """Keep independent measurements and quarantine contradictory totals."""
    raw = raw if isinstance(raw, dict) else {}
    inputs, bad_input = _component(raw, "prompt_tokens", "input_tokens")
    outputs, bad_output = _component(raw, "completion_tokens", "output_tokens")
    # Older call records may only have the normalized provider_usage fallback.
    prior_conflict = raw.get("usage_source") == "conflict"
    reported = raw.get("reported_total_tokens") if prior_conflict else raw.get("total_tokens")
    computed = inputs + outputs if inputs is not None and outputs is not None else None
    difference = None
    conflict = bad_input or bad_output or prior_conflict
    if reported is not None:
        if type(reported) is not int or reported < 0:
            conflict = True
        elif computed is not None:
            difference = reported - computed
            conflict |= difference != 0
        elif any(value is not None and value > reported for value in (inputs, outputs)):
            conflict = True

    if conflict:
        total, source = None, "conflict"
    elif reported is None and computed is not None:
        total, source = computed, "derived"
    else:
        total = reported
        source = "missing" if (inputs, outputs, reported) == (None, None, None) else "provider"
    return dict(input_tokens=inputs, raw_output_tokens=outputs, raw_total_tokens=total,
                usage_source=source, usage_complete=computed is not None and not conflict,
                reported_total_tokens=reported if type(reported) is int else None,
                computed_total_tokens=computed, total_tokens_difference=difference)


def reported_usage(counts):
    """Native call schema, including enough evidence to preserve a conflict on replay."""
    row = reconcile_usage(counts)
    usage = dict(input_tokens=row["input_tokens"], output_tokens=row["raw_output_tokens"],
                 total_tokens=row["raw_total_tokens"])
    if row["usage_source"] == "conflict":
        usage.update(usage_source="conflict", reported_total_tokens=row["reported_total_tokens"],
                     computed_total_tokens=row["computed_total_tokens"],
                     total_tokens_difference=row["total_tokens_difference"])
    return {k: v for k, v in usage.items() if v is not None}
