"""Durable JSON Lines records and conservative tail recovery."""

from __future__ import annotations

import json
import os
from pathlib import Path
from uuid import uuid4
from weakref import WeakSet


_WRITER_LOCKS = WeakSet()


def _close_inherited_locks():
    # Grading forks children that can outlive an interrupted experiment process.
    for stream in list(_WRITER_LOCKS):
        stream.close()
    _WRITER_LOCKS.clear()


os.register_at_fork(after_in_child=_close_inherited_locks)


def open_writer_lock(path):
    stream = path.open("a")
    _WRITER_LOCKS.add(stream)
    return stream


def json_line(record):
    return (json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def append(path: Path, record):
    with path.open("ab") as stream:
        stream.write(json_line(record))
        stream.flush()
        os.fsync(stream.fileno())


def recover(path: Path, *, repair=False, keep=True):
    """Read newline-terminated JSON objects. Reject corrupt interior rows."""
    if not path.exists():
        return [], 0
    rows = []
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        while True:
            offset = stream.tell()
            if offset >= size:
                return rows, 0
            line = stream.readline(size - offset)
            if not line:
                return rows, 0
            try:
                row = json.loads(line)
                if not line.endswith(b"\n") or not isinstance(row, dict):
                    raise ValueError("incomplete journal row")
            except (UnicodeDecodeError, ValueError) as exc:
                if stream.tell() < size:
                    raise ValueError(f"Interior JSONL corruption in {path} at byte {offset}") from exc
                if repair:
                    backup = path.with_name(f"{path.name}.tail-{uuid4().hex}.bak")
                    with backup.open("xb") as saved:
                        saved.write(line)
                        saved.flush()
                        os.fsync(saved.fileno())
                    sync_directory(path.parent)
                    with path.open("r+b") as journal:
                        journal.truncate(offset)
                        os.fsync(journal.fileno())
                return rows, len(line)
            if keep:
                rows.append(row)


def uncertain(row):
    # Older journals did not distinguish connection setup from lost replies.
    return row.get("delivery_unknown", row.get("error_class") in ("interrupted", "transport_error", "timeout")
                   and not row.get("status_code"))


def delivery_events(rows):
    """Join append-only operator receipts to ambiguous attempts, never to ordinary failures."""
    outstanding = {}
    for row in rows:
        event = row["event"]
        if event == "work_reserved":
            if row["work_id"] in outstanding:
                raise ValueError("Duplicate reservation")
            outstanding[row["work_id"]] = row
        elif event == "http_result":
            reserved = outstanding.pop(row["work_id"], None)
            if (not reserved or reserved["event"] != "work_reserved"
                    or any(row[k] != v for k, v in reserved.items()
                           if k not in ("event", "event_index", "timestamp", "span_id"))):
                raise ValueError("Unmatched transport result")
            if uncertain(row):
                outstanding[row["work_id"]] = row
                continue
        elif event == "work_reconciled":
            original = outstanding.pop(row["work_id"], None)
            if (not original or row["decision"] != "not_executed" or not row["evidence_sha256"]
                    or any(original[k] != row[k] for k in ("run_id", "task_attempt", "call_id", "wire_sha256"))):
                raise ValueError("Unmatched dispatch reconciliation")
            if original["event"] == "work_reserved":
                original = dict(original, event="http_result", error_class="interrupted",
                                status="error", send_seconds=None, raw_usage={})
            row = dict(original, delivery_unknown=False, retryable=True, reconciled=True,
                       evidence_sha256=row["evidence_sha256"])
        yield row
    for row in outstanding.values():
        if row["event"] == "http_result":
            yield dict(row, delivery_unknown=True, retryable=False)


def confirm_not_executed(path, receipt, digest, timestamp):
    """Record external evidence under the campaign lock. This never dispatches a request."""
    if (receipt.get("decision") != "not_executed" or not isinstance(receipt.get("evidence"), str)
            or not receipt["evidence"].strip()):
        raise ValueError("Require documented server confirmation of non-execution")
    pending = None
    with path.open("rb") as stream:
        if stream.seek(0, os.SEEK_END):
            stream.seek(-1, os.SEEK_END)
            if stream.read(1) != b"\n":
                raise ValueError("Torn event journal. Recover the tail before reconciliation")
            stream.seek(0)
        for row in delivery_events(json.loads(line) for line in stream):
            if row.get("work_id") != receipt["work_id"]:
                continue
            if row["event"] == "work_reserved":
                pending = row
            elif row["event"] == "http_result" and not uncertain(row):
                pending = None
    if not pending or any(receipt[k] != pending[k] for k in ("run_id", "call_id", "wire_sha256")):
        raise ValueError("No matching unresolved dispatch")
    fields = {k: pending[k] for k in ("run_id", "task_id", "split", "task_attempt", "evaluation_index",
                                      "work_id", "call_id", "wire_sha256")}
    append(path, dict(**fields, event="work_reconciled", decision="not_executed",
                      timestamp=timestamp, evidence_sha256=digest))


def interrupted_calls(path, committed):
    """Index previous attempts, preserving reservations that might still be running."""
    previous, calls, pending, work, seen = {}, {}, {}, {}, set()
    with path.open("rb") as stream:
        for row in delivery_events(json.loads(line) for line in stream):
            key = (row["split"], row["task_id"])
            if key in committed:
                continue
            event = row["event"]
            if event == "task_started":
                previous[key] = row["task_attempt"]
            if event in ("llm_call_started", "llm_call"):
                call = row["call"]
                calls[call["call_id"]] = call
            if event == "work_reserved":
                if row["work_id"] in seen:
                    raise ValueError("Duplicate reservation")
                seen.add(row["work_id"])
                pending[row["work_id"]] = row["call_id"]
            if event == "http_result":
                if uncertain(row):
                    continue
                if pending.pop(row["work_id"], None) != row["call_id"]:
                    raise ValueError("Unknown work result")
                row.pop("protected_response", None)
                work.setdefault(row["call_id"], []).append(row)
    if pending:
        raise ValueError(f"Unresolved dispatch, reconcile before resume: {list(pending)}")
    for cid, call in calls.items():
        sends = work.get(cid, [])
        if [s["ordinal"] for s in sends] != list(range(1, len(sends)+1)) or len(sends) > 3:
            raise ValueError("Invalid transport lineage")
        # Never reset the budget when the event log has lost an attempt retained by the call.
        saved = call.get("prior_work", []) + [a["attributes"] for a in call["http_attempts"]]
        # A crash immediately after reserving can precede creation of the HTTP span.
        reserved_only = sends and sends[-1].get("reconciled") and sends[-1]["send_seconds"] is None
        recorded = sends[:-1] if reserved_only and len(saved) < len(sends) else sends
        if "finished_utc" in call and [w["work_id"] for w in saved] != [w["work_id"] for w in recorded]:
            raise ValueError("Interrupted call differs from its physical work")
        for i, send in enumerate(sends):
            if (send["predecessor"] != (sends[i - 1]["work_id"] if i else None)
                    or send["wire_sha256"] != sends[0]["wire_sha256"]
                    or i and not sends[i - 1]["retryable"]):
                raise ValueError("Broken retry chain")
        if call.get("failure_category") == "model_binding":
            raise ValueError("Cannot resume an identity failure")
        if "response" in call:
            continue
        if sends and (not sends[-1]["retryable"] or len(sends) == 3 and not sends[-1].get("reconciled")):
            raise ValueError(f"Unresolved or exhausted operation {cid}, cannot resend")
        call["prior_work"] = sends
    return previous, calls
