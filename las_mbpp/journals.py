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


def interrupted_calls(path, committed):
    """Index previous attempts, preserving reservations that might still be running."""
    previous, calls, pending, work, seen = {}, {}, {}, {}, set()
    with path.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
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
        if call.get("failure_category") == "model_binding":
            raise ValueError("Cannot resume an identity failure")
        if "response" in call:
            continue
        if sends and (not sends[-1]["retryable"] or len(sends) == 3):
            raise ValueError(f"Unresolved or exhausted operation {cid}, cannot resend")
        call["prior_work"] = sends
    return previous, calls
