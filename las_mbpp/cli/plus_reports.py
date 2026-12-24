"""Backfill paired EvalPlus reports from finished runs without inference or grading."""

import argparse
import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

from las_mbpp import journals
from las_mbpp.benchmarks import PLUS_NAMES
from las_mbpp.releases import sha256
from las_mbpp.run_artifacts import RunArtifacts


def rebuild(directory):
    config = json.loads((directory / "run_config.json").read_text())
    settings, items = config["settings"], config["selected_items"]
    stem = config["result_stem"]
    if settings["dataset"] not in PLUS_NAMES or not stem or Path(stem).name != stem:
        raise ValueError("Expected a saved MBPP+ or HumanEval+ run")
    run = RunArtifacts(SimpleNamespace(
        dataset=settings["dataset"], resume=config["run_id"], result_file=directory / f"{stem}.json",
        output_dir=directory, run_name=None, heartbeat_seconds=0, export_every=1, excel=False, overwrite=False,
    ))
    run.settings, run.items = settings, items
    with run.file("lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if settings.get("matched") and "release_hash" not in settings:
            # Older matched runs kept the native release only in the run summary.
            metadata = json.loads(run.file("summary.json").read_text())["metadata"]
            if metadata["run_id"] != run.run_id or metadata["settings"] != settings:
                raise ValueError("Foreign release metadata")
            run.dataset_release_hashes = metadata["dataset_release_hashes"]
        selected = {(item["split"], item["task_id"]): item for item in items}
        source = run.journal_paths["tasks"]
        records, tail = journals.recover(source)
        if tail or not items or len(records) != len(items) or len(selected) != len(items):
            raise ValueError("Expected a complete, unique selection and sealed journal")
        for record in records:
            key = run.validate_record(record, selected)
            if not record.get("artifact_hash"):
                raise ValueError("Missing submission digest")
            run.records[key] = record
        digest = sha256(source)
        pending = {k for k, r in run.records.items() if r["grade"].get("evaluation_status") == "pending"}
        grades = run.saved_grades(pending, digest)
        if grades.keys() != pending:
            raise ValueError("Incomplete grades. Resume grading before exporting.")
        run.write_plus_reports(settings, items, digest, grades=grades)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+", help="Run directories containing run_config.json")
    for path in parser.parse_args().runs:
        rebuild(path)
        print(f"Wrote base and augmented reports in {path}")


if __name__ == "__main__":
    main()
