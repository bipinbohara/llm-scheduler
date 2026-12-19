"""Populate the official cache used directly by the experiment runners."""

import argparse
import subprocess
from pathlib import Path
from urllib.request import urlopen

from datasets import load_dataset

from las_mbpp.benchmarks import (
    DATASETS, MBPP_RELEASE_URL, dataset_name, load_tasks, read_mbpp_release,
)
from las_mbpp.run_artifacts import atomic_write


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", type=dataset_name, choices=(*DATASETS, "prm800k"))
    parser.add_argument("--mbpp-json", type=Path, help="Download a pinned upstream sanitized JSON file for offline use.")
    args = parser.parse_args()
    if args.mbpp_json and "mbpp" not in args.datasets:
        parser.error("--mbpp-json applies to mbpp only.")
    failures = []
    for name in dict.fromkeys(args.datasets):
        try:
            prepare(name, args.mbpp_json)
        except (OSError, ValueError, RuntimeError, ImportError, subprocess.SubprocessError) as exc:
            failures.append(f"{name} ({type(exc).__name__}) {exc}")
    if failures:
        parser.error("Could not prepare " + "\n".join(failures))


def prepare(name, mbpp_json):
    if name == "mbpp":
        try:
            if mbpp_json:
                if not mbpp_json.exists():
                    def download(path):
                        with urlopen(MBPP_RELEASE_URL, timeout=30) as response:
                            path.write_bytes(response.read())
                        read_mbpp_release(path)

                    atomic_write(mbpp_json, download)
                dataset = read_mbpp_release(mbpp_json)
                print(f"Set MBPP_SANITIZED_JSON={mbpp_json.resolve()} for the runners.")
            else:
                dataset = load_dataset("google-research-datasets/mbpp", "sanitized")
        except (OSError, ValueError, ConnectionError) as exc:
            raise RuntimeError("Check Hub access or use --mbpp-json PATH for the official Google Research copy.") from exc
        print("MBPP splits:", ", ".join(f"{split} ({len(rows)})" for split, rows in dataset.items()))
        return
    if name == "prm800k":
        from las_mbpp.releases import release

        print("Verified PRM800K grader at", release(name)[0])
        return
    tasks = load_tasks(name, "test", limit=None, task_ids=None, native_loader=None)
    print(f"{name}: {len(tasks)} official test problems verified.")


if __name__ == "__main__":
    main()
