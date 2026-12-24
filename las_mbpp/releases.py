"""Pinned sources shared by dataset preparation and inference."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from las_mbpp.journals import sync_directory

MMLU = "c30699e8356da336a370243923dbaf21066bb9fe"
GSM = "3101c7d5072418e28b9008a6636bde82a006892c"
MATH = "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"
PRM = "7ecc794703b2877f63226f2477a49b34f9b25163"
MAS = "c0301a650db95958924bb080192c09fef39389a5"
MEETING = "ca76db336072ff8931db43bc1ca8d381038cf073"
MED = "7e7c465a68eb2b866926bfa59c8c9d17a8daba65"
HIDDEN = "3be6ca16973e4fb751ffc0dfb7eb11f2d28335d1"
TRAVEL = "98f73a461676cec96ee24eaf28476e6a0e5bf91e"
CSV = "6b5c204f8afec19c2283cec9ad8f6616748a9c92"
SPACE = "330485fd2bcaf0385ba961428f8a8f9272ef4418"
HF = "https://huggingface.co/datasets"
RAW = "https://raw.githubusercontent.com"

# Relative name, source and raw byte digest. Never trust a mutable cache marker alone.
FILES = {
    "mmlu": {
        "test.parquet": (f"{HF}/cais/mmlu/resolve/{MMLU}/all/test-00000-of-00001.parquet",
                         "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7"),
    },
    "gsm8k": {
        "test.jsonl": (f"{RAW}/openai/grade-school-math/{GSM}/grade_school_math/data/test.jsonl",
                       "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"),
    },
    "math500": {
        "test.jsonl": (f"{HF}/HuggingFaceH4/MATH-500/resolve/{MATH}/test.jsonl",
                       "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"),
    },
    "prm800k": {
        "grader.py": (f"{RAW}/openai/prm800k/{PRM}/prm800k/grading/grader.py",
                      "9e8bbb6f504ee0d8068e1eca031d78174f1c925cfec391996fdf45c21bb016a9"),
        "math_normalize.py": (f"{RAW}/openai/prm800k/{PRM}/prm800k/grading/math_normalize.py",
                              "13998bf8c35bdc8a76868c84e1704a78567e2552557fda69027cc186568d3a4d"),
    },
    "natural-plan-calendar": {
        "calendar.json": (f"{RAW}/google-deepmind/natural-plan/{MEETING}/data/calendar_scheduling.json",
                          "3f34ff275b22202e16f750560f39805860378ba30f4e15cd80cf37986bcd484d"),
    },
    "natural-plan-trip": {
        "trip.json": (f"{RAW}/google-deepmind/natural-plan/{MEETING}/data/trip_planning.json",
                      "15c4755daec9433115f3a9f0dfdca5edafd4a10a7f51b742315eee65c6281e08"),
    },
    "natural-plan-meeting": {
        "meeting.json": (f"{RAW}/google-deepmind/natural-plan/{MEETING}/data/meeting_planning.json",
                         "cabd5537667e97d15faf0c3f0187b8eefc720abf0e03fedf8e52dd01c596d53a"),
    },
    "medxpertqa-text": {
        "test.jsonl": (f"{HF}/TsinghuaC3I/MedXpertQA/resolve/{MED}/Text/test.jsonl",
                       "07ea977f7e326909b51c883b65f6ad7f399fc6db07408ef3630f4e3048ec71b2"),
        "dev.jsonl": (f"{HF}/TsinghuaC3I/MedXpertQA/resolve/{MED}/Text/dev.jsonl",
                      "1030a180a00ea2762ce9ac2a4fa4d5db4543b7e4aa25b0fdd2ec44149e2242fa"),
    },
    "hiddenbench": {
        "benchmark.json": (f"{RAW}/Yassellee/HiddenBench_ICML/{HIDDEN}/data/benchmark.json",
                           "2815afffca4e470d1dfbc81e625160447df1109ce371968181c9e1e6b90443a3"),
    },
    "mbpp-plus": {
        "test.gz": ("https://github.com/evalplus/mbppplus_release/releases/download/v0.2.0/MbppPlus.jsonl.gz",
                    "af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63"),
    },
    "humaneval-plus": {
        "test.gz": ("https://github.com/evalplus/humanevalplus_release/releases/download/v0.1.10/HumanEvalPlus.jsonl.gz",
                    "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101"),
    },
    "masbench-reasoning": {
        "reasoning.json": (f"{RAW}/BUPT-GAMMA/MASBench/{MAS}/Reasoning/reasoning.json",
                           "ce65640b566e70098c540b9c814768c9ff5d8544a4cb25162a3872ac9c3bb331"),
    },
    "travelplanner-sole": {
        "test.csv": (f"{HF}/osunlp/TravelPlanner/resolve/{CSV}/test.csv",
                     "841ad5d3d447b673ca208c2c620c9c1600267ca43c1aff135ffa1d92f1da06ea"),
    },
}

TRAVEL_FILES = {
    "evaluation/commonsense_constraint.py": "13cfda27b03d3c638a3a597a8a5f9cbb21ab49fe482745f13db435c9b0c88a6d",
    "evaluation/hard_constraint.py": "18ffc300e9b61b87bcaf27fd54c5aa09c1319a4f403f308b53df3b696e5185b5",
    "utils/func.py": "7f3f0ff0558fae1a2d1ad714d9d6503048ca1d4bc1c9e1dcada18f73b02dbf3c",
    "tools/flights/apis.py": "33cffd6273c3936dcdc9e872558da50417810ea77d461536bba75ebdaa9e1180",
    "tools/restaurants/apis.py": "31e1fc907860512fad9bb6ab41487089da87854390f8a988880d509089d078b3",
    "tools/attractions/apis.py": "d4b1c0d5341728de28372fdacd89ff3356cf02e427b1d18cb3bd5ba58bf1698a",
    "tools/accommodations/apis.py": "8f3d4c28e569c5cb227acf4a256cf02c0298c125035fcdfc0cd1242386466f86",
    "tools/googleDistanceMatrix/apis.py": "66db2399128fa4f20c04c5977c6104cd23c8964d10b2a16faf1cc4b60acc7820",
    "database/test_ref_info.jsonl": "3f9e1c6b41be66831835778dd16d52a6bbde8fd1bf893a1b60f3a72712938d01",
}
DATABASE = {
    "accommodations/clean_accommodations_2022.csv": "7e70cc8cb573e824267be47153a3cf7934c839f01c955fb523d18be405921d86",
    "attractions/attractions.csv": "8007fa851ba5b3adb205fbd298169c95116b297cef7ccd21dbea26ecce2605d8",
    "background/citySet_with_states.txt": "a3d18b5c692857cd561cbb4ad8d221ac3eb6c47af7c787a3489e3ffa184ca4d6",
    "flights/clean_Flights_2022.csv": "8dafdb0e3f8b79ce599a1e612a772865295bc226b46e5fb278368f7255b11cee",
    "googleDistanceMatrix/distance.csv": "44726ca74a335fd2d4824fc748f8832813550bfead37376fd51d6521a93a8b3b",
    "restaurants/clean_restaurant_2022.csv": "a38ef00a3398b1ef78306a9b1851c491723d27899c6a1d4a3d6fe042929c0f26",
}
FILES["travelplanner-sole"].update({
    name: (f"{RAW}/OSU-NLP-Group/TravelPlanner/{TRAVEL}/{name}", digest)
    for name, digest in TRAVEL_FILES.items()
})
FILES["travelplanner-sole"].update({
    f"database/{name}": (f"https://huggingface.co/spaces/osunlp/TravelPlannerLeaderboard/resolve/{SPACE}/database/{name}", digest)
    for name, digest in DATABASE.items()
})


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage_database(source, target):
    for name in DATABASE:
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            root = source / "database" if (source / "database").is_dir() else source
            shutil.copyfile(root / name, dest)
        else:
            with zipfile.ZipFile(source) as archive:
                entries = [entry for entry in archive.infolist() if entry.filename in {name, "database/" + name}
                           or entry.filename.endswith("/database/" + name)]
                if len(entries) != 1:
                    raise ValueError(f"Expected one database/{name} in ZIP")
                with archive.open(entries[0]) as stream, dest.open("wb") as out:
                    shutil.copyfileobj(stream, out)


def fetch(dataset, directory):
    if dataset == "masbench-scheduling":
        source = "Scheduling/meeting/minutes_10/5days"
        if local := os.getenv("MASBENCH_SOURCE"):
            for path in (Path(local) / source).glob("*/*/*"):
                if path.name == "task_plans" or path.name.endswith("_final_schedule.json"):
                    dest = directory / "calendars" / path.relative_to(Path(local) / source)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, dest)
        else:
            with TemporaryDirectory(dir=directory) as tmp:
                subprocess.run(["git", "init", "-q", tmp], check=True)
                subprocess.run(["git", "-C", tmp, "fetch", "--depth=1", "https://github.com/BUPT-GAMMA/MASBench.git",
                                MAS], check=True, timeout=300)
                subprocess.run(["git", "-C", tmp, "checkout", "FETCH_HEAD", "--",
                                f":(glob){source}/*/*/task_plans",
                                f":(glob){source}/*/*/Member*_final_schedule.json"], check=True)
                (Path(tmp) / source).rename(directory / "calendars")
        return
    if dataset == "travelplanner-sole" and os.getenv("TRAVELPLANNER_DATABASE"):
        stage_database(Path(os.environ["TRAVELPLANNER_DATABASE"]), directory / "database")
    overrides = {("mmlu", "test.parquet"): "MMLU_TEST", ("travelplanner-sole", "test.csv"): "TRAVELPLANNER_TEST_CSV"}
    for name, (url, _) in FILES[dataset].items():
        path = directory / name
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        if local := os.getenv(overrides.get((dataset, name), "")):
            shutil.copyfile(local, path)
        else:
            with urlopen(url, timeout=180) as response, path.open("wb") as dest:
                shutil.copyfileobj(response, dest)


def verify(dataset, directory):
    if dataset == "masbench-scheduling":
        root = directory / "calendars"
        files = {str(path.relative_to(root)): sha256(path) for path in root.glob("*/*/*")
                 if path.name == "task_plans" or path.name.endswith("_final_schedule.json")}
        digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        if digest != "9739a2a167aeb7dd3ae3a52fe4d51ba660cd96224929aea9e70354cb0a9bebe5":
            raise ValueError("Unexpected MASBench calendars")
        return {"revision": MAS, "sha256": digest}
    for name, (_, expected) in FILES[dataset].items():
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()) or sha256(path) != expected:
            raise ValueError(f"Unexpected {dataset} release bytes for {name}")
    return FILES[dataset]


def release(dataset):
    """Verify immutable source bytes before projecting directly from them, without derived data copies."""
    name = "hiddenbench" if dataset.startswith("hiddenbench-") else dataset
    if name not in FILES and name != "masbench-scheduling":
        raise ValueError("Unknown benchmark release")
    cache = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
    root = Path(os.getenv("BENCHMARK_DATA_ROOT", cache / "las_mbpp")).resolve()
    dest = root / name
    if os.getenv("LAS_OFFLINE") == "1":
        marker = json.dumps(verify(name, dest), sort_keys=True)
        if (dest / ".prepared").read_text() != marker:
            raise ValueError(f"Unrecognized release directory {dest}")
        return dest, hashlib.sha256(marker.encode()).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    with (root / f".{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not dest.exists():
            with TemporaryDirectory(dir=root) as tmp:
                staging = Path(tmp) / name
                staging.mkdir()
                fetch(name, staging)
                marker = json.dumps(verify(name, staging), sort_keys=True)
                (staging / ".prepared").write_text(marker)
                staging.rename(dest)
                sync_directory(root)
        marker = json.dumps(verify(name, dest), sort_keys=True)
        if (dest / ".prepared").read_text() != marker:
            raise ValueError(f"Unrecognized release directory {dest}")
    return dest, hashlib.sha256(marker.encode()).hexdigest()
