"""Rebuild the per-instance SWE-bench Verified score table from public sources.

Usage: python -m experiments.public_tables.collect_swe_bench_verified OUTPUT.json

The table lists the 500 Verified instances in dataset order with their difficulty annotation, and one row of resolution
bits per leaderboard submission. Submissions are the folders under evaluation/verified/ of SWE-bench/experiments at a
pinned commit, ordered by folder name (which starts with the submission date); a folder without results/results.json
has no per-instance results and is listed with the reason in skipped.json next to OUTPUT. An instance counts as resolved
when its id appears in the folder's "resolved" list.

Dependencies: pyarrow (to read the dataset parquet), e.g. `uv run --with pyarrow python ...`.
Set GITHUB_TOKEN to lift the unauthenticated GitHub API rate limit (one API call is made).
"""
import datetime
import io
import json
import os
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

SCHEMA = "branchcert-swe-bench-verified-scores-v1"
REPO = "SWE-bench/experiments"
COMMIT = "40f164d5b8f1d249bf95a6df8b74b577fd8e519d"
DATASET = "princeton-nlp/SWE-bench_Verified"
DATASET_REVISION = "c104f840cc67f8b6eec6f759ebc8b2693d585d4a"
PARQUET = "data/test-00000-of-00001.parquet"


def fetch(url, headers=None):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=120) as response:
        return response.read()


def submission_folders():
    headers = {"Accept": "application/vnd.github+json"}
    if os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    url = f"https://api.github.com/repos/{REPO}/contents/evaluation/verified?ref={COMMIT}"
    return sorted(entry["name"] for entry in json.loads(fetch(url, headers)) if entry["type"] == "dir")


def resolved(folder):
    url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/evaluation/verified/{folder}/results/results.json"
    try:
        return set(json.loads(fetch(url))["resolved"])
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise


def instances():
    url = f"https://huggingface.co/datasets/{DATASET}/resolve/{DATASET_REVISION}/{PARQUET}"
    table = pq.read_table(io.BytesIO(fetch(url)), columns=["instance_id", "difficulty"])
    return [{"id": row["instance_id"], "difficulty": row["difficulty"]} for row in table.to_pylist()]


def main(output):
    fetched = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    tasks = instances()
    folders = submission_folders()
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = dict(zip(folders, pool.map(resolved, folders)))
    systems = [{"name": folder, "bits": "".join("1" if task["id"] in solved else "0" for task in tasks)}
               for folder, solved in results.items() if solved is not None]
    skipped = [{"name": folder, "reason": "no results/results.json"}
               for folder, solved in results.items() if solved is None]
    table = {"schema": SCHEMA,
             "source": {"experiments_repo": REPO, "experiments_commit": COMMIT, "dataset": DATASET,
                        "dataset_revision": DATASET_REVISION, "fetched_utc": fetched},
             "instances": tasks, "systems": systems}
    output = Path(output)
    output.write_text(json.dumps(table, separators=(",", ":")))
    (output.parent / "skipped.json").write_text(json.dumps(skipped, indent=1) + "\n")
    print(f"{len(tasks)} instances, {len(systems)} systems, {len(skipped)} skipped -> {output}")


if __name__ == "__main__":
    main(sys.argv[1])
