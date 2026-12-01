import argparse
import concurrent.futures
import http.client
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

BUCKET = "https://storage.googleapis.com/storage/v1/b/crfm-helm-public/o"
OBJECTS = "https://storage.googleapis.com/crfm-helm-public/"
ROOT_PREFIX = "lite/benchmark_output/runs/"
FAMILIES = {
    "gsm": ("gsm:", "final_number_exact_match"),
    "math": ("math:", "math_equiv_chain_of_thought"),
    "med_qa": ("med_qa:", "quasi_exact_match"),
    "mmlu": ("mmlu:", "exact_match"),
    "legalbench": ("legalbench:", "quasi_exact_match"),
    "openbookqa": ("commonsense:dataset=openbookqa", "exact_match"),
}


def fetch_json(url, attempts=6):
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return json.loads(response.read())
        except (urllib.error.URLError, ConnectionError, TimeoutError, http.client.HTTPException):
            if attempt == attempts - 1:
                raise
            time.sleep(2 ** attempt)


def list_prefixes(prefix):
    return fetch_json(f"{BUCKET}?prefix={prefix}&delimiter=/&maxResults=5000").get("prefixes", [])


def version_key(prefix):
    return tuple(int(part) for part in prefix.rstrip("/").split("/")[-1].lstrip("v").split("."))


def latest_runs():
    runs = {}
    for version in sorted(list_prefixes(ROOT_PREFIX), key=version_key):
        for run in list_prefixes(version):
            name = run.rstrip("/").split("/")[-1]
            if "model=" not in name:
                continue
            spec, model = name.split("model=")
            family = next((key for key, (start, _) in FAMILIES.items() if spec.startswith(start)), None)
            if family is not None:
                runs[family, spec, model.split(",")[0]] = run
    return runs


def run_scores(item):
    (family, spec, model), run = item
    metric = FAMILIES[family][1]
    predictions = fetch_json(OBJECTS + run + "display_predictions.json")
    scores = {}
    for row in predictions:
        if row["train_trial_index"] == 0 and metric in row["stats"]:
            scores[f"{spec}{row['instance_id']}"] = int(row["stats"][metric] >= 1)
    return family, model, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    runs = latest_runs()
    collected = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for family, model, scores in pool.map(run_scores, runs.items()):
            collected.setdefault(family, {}).setdefault(model, {}).update(scores)
    args.output.write_text(json.dumps({"schema": "branchcert-helm-lite-binary-scores-v1", "families": collected},
                                      sort_keys=True) + "\n", encoding="utf-8")
    print({family: len(models) for family, models in collected.items()})


if __name__ == "__main__":
    main()
