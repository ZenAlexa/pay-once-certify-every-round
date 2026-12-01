import argparse
import json
from fractions import Fraction
from pathlib import Path


def as_round(name, record):
    candidates = record.get("candidate_ids") or record["distinct_children"]
    rows = record["rows"] if "rows" in record else record["table"]["rows"]
    cells = {tuple(row["coordinate"]): row["value"] for row in rows}
    task_ids = record["task_ids"]
    return {
        "round": name, "parent_id": "parent", "candidate_ids": list(candidates), "task_ids": task_ids,
        "thresholds": {target: float(Fraction(value)) for target, value in record["thresholds"].items()},
        "scores": {("parent" if program is None else program): {
            target: [cells[program, target, index] for index in range(len(tasks))]
            for target, tasks in task_ids.items()} for program in [None, *candidates]},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("tables", type=Path, nargs="+")
    args = parser.parse_args()
    rounds = [as_round(path.parent.name if path.name == "report.json" else path.stem, json.loads(path.read_text()))
              for path in args.tables]
    args.output.write_text(json.dumps({"schema": "branchcert-helm-lite-rounds-v1", "rounds": rounds}) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
