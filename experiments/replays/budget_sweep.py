#!/usr/bin/env python3
"""Replay every rule on each complete score matrix at four budget fractions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.baselines.offline_baselines import compare_methods, load_matrix

BUDGET_FRACTIONS = (0.25, 0.5, 0.75, 1.0)
FIRST_SEED = 20260918


def sweep_matrix(path: Path, seeds):
    matrix, table = load_matrix(path)
    budgets = []
    for fraction in BUDGET_FRACTIONS:
        budget = round(fraction * matrix["cells"])
        qualifying, results = compare_methods(matrix, table, budget, seeds)
        budgets.append({"fraction": fraction, "budget": budget,
                        "results": {row["method"]: row for row in results}})
    return {"matrix": str(path), "round": matrix["round"], "task_model": matrix["task_model"],
            "candidates": len(matrix["candidate_ids"]), "cells": matrix["cells"],
            "qualifying": len(qualifying), "budgets": budgets}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("matrices", type=Path, nargs="+")
    parser.add_argument("--seeds", type=int, default=32)
    arguments = parser.parse_args()
    seeds = [FIRST_SEED + step for step in range(arguments.seeds)]
    payload = {"schema": "branchcert-budget-sweep-v1",
               "budget_fractions": list(BUDGET_FRACTIONS),
               "seeds": arguments.seeds,
               "accounting": "One charge per distinct agent-task cell, with shared parent caching.",
               "tables": [sweep_matrix(path, seeds) for path in arguments.matrices]}
    arguments.output.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for entry in payload["tables"]:
        print(f"{entry['task_model']} round {entry['round']}: {entry['candidates']} candidates, "
              f"{entry['qualifying']} qualifying")
        for block in entry["budgets"]:
            costs = " ".join(f"{name}={row['rollouts']:.0f}/{row['terminal']}"
                             for name, row in block["results"].items())
            print(f"  budget {block['budget']:>3}: {costs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
