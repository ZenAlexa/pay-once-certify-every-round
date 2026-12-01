#!/usr/bin/env python3
"""Replay the certificate on a complete matrix under three degraded candidate conditions.

Evidence-missing groups withhold one physical cell, so the read returns a typed failure.
Cost-overrun groups cap the budget below the certificate's own cost. Order-violating
groups hand the certificate a fixed acquisition order that ignores the row-prefix rule.
Every run is scored against the complete matrix, which fixes the expected label.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from branchcert import AcquisitionFailure
from experiments.baselines.offline_baselines import load_matrix, make_policy, run_certificate_schedules, truth

CERTIFICATE_BUDGET = 80
ORDER_SEEDS = (20260918, 20260919, 20260920)


def certificate_cost(matrix, table, budget):
    row = next(row for row in run_certificate_schedules(matrix, table, budget)
               if row["method"] == "prefix_commitment")
    return row["rollouts"], row["terminal"], row["accepted"]


def physical_cells(matrix):
    return [(candidate, target, index)
            for candidate in [None, *matrix["candidate_ids"]]
            for target, tasks in matrix["task_ids"].items()
            for index in range(len(tasks))]


def weighted(queries, candidates):
    parent = sum(1 for cell in queries if cell[0] is None)
    return {"cells": len(queries), "parent_cells": parent, "candidate_cells": len(queries) - parent,
            "cells_per_candidate": round(len(queries) / candidates, 4)}


def run(matrix, table, budget, *, schedule="prefix_commitment", order=None, missing=frozenset()):
    policy = make_policy(matrix["candidate_ids"], matrix["task_ids"], thresholds=matrix["thresholds"])

    def reveal(*cell):
        if cell in missing:
            raise AcquisitionFailure("evidence_missing", f"cell {cell} returned no verdict")
        return table[cell]

    outcome = policy.acquire(reveal, budget=budget, schedule=schedule, order=order)
    policy.clean()
    return outcome


def label(outcome, qualifying):
    certificate = outcome.certificate
    if outcome.stop_reason == "acquisition_failed":
        return {"terminal": "acquisition_failed", "reason": outcome.failure_type,
                "detail": outcome.failure_message, "agrees": None}
    if certificate.terminal == "certified_child":
        named = certificate.certified_candidates[0]
        return {"terminal": "accept", "reason": "lower bounds meet every requirement",
                "accepted": named, "agrees": named in qualifying}
    if certificate.terminal == "supply_absent":
        return {"terminal": "none_better", "reason": "every upper bound misses a requirement",
                "agrees": not qualifying}
    return {"terminal": "undecided", "reason": "budget exhausted", "agrees": None}


def evidence_missing_group(matrix, table, qualifying, baseline):
    accepted = (baseline["accepted"] or matrix["candidate_ids"])[0]
    withheld = [(accepted, "required", 0), (accepted, "control", 0), (None, "required", 0),
                (None, "control", 0), (matrix["candidate_ids"][-1], "required", 0)]
    rows = []
    for cell in withheld:
        outcome = run(matrix, table, baseline["budget"], missing=frozenset({cell}))
        verdict = label(outcome, qualifying)
        on_path = cell in outcome.queries
        expected = "acquisition_failed" if on_path else baseline["terminal"]
        rows.append({"withheld_cell": list(cell), "cell_on_certificate_path": on_path,
                     "expected": expected, "observed": verdict["terminal"],
                     "matches_expected": verdict["terminal"] == expected, "verdict": verdict,
                     "certificate_path": [list(cell) for cell in outcome.queries],
                     "cost": weighted(outcome.queries, len(matrix["candidate_ids"]))})
    return rows


def cost_overrun_group(matrix, table, qualifying, baseline):
    rows = []
    for budget in sorted({0, baseline["cells"] // 4, baseline["cells"] // 2, baseline["cells"] - 1,
                          baseline["cells"]}):
        outcome = run(matrix, table, budget)
        verdict = label(outcome, qualifying)
        expected = baseline["terminal"] if budget >= baseline["cells"] else "undecided"
        rows.append({"budget": budget, "expected": expected, "observed": verdict["terminal"],
                     "matches_expected": verdict["terminal"] == expected, "verdict": verdict,
                     "certificate_path": [list(cell) for cell in outcome.queries],
                     "cost": weighted(outcome.queries, len(matrix["candidate_ids"]))})
    return rows


def order_violating_group(matrix, table, qualifying, baseline):
    cells = physical_cells(matrix)
    orders = {"row_prefix_reversed": list(reversed(cells)),
              "candidates_before_parent": [cell for cell in cells if cell[0] is not None]
              + [cell for cell in cells if cell[0] is None]}
    for seed in ORDER_SEEDS:
        shuffled = list(cells)
        random.Random(seed).shuffle(shuffled)
        orders[f"uniform_permutation_{seed}"] = shuffled
    rows = []
    for name, order in orders.items():
        for budget in (baseline["budget"], matrix["cells"]):
            outcome = run(matrix, table, budget, schedule="static", order=order)
            verdict = label(outcome, qualifying)
            decided = verdict["terminal"] in ("accept", "none_better")
            rows.append({"order": name, "budget": budget,
                         "expected": "any decision agrees with the complete table",
                         "observed": verdict["terminal"],
                         "matches_expected": (verdict["agrees"] is True) if decided else True,
                         "verdict": verdict, "certificate_path": [list(cell) for cell in outcome.queries],
                         "cost": weighted(outcome.queries, len(matrix["candidate_ids"]))})
    return rows


def replay(matrix_path: Path, budget: int):
    matrix, table = load_matrix(matrix_path)
    qualifying = truth(matrix, table)
    cells, terminal, accepted = certificate_cost(matrix, table, budget)
    baseline = {"budget": budget, "cells": cells, "accepted": accepted,
                "terminal": {"certified_child": "accept", "supply_absent": "none_better"}
                .get(terminal, "undecided")}
    groups = {"evidence_missing": evidence_missing_group(matrix, table, qualifying, baseline),
              "cost_overrun": cost_overrun_group(matrix, table, qualifying, baseline),
              "order_violating": order_violating_group(matrix, table, qualifying, baseline)}
    return {"schema": "branchcert-degraded-candidates-v1", "matrix": str(matrix_path),
            "round": matrix["round"], "task_model": matrix["task_model"],
            "candidates": len(matrix["candidate_ids"]), "qualifying": len(qualifying),
            "baseline": baseline, "groups": groups,
            "all_match_expected": all(row["matches_expected"] for rows in groups.values() for row in rows)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrix", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=int, default=CERTIFICATE_BUDGET)
    arguments = parser.parse_args()
    payload = replay(arguments.matrix, arguments.budget)
    arguments.output.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"baseline {payload['baseline']}")
    for name, rows in payload["groups"].items():
        for row in rows:
            key = row.get("withheld_cell") or row.get("order") or row.get("budget")
            print(f"  {name:<18} {str(key)[:40]:<40} budget {row.get('budget', '-')!s:>4} expected {row['expected']:<20} observed "
                  f"{row['observed']:<20} cells {row['cost']['cells']:>3} match {row['matches_expected']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
