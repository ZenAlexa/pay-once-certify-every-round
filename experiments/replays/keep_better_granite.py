#!/usr/bin/env python3
"""Derive the keep-better acceptance rule on the Granite rounds from per-candidate summaries of their tables.

The complete score tables of the four Granite rounds are summarized per candidate and
target as observed successes over observed tasks. That is exactly what the keep-better
rule of published self-improvement systems reads: it scores every candidate and the
parent on the task set and retains the highest scorer that beats the parent. Its cost is
the size of the block it scores, so it is derivable without the per-task matrix.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

BUDGETS = {3: 220, 4: 80}


def round_rows(birth):
    variants = birth["task_utility"]["variants"]
    parent = next(v for v in variants if v["kind"] == "incumbent")
    candidates = [v for v in variants if v["kind"] == "candidate"]
    return parent, candidates


def keep_better(parent, candidates, required_tasks):
    """Return the leader by required successes and whether it beats the parent."""
    parent_score = parent["targets"]["required"]["observed_successes"]
    scored = [(v["targets"]["required"]["observed_successes"], v["variant_id"], v)
              for v in candidates]
    best, _, leader = max(scored, key=lambda row: (row[0], row[1]))
    rows = len(candidates) + 1
    return {"rollouts": rows * required_tasks,
            "accepts": best > parent_score,
            "leader_qualifies": bool(leader["eligible"]),
            "parent_successes": parent_score,
            "leader_successes": best}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    data = json.loads(arguments.source.read_text(encoding="utf-8"))
    rows = []
    for index, birth in enumerate(data["births"], start=1):
        if index not in BUDGETS:
            continue
        parent, candidates = round_rows(birth)
        required_tasks = parent["targets"]["required"]["observed_tasks"]
        outcome = keep_better(parent, candidates, required_tasks)
        qualifying = [v for v in candidates if v["eligible"]]
        budget = BUDGETS[index]
        decided = outcome["rollouts"] <= budget
        if not decided:
            terminal, verdict = "over_budget", "no_decision"
        elif outcome["accepts"]:
            terminal = "accept"
            verdict = "correct" if outcome["leader_qualifies"] else "wrong_accept"
        else:
            terminal = "none_better"
            verdict = "correct" if not qualifying else "wrong_none_better"
        rows.append({"round": index, "budget": budget, "candidates": len(candidates),
                     "qualifying": len(qualifying), "rollouts": outcome["rollouts"],
                     "budget_share": round(outcome["rollouts"] / budget, 4),
                     "terminal": terminal, "verdict": verdict,
                     "parent_required_successes": outcome["parent_successes"],
                     "leader_required_successes": outcome["leader_successes"],
                     "leader_qualifies": outcome["leader_qualifies"]})
    payload = {"schema": "branchcert-keep-better-granite-v1",
               "task_model": "Granite-4.2-8B",
               "rule": "score every candidate and the parent on the required tasks, "
                       "retain the highest scorer that beats the parent",
               "rows": rows}
    arguments.output.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n",
                                encoding="utf-8")
    for row in rows:
        print(f"  Round {row['round']}: {row['rollouts']} rollouts "
              f"({row['budget_share']:.2f} of budget {row['budget']}), "
              f"{row['terminal']}, {row['verdict']}, "
              f"{row['qualifying']} of {row['candidates']} qualify")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
