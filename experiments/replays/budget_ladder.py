import argparse
import json
import math
import os
import statistics
import time
from pathlib import Path

from experiments.replays.alpha_sweep import FACTOR_METHODS, FIRST_SEED, TABLES, load_tables, rates, run_jobs

BUDGET_SHARES = tuple(step / 10 for step in range(1, 11))
COVERAGES = (0.25, 0.5, 0.75, 0.9, 0.95, 1.0)
BUDGET_PLANNED_METHODS = ("successive_halving", "faq")


def truncate(record, budget_share):
    limit = round(budget_share * record["total_cells"])
    decided = record["decided"] and record["cells"] <= limit
    cells = record["cells"] if decided else min(record["cells"], limit)
    return {**record, "budget_share": budget_share, "decided": decided,
            "terminal": record["terminal"] if decided else "unresolved", "cells": cells,
            "share_read": cells / record["total_cells"],
            "wrong_accept": decided and record["wrong_accept"],
            "wrong_none_better": decided and record["wrong_none_better"]}


def correct(record):
    return record["decided"] and not record["wrong_accept"] and not record["wrong_none_better"]


def exact_coverage_cost(records, coverage, event):
    stops = sorted(record["share_read"] if event(record) else math.inf for record in records)
    stop = stops[max(0, math.ceil(coverage * len(stops)) - 1)]
    if stop == math.inf:
        return None
    return {"budget_share": stop,
            "mean_share_read": statistics.fmean(min(record["share_read"], stop) for record in records)}


def ladder_coverage_cost(ladder, coverage, key):
    reached = [(float(share), row) for share, row in ladder.items() if row[key] >= coverage]
    if not reached:
        return None
    share, row = min(reached, key=lambda item: item[0])
    return {"budget_share": share, "mean_share_read": row["mean_share_read"]}


def summarize(records, full_records):
    summary = {}
    for method in sorted({record["method"] for record in records}):
        ladder = {str(share): rates([record for record in records
                                     if record["method"] == method and record["budget_share"] == share])
                  for share in sorted({record["budget_share"] for record in records if record["method"] == method})}
        matched = {}
        for coverage in COVERAGES:
            matched[str(coverage)] = {
                "decided_ladder": ladder_coverage_cost(ladder, coverage, "share_decided"),
                "correct_ladder": ladder_coverage_cost(ladder, coverage, "share_correct"),
            }
            if method in full_records:
                matched[str(coverage)]["decided_exact"] = exact_coverage_cost(full_records[method], coverage,
                                                                              lambda record: record["decided"])
                matched[str(coverage)]["correct_exact"] = exact_coverage_cost(full_records[method], coverage, correct)
        summary[method] = {"ladder": ladder, "cost_at_matched_coverage": matched,
                           "truncation": "native budget" if method in BUDGET_PLANNED_METHODS else "post hoc"}
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rounds", type=Path)
    parser.add_argument("sweep", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--factor-cache", type=Path)
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    started = time.time()
    load_tables(args.rounds)
    sweep = json.loads(args.sweep.read_text())
    round_index = {table["round"]: index for index, table in enumerate(TABLES)}
    full_records = {}
    for record in sweep["records"]:
        if record["alpha"] == args.alpha and record["method"] not in BUDGET_PLANNED_METHODS:
            full_records.setdefault(record["method"], []).append(record)
    records = [truncate(record, share) for rows in full_records.values() for record in rows
               for share in BUDGET_SHARES]
    planned = [method for method in BUDGET_PLANNED_METHODS
               if method not in FACTOR_METHODS or args.factor_cache is not None and "required_family" in TABLES[0]]
    factor_cache = str(args.factor_cache) if args.factor_cache else None
    jobs = [(round_index[round_name], method, args.alpha, FIRST_SEED + step, factor_cache, share,
             share if method == "faq" else None)
            for method in planned for share in BUDGET_SHARES for step in range(args.seeds)
            for round_name in sweep["rounds"]]
    jobs.sort(key=lambda job: job[1] not in FACTOR_METHODS)
    records += run_jobs(jobs, args.rounds, args.workers, "budget-ladder")
    records.sort(key=lambda record: (record["method"], record["budget_share"], record["round"], record["seed"]))
    summary = summarize(records, full_records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "schema": "branchcert-budget-ladder-v1", "rounds_source": str(args.rounds), "sweep_source": str(args.sweep),
        "alpha": args.alpha, "budget_shares": list(BUDGET_SHARES), "rounds": sweep["rounds"],
        "seeds": {method: sweep["seeds"][method] for method in full_records}
                 | {method: [FIRST_SEED + step for step in range(args.seeds)] for method in planned},
        "definitions": {
            "budget_share": "cap on distinct cells read, as a share of (candidates + 1) times total tasks",
            "post hoc": "the full-budget run at alpha is truncated at the cap: decided at b when it certified with "
                        "cells read <= b times the table; otherwise unresolved with min(cells, cap) cells read",
            "native budget": "the rule reruns with budget b; faq also sets its planned per-process draw share to b",
            "share_correct": "decided at b and matching the complete-table decision, divided by all runs",
            "decided_ladder": "smallest ladder budget whose decided share reaches the coverage, and the mean share "
                              "read there",
            "decided_exact": "coverage quantile of per-run certification cost, unresolved runs counted as infinite, "
                             "and the mean share read when every run is capped at that budget",
            "correct_ladder": "as decided_ladder with correct decisions",
            "correct_exact": "as decided_exact with correct decisions",
        },
        "runtime": {"seconds": time.time() - started, "workers": args.workers},
        "summary": summary, "records": records}, indent=1) + "\n", encoding="utf-8")
    for method, row in summary.items():
        print(method, " ".join(f"{share}:{level['share_correct']:.2f}/{level['share_decided']:.2f}"
                               for share, level in row["ladder"].items()))
    print(f"runtime {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
