import argparse
import json
from collections import defaultdict
from pathlib import Path

from branchcert import requirements
from experiments.replays.sigma_history import (
    ROOT,
    chain_inventory,
    chain_paths,
    chain_study,
    helm_study,
    provenance,
    relative_saving,
    summary_by,
    write_json,
)


class ExactBounds:
    def __init__(self, table, scores):
        self.scores = scores
        self.candidates = list(table["candidate_ids"])
        self.targets = list(table["task_ids"])
        self.sizes = {target: len(table["task_ids"][target]) for target in self.targets}
        self.needed = requirements(table)
        self.known = {target: {} for target in self.targets}
        self.known_sum = dict.fromkeys(self.targets, 0)
        self.read_count = defaultdict(int)
        self.read_sum = defaultdict(int)
        self.read_parent_sum = defaultdict(int)

    def reveal_parent(self, target, index):
        if index not in self.known[target]:
            value = self.scores[None][target][index]
            self.known[target][index] = value
            self.known_sum[target] += value

    def read(self, candidate, target, index):
        parent = self.known[target][index]
        self.read_count[candidate, target] += 1
        self.read_parent_sum[candidate, target] += parent
        self.read_sum[candidate, target] += self.scores[candidate][target][index] - parent

    def interval(self, candidate, target):
        count = self.read_count[candidate, target]
        unread_known = len(self.known[target]) - count
        parent_unread = self.known_sum[target] - self.read_parent_sum[candidate, target]
        unknown = self.sizes[target] - len(self.known[target])
        observed = self.read_sum[candidate, target]
        return observed - parent_unread - unknown, observed + unread_known - parent_unread + unknown

    def verdict(self):
        excluded = 0
        for candidate in self.candidates:
            bounds = [self.interval(candidate, target) for target in self.targets]
            if all(low >= self.needed[target] for (low, _), target in zip(bounds, self.targets, strict=True)):
                return "accept", candidate
            excluded += any(high < self.needed[target] for (_, high), target in zip(bounds, self.targets,
                                                                                     strict=True))
        return ("none_better", None) if excluded == len(self.candidates) else (None, None)


def exact_on_sigma_trace(table, scores, result, paid, programs):
    bounds = ExactBounds(table, scores)
    cells = 0
    for kind, candidate, target, index, cost in result["events"]:
        cells += cost
        if kind == "parent":
            bounds.reveal_parent(target, index)
        elif kind == "candidate":
            bounds.read(candidate, target, index)
        terminal, accepted = bounds.verdict()
        if terminal:
            return {"terminal": terminal, "accepted": accepted, "cells": cells}
    return {"terminal": "unresolved", "accepted": None, "cells": cells}


def parent_billed_per_candidate(table, scores, result, paid, programs):
    parent_program = (programs or {}).get(None)
    charged = defaultdict(set)
    cells = 0

    def charge(candidate, target, index):
        nonlocal cells
        if (target, index) in charged[candidate] or (paid is not None and (parent_program, target, index) in paid):
            return
        charged[candidate].add((target, index))
        cells += 1

    for kind, owner, target, index, cost in result["events"]:
        if kind == "candidate":
            cells += cost
            charge(owner, target, index)
        elif kind == "complete":
            for candidate in owner:
                for task in range(len(table["task_ids"][target])):
                    charge(candidate, target, task)
    return {"terminal": result["terminal"], "accepted": result["accepted"], "cells": cells}


TRACE_ABLATIONS = {"exact_on_sigma_trace": exact_on_sigma_trace,
                   "parent_billed_per_candidate": parent_billed_per_candidate}

EXACT_ONLY = {"fractions": (0.0,)}

HELM_ABLATIONS = {
    "sigma": {"kind": "sigma", "derived": {f"sigma_{name}": derive for name, derive in TRACE_ABLATIONS.items()}},
    "exact_on_sigma_policy": {"kind": "sigma", "options": EXACT_ONLY},
    "sigma_h_shrinkage_1": {"kind": "sigma_h", "options": {"shrinkages": (1.0,)},
                            "derived": {"sigma_h_shrinkage_1_parent_billed_per_candidate":
                                        parent_billed_per_candidate}},
    "sigma_h_shrinkage_1_without_finite_population": {"kind": "sigma_h", "options": {
        "shrinkages": (1.0,), "without_replacement": False}},
}

BETTING_GRIDS = {
    "default": (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9),
    "coarse": (0.1, 0.3, 0.7),
    "small": (0.05, 0.1, 0.2),
    "large": (0.5, 0.7, 0.9),
}

BETTING_ABLATIONS = {
    f"{kind}_{grid}": {"kind": kind, "options": {"fractions": fractions,
                     **({"shrinkages": (1.0,)} if kind == "sigma_h" else {})}}
    for kind in ("sigma", "sigma_h") for grid, fractions in BETTING_GRIDS.items()
}

CHAIN_ABLATIONS = {
    "sigma": {"kind": "sigma", "cache": "own",
              "derived": {f"sigma_{name}": derive for name, derive in TRACE_ABLATIONS.items()}},
    "exact_on_sigma_policy": {"kind": "sigma", "cache": "own", "options": EXACT_ONLY},
    "sigma_h_read_history": {"kind": "sigma_h", "cache": "own",
                             "derived": {"sigma_h_read_history_parent_billed_per_candidate":
                                         parent_billed_per_candidate}},
    "sigma_h_read_history_without_finite_population": {"kind": "sigma_h", "cache": "own",
                                                       "options": {"without_replacement": False}},
    "sigma_h_zero_prediction_history_ranges": {"kind": "sigma_h", "cache": "own",
                                               "options": {"shrinkages": (0.0,)}},
}

DEFINITIONS = {
    "exact_on_sigma_trace": "exact interval evaluated after every event of the realized Sigma reading trace; "
                            "cells at its first decision, UNDECIDED when Sigma stops first",
    "exact_on_sigma_policy": "the Sigma engine with every betting fraction zero, so only the exact interval decides",
    "parent_billed_per_candidate": "the same run recounted with each parent cell billed once per candidate that "
                                   "reads it or holds it through a lazy row completion",
    "without_finite_population": "Sigma+H residual betting against the with-replacement mean over all tasks",
    "zero_prediction_history_ranges": "Sigma+H with shrinkage 0, keeping the history ranges from bought parent cells",
}


def suite_report(rows, extra):
    methods = summary_by(rows, "method")
    return {**extra, "methods": methods,
            "saving_over_sigma": {method: relative_saving(methods, method) for method in methods},
            "per_label": summary_by(rows, "label", "method"), "records": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["helm", "chains", "betting", "all"], default="all")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/results/sigma-ablations.json")
    parser.add_argument("--rounds", type=Path, default=ROOT / "data/helm-lite/rounds.json")
    parser.add_argument("--scores", type=Path, default=ROOT / "data/helm-lite/scores.json")
    parser.add_argument("--directory", type=Path, default=ROOT / "artifacts/results/sigma-chain")
    parser.add_argument("--pattern", default="v3-math35-n1500*-s[0-9]*.json")
    parser.add_argument("--helm-seeds", type=int, default=16)
    parser.add_argument("--chain-seeds", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    report = json.loads(args.output.read_text()) if args.output.exists() else {}
    report.update(schema="branchcert-sigma-ablations-v1", definitions=DEFINITIONS, **provenance())
    if args.suite in ("helm", "all"):
        rows = helm_study(args.rounds, args.scores, HELM_ABLATIONS, args.alpha, args.helm_seeds, args.workers)
        report["helm"] = suite_report(rows, {"alpha": args.alpha, "orders_per_round": args.helm_seeds})
    if args.suite == "betting":
        rows = helm_study(args.rounds, args.scores, BETTING_ABLATIONS, args.alpha, args.helm_seeds, args.workers)
        report["betting"] = {"grids": BETTING_GRIDS, "mixture_weights": "uniform within each grid",
                             "alpha": args.alpha, "orders_per_round": args.helm_seeds,
                             "methods": summary_by(rows, "method"),
                             "per_label": summary_by(rows, "label", "method"), "records": rows}
    if args.suite in ("chains", "all"):
        paths = chain_paths(args.directory, args.pattern)
        rows = chain_study(paths, CHAIN_ABLATIONS, args.chain_seeds, args.workers)
        report["chains"] = suite_report(rows, {"protocol": "main", "chains": chain_inventory(paths),
                                               "orders_per_round": args.chain_seeds})
        report["chains"]["per_chain"] = summary_by(rows, "chain", "method")
    write_json(args.output, report)
    if "betting" in report:
        print("betting", json.dumps(report["betting"]["methods"]))
    for suite in ("helm", "chains"):
        if suite in report:
            print(suite, json.dumps({method: [round(value["mean_share"], 4), value["decision_rate"], value["wrong"],
                                              round(report[suite]["saving_over_sigma"][method], 4)]
                                     for method, value in report[suite]["methods"].items()}))


if __name__ == "__main__":
    main()
