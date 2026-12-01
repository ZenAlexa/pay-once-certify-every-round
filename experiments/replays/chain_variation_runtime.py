import argparse
import json
import platform
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from branchcert import (
    BETTING_FRACTIONS,
    FinitePopulationTotal,
    ResidualFinitePopulationTotal,
    chain_predictions,
    full_table_budget,
    sigma_certificate,
    sigma_history_certificate,
    uninformed_prediction,
)
from experiments.replays.sigma_history import ROOT, chain_round, helm_predictions, helm_round, provenance

RESULTS = ROOT / "artifacts/results"
HELM_DIRECTORY = ROOT / "data/helm-lite"
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20260924
HELM_SEED = 20260923
HISTORY_METHOD = "sigma_h_read_history"
PAIRED_METHOD = "sigma_h_paired"
EXACT_METHOD = "exact_on_sigma_policy"


def mean_shares(records, methods):
    shares = defaultdict(list)
    for record in records:
        if record["method"] in methods:
            shares[record["chain"], record["method"]].append(record["share"])
    return {key: statistics.fmean(values) for key, values in shares.items()}


def chain_summary(savings):
    values = np.asarray(list(savings.values()))
    means = np.random.default_rng(BOOTSTRAP_SEED).choice(values, (BOOTSTRAP_DRAWS, len(values))).mean(axis=1)
    return {"chains": len(values), "mean": float(values.mean()),
            "standard_deviation": float(values.std(ddof=1)) if len(values) > 1 else None,
            "min": float(values.min()), "max": float(values.max()),
            "appendix_bootstrap": {"statistic": "mean of per-chain savings", "resampling_unit": "chain",
                                   "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED,
                                   "percentile_2.5": float(np.percentile(means, 2.5)),
                                   "percentile_97.5": float(np.percentile(means, 97.5))}}


def chain_parent_first_exact(records):
    replayed = defaultdict(set)
    for record in records:
        replayed[record["chain"]].add(record["round"])
    shares = {}
    for chain, rounds in replayed.items():
        record = json.loads((RESULTS / "sigma-chain" / f"{chain}.json").read_text())
        shares[chain] = statistics.fmean(entry["parent_first_exact"]["cells"] / entry["budget_cells"]
                                         for entry in record["rounds"] if entry["round"] in rounds)
    return shares


def comparison(shares, chains, method, reference):
    savings = {chain: 1 - shares[chain, method] / shares[chain, reference] for chain in chains}
    return {"method": method, "reference": reference, "per_chain": savings, "summary": chain_summary(savings)}


def variation():
    main = json.loads((RESULTS / "sigma-chain-history.json").read_text())
    paired = json.loads((RESULTS / "sigma-chain-history-paired.json").read_text())
    ablations = json.loads((RESULTS / "sigma-ablations.json").read_text())["chains"]
    chains = sorted(main["chains"])
    shares = mean_shares(main["records"], {"sigma", HISTORY_METHOD})
    shares |= mean_shares(paired["records"], {PAIRED_METHOD})
    shares |= {(chain, f"paired_{method}"): value
               for (chain, method), value in mean_shares(paired["records"], {"sigma"}).items()}
    shares |= mean_shares(ablations["records"], {EXACT_METHOD})
    shares |= {(chain, "parent_first_exact"): value for chain, value in chain_parent_first_exact(main["records"]).items()}
    return {
        "sources": {"main": {"file": "sigma-chain-history.json", "generated_utc": main["generated_utc"],
                             "git_revision": main["git_revision"], "chains": main["chains"]},
                    "paired": {"file": "sigma-chain-history-paired.json", "generated_utc": paired["generated_utc"],
                               "git_revision": paired["git_revision"], "chains": paired["chains"]},
                    "exact": {"file": "sigma-ablations.json", "method": EXACT_METHOD,
                              "chains": ablations["chains"]},
                    "parent_first_exact": "artifacts/results/sigma-chain/<chain>.json rounds[].parent_first_exact"},
        "definitions": {
            "saving": "1 - mean share read by the method / mean share read by the reference, both over the "
                      "chain's rounds times reading orders, as sigma_history.relative_saving",
            "exact_on_sigma_policy": "the Sigma engine with every betting fraction zero, so only the exact "
                                     "complete-range interval decides (sigma_ablations.py)",
            "parent_first_exact": "the chain runner's parent-first exact certificate, one run per round, over the rounds "
                                  "present in the replay",
            "standard_deviation": "sample standard deviation across chains",
            "appendix_bootstrap": "percentile interval of the mean per-chain saving over chains resampled with "
                                  "replacement",
        },
        "per_chain_mean_share": {chain: {method: shares[chain, method] for (name, method) in shares
                                         if name == chain} for chain in chains},
        "sigma_h_over_sigma": comparison(shares, chains, HISTORY_METHOD, "sigma"),
        "sigma_h_paired_over_sigma": comparison(shares, chains, PAIRED_METHOD, "paired_sigma"),
        "sigma_h_over_exact": comparison(shares, chains, HISTORY_METHOD, EXACT_METHOD),
        "sigma_over_exact": comparison(shares, chains, "sigma", EXACT_METHOD),
        "sigma_h_over_parent_first_exact": comparison(shares, chains, HISTORY_METHOD, "parent_first_exact"),
        "sigma_over_parent_first_exact": comparison(shares, chains, "sigma", "parent_first_exact"),
        "prediction_explanatory_power": explanatory_power(main),
    }


def residual_variance_share(table, scores, predictions):
    residual, total = 0.0, 0.0
    for candidate in table["candidate_ids"]:
        for target in table["task_ids"]:
            differences = np.asarray(scores[candidate][target], dtype=float) - np.asarray(scores[None][target])
            prediction = predictions.get(candidate, {}).get(target)
            residuals = differences - (prediction.mean if prediction is not None else 0.0)
            residual += float(((residuals - residuals.mean()) ** 2).sum())
            total += float(((differences - differences.mean()) ** 2).sum())
    return residual / total


def chain_explanatory_power(chain, order_seed):
    record = json.loads((RESULTS / "sigma-chain" / f"{chain}.json").read_text())
    purchased, rounds = set(), {}
    for index, current in enumerate(record["rounds"]):
        table, scores, programs = chain_round(record, index)
        bought = chain_predictions(record, index, paid=frozenset(purchased))
        seed = 1_000_003 * order_seed + 7919 * current["round"] + len(chain)
        if index:
            rounds[current["round"]] = {
                "residual_variance_share_full_history": residual_variance_share(
                    table, scores, chain_predictions(record, index)),
                "residual_variance_share_bought_history": residual_variance_share(table, scores, bought)}
        result = sigma_history_certificate(table, scores, bought, current["alpha"], seed, full_table_budget(table),
                                           paid=frozenset(purchased), programs=programs)
        purchased |= result["purchased"]
    return rounds


def round_savings(records):
    shares = defaultdict(list)
    for record in records:
        shares[record["chain"], record["round"], record["method"]].append(record["share"])
    return {(chain, index): 1 - statistics.fmean(shares[chain, index, HISTORY_METHOD])
            / statistics.fmean(shares[chain, index, "sigma"])
            for chain, index, method in shares if method == "sigma"}


def explanatory_power(main, order_seed=0):
    chains = sorted(main["chains"])
    per_round = {chain: chain_explanatory_power(chain, order_seed) for chain in chains}
    savings = round_savings(main["records"])
    chain_saving = {chain: 1 - statistics.fmean(r["share"] for r in main["records"]
                                                 if r["chain"] == chain and r["method"] == HISTORY_METHOD)
                    / statistics.fmean(r["share"] for r in main["records"]
                                       if r["chain"] == chain and r["method"] == "sigma") for chain in chains}
    pairs = [(savings[chain, index], entry) for chain in chains for index, entry in per_round[chain].items()]
    per_chain = {chain: {"saving_over_sigma": chain_saving[chain],
                         **{key: statistics.fmean(entry[key] for entry in per_round[chain].values())
                            for key in ("residual_variance_share_full_history",
                                        "residual_variance_share_bought_history")},
                         "rounds": {str(index): {**entry, "saving_over_sigma": savings[chain, index]}
                                    for index, entry in per_round[chain].items()}}
                 for chain in chains}
    correlation = {}
    for key in ("residual_variance_share_full_history", "residual_variance_share_bought_history"):
        rounds_rho = spearmanr([saving for saving, _ in pairs], [entry[key] for _, entry in pairs])
        chains_rho = spearmanr([chain_saving[chain] for chain in chains], [per_chain[chain][key] for chain in chains])
        correlation[key] = {"chain_rounds": len(pairs), "spearman_over_chain_rounds": float(rounds_rho.statistic),
                            "p_value_over_chain_rounds": float(rounds_rho.pvalue),
                            "spearman_over_chains": float(chains_rho.statistic)}
    return {"definition": "residual variance share of a round: summed over candidates and the two targets, the "
                          "variance of the paired difference minus the Sigma+H prediction divided by the variance of "
                          "the paired difference; one minus it is the share the history explains; rounds 2 to 8, "
                          "since round 1 has no history; full_history predicts from every earlier-round cell and "
                          "bought_history from the cells Sigma+H bought on reading order " + str(order_seed),
            "per_chain": per_chain, "saving_vs_residual_share": correlation}


class UpdateClock:
    def __init__(self):
        self.updates = []
        self.steps = []
        self.previous_end = None

    def record(self, started, finished):
        self.updates.append(finished - started)
        if self.previous_end is not None:
            self.steps.append(started - self.previous_end)
        self.previous_end = finished


def timed(base):
    class TimedTotal(base):
        def observe_cell(self, index, difference):
            started = time.perf_counter()
            super().observe_cell(index, difference)
            self.clock.record(started, time.perf_counter())

        def restrict(self, lower, upper):
            started = time.perf_counter()
            super().restrict(lower, upper)
            self.clock.restrict += time.perf_counter() - started

    return TimedTotal


TimedFinitePopulationTotal = timed(FinitePopulationTotal)
TimedResidualFinitePopulationTotal = timed(ResidualFinitePopulationTotal)


def timed_rows(table, predictions, clock, history):
    sizes = {target: len(tasks) for target, tasks in table["task_ids"].items()}

    def row_total(candidate, target, lower_level, upper_level):
        if history:
            prediction = predictions.get(candidate, {}).get(target) or uninformed_prediction(sizes[target])
            total = TimedResidualFinitePopulationTotal(prediction, lower_level, BETTING_FRACTIONS, True,
                                                       upper_alpha=upper_level, wide=True)
        else:
            total = TimedFinitePopulationTotal(sizes[target], lower_level, True, BETTING_FRACTIONS, True,
                                               upper_alpha=upper_level, wide=True)
        total.clock = clock
        return total

    return row_total


def timed_certificate(table, scores, alpha, seed, predictions, history, paid=None, programs=None):
    clock = UpdateClock()
    clock.restrict = 0.0
    started = time.perf_counter()
    result = sigma_certificate(table, scores, alpha, seed, full_table_budget(table), paid=paid, programs=programs,
                               trace=True, row_total=timed_rows(table, predictions, clock, history))
    return result, clock, time.perf_counter() - started


def quantiles(values):
    return {"median": float(np.median(values)), "p90": float(np.percentile(values, 90)), "count": len(values)}


def timing_row(label, method, table, result, clock, seconds, prediction_seconds, **extra):
    return {"label": label, "method": method, "table_cells": full_table_budget(table),
            "candidates": len(table["candidate_ids"]),
            "tasks": {target: len(tasks) for target, tasks in table["task_ids"].items()},
            "cells": result["cells"], "terminal": result["terminal"], "updates": len(clock.updates),
            "update_seconds": quantiles(clock.updates), "step_seconds": quantiles(clock.steps),
            "update_seconds_total": sum(clock.updates), "step_seconds_total": sum(clock.steps),
            "restrict_seconds_total": clock.restrict, "certificate_seconds": seconds,
            "prediction_seconds": prediction_seconds, **extra}


def chain_timing(chain, order_seed):
    record = json.loads((RESULTS / "sigma-chain" / f"{chain}.json").read_text())
    reference = {(entry["method"], entry["round"]): entry["cells"]
                 for entry in json.loads((RESULTS / "sigma-chain-history.json").read_text())["records"]
                 if entry["chain"] == chain and entry["seed"] == order_seed}
    caches = {"sigma": set(), HISTORY_METHOD: set()}
    rows = []
    for index, current in enumerate(record["rounds"]):
        table, scores, programs = chain_round(record, index)
        seed = 1_000_003 * order_seed + 7919 * current["round"] + len(chain)
        for method, history in (("sigma", False), (HISTORY_METHOD, True)):
            paid = frozenset(caches[method])
            started = time.perf_counter()
            predictions = chain_predictions(record, index, paid=paid) if history else {}
            prediction_seconds = time.perf_counter() - started
            result, clock, seconds = timed_certificate(table, scores, current["alpha"], seed, predictions, history,
                                                       paid, programs)
            caches[method] |= result["purchased"]
            rows.append(timing_row(f"{chain}-r{current['round']}", method, table, result, clock, seconds,
                                   prediction_seconds, round=current["round"],
                                   matches_committed_replay=reference.get((method, current["round"]))
                                   == result["cells"],
                                   model_round_seconds=current["seconds"]))
    return rows


def helm_timing(rounds_path):
    families = {"families": json.loads((HELM_DIRECTORY / "scores.json").read_text())["families"]}
    rows = []
    for table in json.loads(Path(rounds_path).read_text())["rounds"]:
        scores = helm_round(table)
        for method, history in (("sigma", False), ("sigma_history", True)):
            started = time.perf_counter()
            predictions = helm_predictions(table, families) if history else {}
            prediction_seconds = time.perf_counter() - started
            result, clock, seconds = timed_certificate(table, scores, 0.05, HELM_SEED, predictions, history)
            rows.append(timing_row(table["round"], method, table, result, clock, seconds, prediction_seconds))
    return rows


def pooled(rows):
    summary = {}
    for method in dict.fromkeys(row["method"] for row in rows):
        chosen = [row for row in rows if row["method"] == method]
        summary[method] = {
            "rounds": len(chosen),
            "median_of_round_median_update_seconds": float(np.median([row["update_seconds"]["median"]
                                                                      for row in chosen])),
            "median_of_round_p90_update_seconds": float(np.median([row["update_seconds"]["p90"] for row in chosen])),
            "median_of_round_median_step_seconds": float(np.median([row["step_seconds"]["median"]
                                                                    for row in chosen])),
            "median_of_round_p90_step_seconds": float(np.median([row["step_seconds"]["p90"] for row in chosen])),
            "median_certificate_seconds_per_round": float(np.median([row["certificate_seconds"] for row in chosen])),
            "p90_certificate_seconds_per_round": float(np.percentile([row["certificate_seconds"] for row in chosen],
                                                                     90)),
            "median_prediction_seconds_per_round": float(np.median([row["prediction_seconds"] for row in chosen])),
            "table_cells": sorted({row["table_cells"] for row in chosen}),
        }
    return summary


def runtime(chain, order_seed, rounds_path):
    chain_rows = chain_timing(chain, order_seed)
    helm_rows = helm_timing(rounds_path)
    model_seconds = [row["model_round_seconds"] for row in chain_rows if row["method"] == "sigma"]
    cells = chain_rows[0]["table_cells"]
    chain_pooled = pooled(chain_rows)
    return {
        "machine": {"platform": platform.platform(), "processor": platform.processor(),
                    "python": platform.python_version(), "numpy": np.__version__, "processes": 1,
                    "clock": "time.perf_counter"},
        "definitions": {
            "update_seconds": "wall-clock of one confidence-set update: observe_cell on one (candidate, target) "
                              "row, the betting-wealth and surviving-set recomputation over all feasible totals",
            "step_seconds": "wall-clock between the end of one update and the start of the next: one scheduling "
                            "step of sigma_certificate, which rechecks every candidate's certificate, lists open "
                            "rows, picks the row with the smallest optimistic slack, reads the parent cell and "
                            "tightens the exact range",
            "certificate_seconds": "wall-clock of the whole certificate run on the round",
            "prediction_seconds": "wall-clock of building the Sigma+H history predictions for the round",
            "model_round_seconds": "chain runner wall-clock for the round on one H200 GPU: dev evaluation, "
                                   "proposal, the complete 27,000-cell table, Sigma replays and held-out evaluation",
            "model_seconds_per_table_cell": "model_round_seconds divided by the table cells, an upper bound on the "
                                            "amortized model cost of one cell",
        },
        "chain": {"chain": chain, "order_seed": order_seed, "pooled": chain_pooled, "rounds": chain_rows,
                  "model_round_seconds_median": statistics.median(model_seconds),
                  "model_seconds_per_table_cell_median": statistics.median(model_seconds) / cells,
                  "certificate_share_of_model_round": {
                      method: value["median_certificate_seconds_per_round"] / statistics.median(model_seconds)
                      for method, value in chain_pooled.items()},
                  "update_seconds_per_model_cell_second": {
                      method: value["median_of_round_median_update_seconds"]
                      / (statistics.median(model_seconds) / cells) for method, value in chain_pooled.items()}},
        "helm": {"rounds_source": str(rounds_path), "seed": HELM_SEED, "alpha": 0.05, "pooled": pooled(helm_rows),
                 "rounds": helm_rows},
    }


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("variation").add_argument("--output", type=Path,
                                                  default=RESULTS / "sigma-chain-variation.json")
    timing = commands.add_parser("runtime")
    timing.add_argument("--output", type=Path, default=RESULTS / "sigma-runtime.json")
    timing.add_argument("--chain", default="v3-math35-n1500-s01")
    timing.add_argument("--order-seed", type=int, default=0)
    timing.add_argument("--rounds", type=Path, default=HELM_DIRECTORY / "rounds-sweep.json")
    args = parser.parse_args()
    if args.command == "variation":
        payload = {"schema": "branchcert-sigma-chain-variation-v1", **provenance(), **variation()}
        headline = {name: payload[name]["summary"] for name in payload if name.startswith("sigma")
                    and isinstance(payload[name], dict) and "summary" in payload[name]}
    else:
        payload = {"schema": "branchcert-sigma-runtime-v1", **provenance(),
                   **runtime(args.chain, args.order_seed, args.rounds)}
        headline = {"chain": payload["chain"]["pooled"], "helm": payload["helm"]["pooled"]}
    args.output.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(headline, indent=1))


if __name__ == "__main__":
    main()
