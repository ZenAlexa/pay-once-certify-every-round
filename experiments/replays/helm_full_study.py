import argparse
import concurrent.futures
import json
import os
import shutil
import statistics
import time
from collections import defaultdict
from pathlib import Path

from branchcert import parent_first_exact
from experiments.baselines import eval_baselines_2026
from experiments.baselines.av_aivat_baseline import av_aivat
from experiments.baselines.bandit_subsample_baselines import METHODS as BANDIT_METHODS
from experiments.baselines.best_model_identification_baseline import pulse_certificate
from experiments.replays import alpha_sweep
from experiments.replays.sigma_history import provenance

ALPHA = 0.05
SEEDS = 16
TERCILES = ("easiest", "middle", "hardest")
HARDEST_SELECTION = "nearest"
HARDEST_GAIN = 0.02
FACTOR_PRIOR_METHODS = {"celeus", "hsu_shekhar", "faq", "pulse"}
HEAVY_METHODS = ("good_arm", "good_arm_lucb", "tiny_benchmarks", "one_identification", "hsu_shekhar",
                 "paired_iid_betting", "celeus", "pulse", "sigma_history", "sigma")
DIFFICULTY_DEFINITION = (
    "A round's difficulty is the share of its complete candidate-by-task table that the exact parent-first "
    "certificate reads before it decides, and the 216 rounds split at this share into three terciles of 72 rounds.")
HARDEST_24_DEFINITION = (
    "The 24 hardest rounds are the 24 rounds built with nearest-accuracy candidate selection, the ten models closest "
    "to the parent in required-family accuracy, at the smallest required gain of 0.02, which is the design cell with "
    "the largest mean exact share.")
FACTOR_CACHE = []


def pulse(table, scores, alpha, seed, budget):
    priors = eval_baselines_2026.factor_priors(table, factor_cache=FACTOR_CACHE[0])
    return pulse_certificate(table, scores, alpha, seed, budget, priors)


def av_aivat_asympcs(table, scores, alpha, seed, budget):
    return av_aivat(table, scores, alpha, seed, budget, method="av_aivat_asympcs")


EXTRA_RULES = {**BANDIT_METHODS, "av_aivat": av_aivat, "av_aivat_asympcs": av_aivat_asympcs, "pulse": pulse}
alpha_sweep.RULES.update(EXTRA_RULES)
METHODS = (*alpha_sweep.ALL_METHODS, *EXTRA_RULES)


def start_worker(rounds_path, factor_cache):
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    alpha_sweep.load_tables(rounds_path)
    FACTOR_CACHE[:] = [factor_cache]


def history_key(table):
    return table["required_family"], table["control_family"], table["parent_id"], tuple(table["candidate_ids"])


def prepare_prior(arguments):
    table_index, factor_cache = arguments
    table = alpha_sweep.TABLES[table_index]
    eval_baselines_2026.factor_priors(table, factor_cache=factor_cache)
    return table_index


def share_factor_priors(tables, rounds_path, factor_cache, workers):
    groups = defaultdict(list)
    for index, table in enumerate(tables):
        groups[history_key(table)].append(index)
    cache = Path(factor_cache)
    missing = [members[0] for members in groups.values()
               if not all((cache / f"{tables[members[0]]['round']}-{target}.npz").exists()
                          for target in tables[members[0]]["task_ids"])]
    with concurrent.futures.ProcessPoolExecutor(workers, initializer=start_worker,
                                                initargs=(rounds_path, factor_cache)) as pool:
        for done, _ in enumerate(pool.map(prepare_prior, [(index, factor_cache) for index in missing]), 1):
            print(f"factor-priors {done}/{len(missing)}", flush=True)
    for members in groups.values():
        source = tables[members[0]]
        for index in members[1:]:
            for target in source["task_ids"]:
                copy = cache / f"{tables[index]['round']}-{target}.npz"
                if not copy.exists():
                    shutil.copyfile(cache / f"{source['round']}-{target}.npz", copy)
    return len(groups)


def run_batch(jobs):
    return [alpha_sweep.replay(job) for job in jobs]


def job_batches(tables, factor_cache, seeds):
    batches = defaultdict(list)
    for index, table in enumerate(tables):
        for method in METHODS:
            for seed in (seeds[:1] if method in alpha_sweep.SEED_INDEPENDENT_METHODS else seeds):
                batches[history_key(table), method, seed].append(
                    (index, method, ALPHA, seed, factor_cache if method in FACTOR_PRIOR_METHODS else None, None, None))
    weight = {method: position for position, method in enumerate(HEAVY_METHODS)}
    return sorted(batches.values(), key=lambda batch: weight.get(batch[0][1], len(HEAVY_METHODS)))


def run_study(tables, rounds_path, factor_cache, seeds, workers, checkpoint):
    finished = {}
    if checkpoint.exists():
        for line in checkpoint.read_text().splitlines():
            record = json.loads(line)
            finished[record["round"], record["method"], record["seed"]] = record
    pending = [batch for batch in job_batches(tables, factor_cache, seeds)
               if any((tables[job[0]]["round"], job[1], job[3]) not in finished for job in batch)]
    started = time.time()
    with (concurrent.futures.ProcessPoolExecutor(workers, initializer=start_worker,
                                                 initargs=(rounds_path, factor_cache)) as pool,
          checkpoint.open("a", encoding="utf-8") as sink):
        futures = [pool.submit(run_batch, batch) for batch in pending]
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            for record in future.result():
                finished[record["round"], record["method"], record["seed"]] = record
                sink.write(json.dumps(record) + "\n")
            sink.flush()
            if done % 200 == 0 or done == len(futures):
                print(f"full216 {done}/{len(futures)} batches {time.time() - started:.0f}s", flush=True)
    return list(finished.values())


def round_difficulty(tables):
    difficulty = {}
    for table in tables:
        scores = alpha_sweep.parent_keyed(table)
        budget = alpha_sweep.table_budget(table)
        exact = parent_first_exact(table, scores, budget)
        difficulty[table["round"]] = {"exact_share_read": exact["cells"] / budget, "exact_terminal": exact["terminal"],
                                      "total_cells": budget, "required_family": table["required_family"],
                                      "control_family": table["control_family"], "selection": table["selection"],
                                      "gain": table["gain"]}
    ranked = sorted(difficulty, key=lambda name: (difficulty[name]["exact_share_read"], name))
    for position, name in enumerate(ranked):
        difficulty[name]["tercile"] = TERCILES[position * len(TERCILES) // len(ranked)]
    return difficulty


def method_rates(records, keep):
    grouped = defaultdict(list)
    for record in records:
        if keep(record):
            grouped[record["method"]].append(record)
    return {method: alpha_sweep.rates(rows) for method, rows in sorted(grouped.items())}


def grouped_rates(records, difficulty, field):
    values = sorted({entry[field] for entry in difficulty.values()}, key=str)
    return {str(value): method_rates(records, lambda record, value=value: difficulty[record["round"]][field] == value)
            for value in values}


def tercile_bounds(difficulty):
    shares = defaultdict(list)
    for entry in difficulty.values():
        shares[entry["tercile"]].append(entry["exact_share_read"])
    return {tercile: {"rounds": len(values), "exact_share_read_min": min(values), "exact_share_read_max": max(values)}
            for tercile, values in shares.items()}


def table_summary(rates):
    return {method: {"runs": row["runs"], "mean_share_read": row["mean_share_read"],
                     "decision_rate": row["share_decided"],
                     "wrong_decisions": row["wrong_accept_count"] + row["wrong_none_better_count"],
                     "wrong_accept": row["wrong_accept_count"], "wrong_none_better": row["wrong_none_better_count"]}
            for method, row in rates.items()}


def study_rows(records, difficulty):
    grouped = defaultdict(list)
    for record in records:
        grouped[record["round"]].append(record)
    rows = []
    for name, entry in difficulty.items():
        row = {"round": name, "cells": entry["total_cells"], "qualifying": grouped[name][0]["qualifying"],
               "tercile": entry["tercile"], "exact_share_read": entry["exact_share_read"]}
        for method in METHODS:
            runs = [record for record in grouped[name] if record["method"] == method]
            decided = [run for run in runs if run["decided"]]
            wrong = sum(run["wrong_accept"] or run["wrong_none_better"] for run in decided)
            row[method] = {"median_cells": statistics.median(run["cells"] for run in runs),
                           "decision_rate": len(decided) / len(runs),
                           "agreement_rate": (len(decided) - wrong) / len(decided) if decided else None,
                           "terminals": sorted({run["terminal"] for run in runs}), "seeds": len(runs)}
        rows.append(row)
    return rows


def saving_over(summary, method, reference):
    return 1 - summary[method]["mean_share_read"] / summary[reference]["mean_share_read"]


def report(records, difficulty, seeds, rounds_path, workers, seconds, source_revision):
    hardest = {name for name, entry in difficulty.items()
               if entry["selection"] == HARDEST_SELECTION and entry["gain"] == HARDEST_GAIN}
    overall = method_rates(records, lambda record: True)
    hardest_rates = method_rates(records, lambda record: record["round"] in hardest)
    by_tercile = grouped_rates(records, difficulty, "tercile")
    return {
        "schema": "branchcert-helm-lite-full-216-v1", **provenance(), "source_revision": source_revision,
        "rounds_source": str(rounds_path), "alpha": ALPHA, "seeds": seeds, "rounds": len(difficulty),
        "methods": list(METHODS),
        "difficulty_definition": DIFFICULTY_DEFINITION,
        "hardest_24_definition": HARDEST_24_DEFINITION,
        "definitions": {
            "share_read": "distinct cells read divided by (candidates + 1) times total tasks",
            "share_decided": "runs ending in accept or none_better divided by all runs; a run without a certificate "
                             "is UNDECIDED (terminal unresolved)",
            "wrong_accept_count": "runs accepting a candidate outside the complete-table qualifying set",
            "wrong_none_better_count": "runs returning none_better while the complete-table qualifying set is "
                                       "nonempty",
            "fairness": "alpha_sweep.replay for every method: the same 16 seeds per (round, method), seed "
                        "FIRST_SEED + step fixes the reading order, and one complete table per round",
            "parent_first_exact": "seed-free; one run per round repeated at every seed",
            "factor_priors": "one eval_baselines_2026.factor_priors fit per distinct (families, parent, candidates) "
                             "history, shared by the three required gains; used by celeus, hsu_shekhar, faq and "
                             "pulse",
            "sigma_history": "BranchCert-Sigma+H with sigma_history.helm_predictions",
        },
        "execution": {"host": "gpu-node CPU", "workers": workers, "seconds": seconds},
        "tercile_bounds": tercile_bounds(difficulty),
        "summary": {
            "overall": overall,
            "by_difficulty_tercile": by_tercile,
            "by_required_family": grouped_rates(records, difficulty, "required_family"),
            "by_selection": grouped_rates(records, difficulty, "selection"),
            "by_gain": grouped_rates(records, difficulty, "gain"),
            "hardest_24": hardest_rates,
        },
        "saving": {
            scope: {reference: {method: saving_over(rates, method, reference) for method in rates}
                    for reference in ("sigma", "parent_first_exact")}
            for scope, rates in (("overall", overall), ("hardest_24", hardest_rates),
                                 *((f"tercile_{name}", rates) for name, rates in by_tercile.items()))},
        "table2_format": {"summary": table_summary(overall), "summary_hardest_24": table_summary(hardest_rates),
                          "summary_by_difficulty_tercile": {name: table_summary(rates)
                                                            for name, rates in by_tercile.items()},
                          "rows": study_rows(records, difficulty)},
        "hardest_24_rounds": sorted(hardest),
        "round_difficulty": difficulty,
        "records": sorted(records, key=lambda record: (record["method"], record["round"], record["seed"])),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=Path,
                        default=eval_baselines_2026.HELM_DIRECTORY / "rounds-sweep.json")
    parser.add_argument("--output", type=Path, default=alpha_sweep.HELM_SCORES.parents[2]
                        / "artifacts/results/sigma-helm-lite-full-216.json")
    parser.add_argument("--factor-cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=SEEDS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=40)
    parser.add_argument("--source-revision", default="")
    args = parser.parse_args()
    started = time.time()
    alpha_sweep.load_tables(args.rounds)
    tables = alpha_sweep.TABLES[:args.limit]
    seeds = [alpha_sweep.FIRST_SEED + step for step in range(args.seeds)]
    args.factor_cache.mkdir(parents=True, exist_ok=True)
    histories = share_factor_priors(tables, str(args.rounds), str(args.factor_cache), args.workers)
    print(f"factor priors ready for {histories} histories {time.time() - started:.0f}s", flush=True)
    records = run_study(tables, str(args.rounds), str(args.factor_cache), seeds, args.workers, args.checkpoint)
    names = {table["round"] for table in tables}
    records = [record for record in records if record["round"] in names]
    records = alpha_sweep.expand_seed_independent(records, dict.fromkeys(alpha_sweep.SEED_INDEPENDENT_METHODS,
                                                                         seeds))
    difficulty = round_difficulty(tables)
    payload = report(records, difficulty, seeds, args.rounds, args.workers, time.time() - started,
                     args.source_revision)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    for method, row in payload["summary"]["overall"].items():
        print(f"{method:22s} share={row['mean_share_read']:.3f} decided={row['share_decided']:.3f} "
              f"wrongA={row['wrong_accept_count']} wrongN={row['wrong_none_better_count']} runs={row['runs']}")


if __name__ == "__main__":
    main()
