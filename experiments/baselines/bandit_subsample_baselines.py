import argparse
import concurrent.futures
import functools
import json
import math
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.cluster import KMeans

from branchcert import qualifying, requirements

HELM_SCORES = Path(__file__).resolve().parents[2] / "data" / "helm-lite" / "scores.json"
DIFFERENCE_WIDTH = 2.0
SUBSET_SIZE = 100
PULL_LIMIT = 2_000_000
DRAW_BLOCK = 1 << 16
IRT_DIMENSIONS = (2, 5, 10, 15)
IRT_HOLDOUT_SHARE = 0.1
IRT_ITERATIONS = 400
ANCHOR_VARIANCE_DIVISOR = 4.0
PSEEB_TUNING = 1.01
MINCE_CALIBRATION_MODELS = 7
MINCE_DRAWS = 10_000
MINCE_STEP = 100
MINCE_MARGINAL_GAIN = 0.01


class PairedArms:
    def __init__(self, round_table, scores, seed):
        self.candidates = list(round_table["candidate_ids"])
        self.targets = list(round_table["task_ids"])
        needed = requirements(round_table)
        self.differences = [np.asarray([scores[candidate][target] for candidate in self.candidates], dtype=np.int8)
                            - np.asarray(scores[None][target], dtype=np.int8) for target in self.targets]
        self.thresholds = np.asarray([needed[target] / len(round_table["task_ids"][target])
                                      for target in self.targets])
        self.read = [np.zeros((len(self.candidates) + 1, rows.shape[1]), dtype=bool) for rows in self.differences]
        self.cells = 0
        self.pulls = 0
        self.rng = np.random.default_rng(seed)
        self.draws = [iter(()) for _ in self.targets]

    def draw(self, position):
        value = next(self.draws[position], None)
        if value is None:
            self.draws[position] = iter(self.rng.integers(0, self.differences[position].shape[1], DRAW_BLOCK).tolist())
            value = next(self.draws[position])
        return value

    def pull(self, arm):
        self.pulls += 1
        outcome = np.empty(len(self.targets))
        parent_row = len(self.candidates)
        for position, rows in enumerate(self.differences):
            task = self.draw(position)
            for row in (arm, parent_row):
                if not self.read[position][row, task]:
                    self.read[position][row, task] = True
                    self.cells += 1
            outcome[position] = rows[arm, task]
        return outcome

    def result(self, terminal, arm=None):
        return {"terminal": terminal, "accepted": None if arm is None else self.candidates[arm], "cells": self.cells,
                "pulls": self.pulls}


def good_arm(round_table, scores, alpha, seed, budget, sampling="hdoc", pull_limit=PULL_LIMIT):
    arms = PairedArms(round_table, scores, seed)
    arm_count, target_count = len(arms.candidates), len(arms.targets)
    level_numerator = 4 * arm_count * target_count / alpha
    sums = np.zeros((arm_count, target_count))
    counts = np.zeros(arm_count)

    def anytime_radius(arm):
        return DIFFERENCE_WIDTH * math.sqrt(math.log(level_numerator * counts[arm] ** 2) / (2 * counts[arm]))

    def margin(arm):
        return float(np.min(sums[arm] / counts[arm] - arms.thresholds))

    def sampling_score(arm):
        exploration = (DIFFERENCE_WIDTH * math.sqrt(math.log(arms.pulls) / (2 * counts[arm])) if sampling == "hdoc"
                       else anytime_radius(arm))
        return margin(arm) + exploration

    for arm in range(arm_count):
        sums[arm] += arms.pull(arm)
        counts[arm] += 1
    active = set(range(arm_count))
    upper = {arm: margin(arm) + anytime_radius(arm) for arm in active}
    while arms.pulls < pull_limit and arms.cells <= budget:
        chosen = max(active, key=sampling_score)
        sums[chosen] += arms.pull(chosen)
        counts[chosen] += 1
        radius = anytime_radius(chosen)
        if margin(chosen) - radius >= 0:
            return arms.result("accept", chosen)
        upper[chosen] = margin(chosen) + radius
        if upper[chosen] < 0:
            active.discard(chosen)
        if all(upper[arm] < 0 for arm in active):
            return arms.result("none_better")
    return arms.result("unresolved")


def good_arm_lucb(round_table, scores, alpha, seed, budget):
    return good_arm(round_table, scores, alpha, seed, budget, sampling="lucb")


def doubling_radius(count, log_level):
    if count == 0:
        return math.inf
    epoch = max(math.ceil(math.log2(count)), 1)
    return math.sqrt(2 * 2 ** epoch * (math.log(2 * epoch ** 2) - log_level)) / count


def sequential_exploration_exploitation(arms, bracket, delta, pull_limit, tuning=PSEEB_TUNING):
    arm_count, target_count = len(arms.candidates), len(arms.targets)
    log_pull_limit = math.log(pull_limit)

    def pull_cap(log_value):
        return math.exp(min(log_value, log_pull_limit)) - 1
    explore_sum = {arm: np.zeros(target_count) for arm in bracket}
    explore_count = {arm: 0 for arm in bracket}
    exploit_sum = {arm: np.zeros(target_count) for arm in bracket}
    exploit_count = {arm: 0 for arm in bracket}
    latest, held = {}, {}
    last_action = None

    log_arm_targets = math.log(arm_count * target_count)
    log_delta = math.log(delta)

    def explore_bound(arm, log_level, width):
        if explore_count[arm] == 0:
            return math.inf * width
        mean_margin = float(np.min(explore_sum[arm] / explore_count[arm] - arms.thresholds))
        return mean_margin + width * doubling_radius(explore_count[arm], log_level - log_arm_targets)

    phase = 0
    while True:
        phase += 1
        log_phase_level = -phase * math.log(3.0)
        log_exploit_level = log_delta - phase * math.log(5.0)
        log_phase_scale = phase * math.log(2.0)
        explore_cap = pull_cap(2 * math.log(tuning + 1) + log_phase_scale
                               + math.log(math.log(4 * arm_count) - log_phase_level))
        exploit_cap = pull_cap(2 * math.log((tuning + 3) / (tuning - 1)) + log_phase_scale
                               + math.log(math.log(4 * arm_count) - log_exploit_level))
        while True:
            if last_action is not None and explore_bound(last_action, log_phase_level, -tuning) >= 0:
                candidate = last_action
                held[candidate] = latest[candidate]
                explore_sum[candidate] -= held[candidate]
                explore_count[candidate] -= 1
                last_action = None
                while exploit_count[candidate] <= exploit_cap:
                    exploit_sum[candidate] += arms.pull(candidate)
                    exploit_count[candidate] += 1
                    yield
                    lower = (float(np.min(exploit_sum[candidate] / exploit_count[candidate] - arms.thresholds))
                             - doubling_radius(exploit_count[candidate], log_exploit_level - log_arm_targets))
                    if lower > 0:
                        return candidate
                break
            if all(explore_bound(arm, log_phase_level, 1.0) <= 0 for arm in bracket):
                if log_phase_level <= log_delta - math.log(3.0) and len(bracket) == arm_count:
                    return None
                break
            eligible = [arm for arm in bracket if explore_count[arm] <= explore_cap]
            if not eligible:
                break
            chosen = max(eligible, key=lambda arm: explore_bound(arm, log_phase_level, 1.0))
            if chosen in held:
                latest[chosen] = held.pop(chosen)
            else:
                latest[chosen] = arms.pull(chosen)
                yield
            explore_sum[chosen] += latest[chosen]
            explore_count[chosen] += 1
            last_action = chosen


def one_identification(round_table, scores, alpha, seed, budget, pull_limit=PULL_LIMIT):
    arms = PairedArms(round_table, scores, seed)
    arm_count = len(arms.candidates)
    bracket_count = math.ceil(math.log2(arm_count)) + 1
    permutation = arms.rng.permutation(arm_count).tolist()
    copies = [sequential_exploration_exploitation(arms, permutation[:min(2 ** index, arm_count)],
                                                  alpha / bracket_count, pull_limit)
              for index in range(bracket_count)]
    while arms.pulls < pull_limit and arms.cells <= budget:
        for copy in copies:
            try:
                next(copy)
            except StopIteration as stop:
                return arms.result("none_better", None) if stop.value is None else arms.result("accept", stop.value)
    return arms.result("unresolved")


@functools.cache
def helm_history():
    families = json.loads(HELM_SCORES.read_text())["families"]
    items = [item for family in families.values() for item in next(iter(family.values()))]
    models = sorted({model for family in families.values() for model in family})
    responses = np.zeros((len(models), len(items)))
    observed = np.zeros((len(models), len(items)), dtype=bool)
    column = {item: index for index, item in enumerate(items)}
    for family in families.values():
        for row, model in enumerate(models):
            for item, value in family.get(model, {}).items():
                responses[row, column[item]] = value
                observed[row, column[item]] = True
    return models, column, responses, observed


def fit_irt(responses, observed, dimension, seed):
    model_count, item_count = responses.shape
    rng = np.random.default_rng(seed)
    start = np.concatenate([0.1 * rng.standard_normal(model_count * dimension),
                            0.1 * rng.standard_normal(item_count * dimension), np.zeros(item_count)])

    def unpack(vector):
        abilities = vector[:model_count * dimension].reshape(model_count, dimension)
        loadings = vector[model_count * dimension:(model_count + item_count) * dimension].reshape(item_count,
                                                                                                  dimension)
        return abilities, loadings, vector[(model_count + item_count) * dimension:]

    def objective(vector):
        abilities, loadings, difficulties = unpack(vector)
        logits = abilities @ loadings.T - difficulties
        likelihood = np.where(observed, np.logaddexp(0, logits) - responses * logits, 0).sum()
        residual = np.where(observed, expit(logits) - responses, 0)
        gradient = np.concatenate([(residual @ loadings + abilities).ravel(),
                                   (residual.T @ abilities + loadings).ravel(),
                                   -residual.sum(0) + difficulties])
        return likelihood + 0.5 * vector @ vector, gradient

    abilities, loadings, difficulties = unpack(minimize(objective, start, jac=True, method="L-BFGS-B",
                                                        options={"maxiter": IRT_ITERATIONS}).x)
    return abilities, loadings, difficulties


def fit_ability(loadings, difficulties, responses):
    def objective(ability):
        logits = loadings @ ability - difficulties
        residual = expit(logits) - responses
        return (np.logaddexp(0, logits) - responses * logits).sum() + 0.5 * ability @ ability, \
            loadings.T @ residual + ability

    return minimize(objective, np.zeros(loadings.shape[1]), jac=True, method="L-BFGS-B").x


def select_irt_dimension(responses, observed, seed):
    rng = np.random.default_rng(seed)
    holdout = observed & (rng.random(observed.shape) < IRT_HOLDOUT_SHARE)

    def holdout_loss(dimension):
        abilities, loadings, difficulties = fit_irt(responses, observed & ~holdout, dimension, seed)
        logits = (abilities @ loadings.T - difficulties)[holdout]
        return float(np.mean(np.logaddexp(0, logits) - responses[holdout] * logits))

    return min(IRT_DIMENSIONS, key=holdout_loss)


@functools.cache
def subset_size(task_count, subset_share=None):
    return min(task_count, SUBSET_SIZE if subset_share is None else max(1, round(subset_share * task_count)))


@functools.cache
def irt_fit(excluded, seed):
    models, column, responses, observed = helm_history()
    training = [row for row, model in enumerate(models) if model not in excluded]
    responses, observed = responses[training], observed[training]
    dimension = select_irt_dimension(responses, observed, seed)
    abilities, loadings, difficulties = fit_irt(responses, observed, dimension, seed)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(training))
    first, second = order[:len(order) // 2], order[len(order) // 2:]
    _, split_loadings, split_difficulties = fit_irt(responses[first], observed[first], dimension, seed)
    seen_items = rng.random(responses.shape[1]) < 0.5
    return responses, observed, loadings, difficulties, second, split_loadings, split_difficulties, seen_items


def irt_calibration(excluded, target_items, seed, subset_share=None):
    _, column, _, _ = helm_history()
    responses, observed, loadings, difficulties, second, split_loadings, split_difficulties, seen_items = \
        irt_fit(excluded, seed)
    calibration = {"loadings": loadings, "difficulties": difficulties}
    for target, items in target_items:
        columns = np.asarray([column[item] for item in items])
        target_rows = observed[:, columns].all(1)
        calibration[target, "variance"] = float(np.mean(np.var(responses[target_rows][:, columns], axis=1, ddof=1)))
        unseen = columns[~seen_items[columns]]
        errors = []
        for row in second:
            known = np.flatnonzero(seen_items & observed[row])
            ability = fit_ability(split_loadings[known], split_difficulties[known], responses[row, known])
            predicted = expit(split_loadings[unseen] @ ability - split_difficulties[unseen])
            if observed[row, unseen].all():
                errors.append(abs(predicted.mean() - responses[row, unseen].mean()))
        calibration[target, "bias_squared"] = float(np.mean(errors)) ** 2
        embedding = np.column_stack([loadings[columns], difficulties[columns]])
        clusters = KMeans(n_clusters=subset_size(len(columns), subset_share), n_init=10,
                          random_state=seed).fit(embedding)
        distances = clusters.transform(embedding)
        anchors = distances.argmin(0)
        weights = np.bincount(clusters.labels_, minlength=clusters.n_clusters) / len(columns)
        calibration[target, "anchors"] = anchors
        calibration[target, "weights"] = weights
        calibration[target, "columns"] = columns
    return calibration


def round_history_key(round_table):
    excluded = frozenset([round_table["parent_id"], *round_table["candidate_ids"]])
    return excluded, tuple((target, tuple(items)) for target, items in round_table["task_ids"].items())


def point_estimate_decision(round_table, estimates, cells):
    needed = requirements(round_table)
    candidates = list(round_table["candidate_ids"])
    margins = {candidate: min(estimates[candidate][target] - estimates[None][target]
                              - needed[target] / len(round_table["task_ids"][target])
                              for target in round_table["task_ids"])
               for candidate in candidates}
    leader = max(candidates, key=margins.get)
    return {"terminal": "accept", "accepted": leader, "cells": cells} if margins[leader] >= 0 else \
        {"terminal": "none_better", "accepted": None, "cells": cells}


def tiny_benchmarks(round_table, scores, alpha, seed, budget, subset_share=None):
    excluded, target_items = round_history_key(round_table)
    calibration = irt_calibration(excluded, target_items, seed, subset_share)
    targets = list(round_table["task_ids"])
    programs = [None, *round_table["candidate_ids"]]
    anchor_columns = np.concatenate([calibration[target, "columns"][calibration[target, "anchors"]]
                                     for target in targets])
    estimates = {}
    for program in programs:
        anchor_responses = np.concatenate([np.asarray(scores[program][target])[calibration[target, "anchors"]]
                                           for target in targets])
        ability = fit_ability(calibration["loadings"][anchor_columns], calibration["difficulties"][anchor_columns],
                              anchor_responses)
        estimates[program] = {}
        for target in targets:
            anchors, columns = calibration[target, "anchors"], calibration[target, "columns"]
            responses = np.asarray(scores[program][target], dtype=float)
            predicted = expit(calibration["loadings"][columns] @ ability - calibration["difficulties"][columns])
            predicted[anchors] = responses[anchors]
            performance_irt = float(predicted.mean())
            anchor_estimate = float(calibration[target, "weights"] @ responses[anchors])
            bias_squared = calibration[target, "bias_squared"]
            anchor_variance = calibration[target, "variance"] / ANCHOR_VARIANCE_DIVISOR / len(anchors)
            weight = bias_squared / (anchor_variance + bias_squared) if bias_squared + anchor_variance > 0 else 1.0
            estimates[program][target] = weight * anchor_estimate + (1 - weight) * performance_irt
    cells = len(programs) * sum(len(set(calibration[target, "anchors"].tolist())) for target in targets)
    return point_estimate_decision(round_table, estimates, cells)


def mince_subset_size(calibration_rows, rng):
    task_count = calibration_rows.shape[1]
    sizes = [*range(MINCE_STEP, task_count, MINCE_STEP), task_count]
    permutations = np.argsort(rng.random((MINCE_DRAWS, task_count)), axis=1)
    full_accuracy = calibration_rows.mean(1)[:, None]
    running = np.zeros((calibration_rows.shape[0], MINCE_DRAWS))
    previous_size, previous_drift = 0, None
    for size in sizes:
        running += calibration_rows[:, permutations[:, previous_size:size]].sum(-1)
        drift = float(np.percentile(np.abs(running / size - full_accuracy).max(0), 95))
        if previous_drift is not None and previous_drift - drift < MINCE_MARGINAL_GAIN:
            return size
        previous_size, previous_drift = size, drift
    return task_count


def mince(round_table, scores, alpha, seed, budget, sized=False, subset_share=None):
    rng = np.random.default_rng(seed)
    targets = list(round_table["task_ids"])
    subsets = {}
    if sized:
        excluded, _ = round_history_key(round_table)
        models, column, responses, observed = helm_history()
        for target in targets:
            columns = np.asarray([column[item] for item in round_table["task_ids"][target]])
            pool = [row for row, model in enumerate(models) if model not in excluded and observed[row, columns].all()]
            calibration_rows = responses[rng.choice(pool, MINCE_CALIBRATION_MODELS, replace=False)][:, columns]
            size = mince_subset_size(calibration_rows, rng)
            subsets[target] = rng.choice(len(columns), size, replace=False)
    else:
        for target in targets:
            task_count = len(round_table["task_ids"][target])
            subsets[target] = rng.choice(task_count, subset_size(task_count, subset_share), replace=False)
    programs = [None, *round_table["candidate_ids"]]
    estimates = {program: {target: float(np.asarray(scores[program][target])[subsets[target]].mean())
                           for target in targets} for program in programs}
    cells = len(programs) * sum(len(subset) for subset in subsets.values())
    return point_estimate_decision(round_table, estimates, cells)


def mince_sized(round_table, scores, alpha, seed, budget):
    return mince(round_table, scores, alpha, seed, budget, sized=True)


SUBSET_METHODS = ("tiny_benchmarks", "mince")
METHODS = {
    "good_arm": good_arm,
    "good_arm_lucb": good_arm_lucb,
    "one_identification": one_identification,
    "tiny_benchmarks": tiny_benchmarks,
    "mince": mince,
    "mince_sized": mince_sized,
}


def replay(arguments):
    table, name, alpha, seed, *share = arguments
    scores = {None if program == table["parent_id"] else program: rows for program, rows in table["scores"].items()}
    budget = (len(table["candidate_ids"]) + 1) * sum(len(tasks) for tasks in table["task_ids"].values())
    truth = qualifying(table, scores)
    outcome = METHODS[name](table, scores, alpha, seed, budget, **({"subset_share": share[0]} if share else {}))
    decided = outcome["terminal"] != "unresolved"
    correct = (outcome["terminal"] == "accept" and outcome["accepted"] in truth) or (
        outcome["terminal"] == "none_better" and not truth)
    return {"round": table["round"], "method": name, "seed": seed, **outcome, "share_read": outcome["cells"] / budget,
            "decided": decided, "wrong": decided and not correct, "qualifying": len(truth)}


def ladder_record(record, alpha, total_cells, budget_share=None):
    """A record in the format of budget_ladder.py: wrong verdicts split by terminal."""
    return {**record, "alpha": alpha, "total_cells": total_cells,
            **({} if budget_share is None else {"budget_share": budget_share}),
            "wrong_accept": record["wrong"] and record["terminal"] == "accept",
            "wrong_none_better": record["wrong"] and record["terminal"] == "none_better"}


def budget_replays(arguments):
    """One round and seed of a fixed-subset rule at every budget share; the IRT fit is shared across shares."""
    table, name, alpha, seed, shares = arguments
    total_cells = (len(table["candidate_ids"]) + 1) * sum(len(tasks) for tasks in table["task_ids"].values())
    return [ladder_record(replay((table, name, alpha, seed, share)), alpha, total_cells, share) for share in shares]


def budget_ladder_study(tables, args):
    """Every rule at matched budgets: anytime rules truncate their full runs, fixed-subset rules read a subset of
    each target sized to the budget share."""
    import sklearn

    from experiments.replays import budget_ladder
    from experiments.replays.sigma_history import provenance
    started = time.time()
    totals = {table["round"]: (len(table["candidate_ids"]) + 1) * sum(len(tasks) for tasks in table["task_ids"].values())
              for table in tables}
    full = json.loads(args.full_records.read_text())
    if full["alpha"] != args.alpha:
        raise ValueError(f"full records ran at alpha {full['alpha']}, not {args.alpha}")
    full_records = {}
    for record in full["records"]:
        if record["method"] in args.methods and record["method"] not in SUBSET_METHODS:
            full_records.setdefault(record["method"], []).append(
                ladder_record(record, args.alpha, totals[record["round"]]))
    records = [budget_ladder.truncate(record, share) for rows in full_records.values() for record in rows
               for share in args.budget_shares]
    seeds = [args.first_seed + step for step in range(args.seeds)]
    jobs = [(table, name, args.alpha, seed, tuple(args.budget_shares))
            for name in args.methods if name in SUBSET_METHODS for table in tables for seed in seeds]
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        records += [record for rows in pool.map(budget_replays, jobs, chunksize=1) for record in rows]
    records.sort(key=lambda record: (record["method"], record["budget_share"], record["round"], record["seed"]))
    summary = budget_ladder.summarize(records, full_records)
    for name in summary:
        summary[name]["truncation"] = "native budget" if name in SUBSET_METHODS else "post hoc"
    return {"schema": "branchcert-budget-ladder-v1", **provenance(),
            "command": " ".join(sys.argv), "runtime": {"seconds": time.time() - started, "workers": args.workers,
                                                       "platform": platform.platform(), "numpy": np.__version__,
                                                       "scipy": scipy.__version__, "sklearn": sklearn.__version__},
            "rounds_source": str(args.rounds),
            "full_records_source": str(args.full_records), "alpha": args.alpha,
            "budget_shares": list(args.budget_shares), "rounds": [table["round"] for table in tables],
            "seeds": {name: (seeds if name in SUBSET_METHODS else full["seed_values"]) for name in summary},
            "definitions": {
                "budget_share": "cap on distinct cells read, as a share of (candidates + 1) times total tasks",
                "post hoc": "the full run at alpha is truncated at the cap: decided at b when it certified with cells "
                            "read <= b times the table; otherwise unresolved with min(cells, cap) cells read",
                "native budget": "the fixed-subset rule reads round(b * N_q) tasks of every target for every program, "
                                 "so it reads b of the table and always decides",
                "share_correct": "decided at b and matching the complete-table decision, divided by all runs"},
            "summary": summary, "records": records}


def summarize(records, methods):
    summary = {}
    for name in methods:
        rows = [record for record in records if record["method"] == name]
        decided = [row for row in rows if row["decided"]]
        summary[name] = {
            "runs": len(rows),
            "mean_share_read": statistics.fmean(row["share_read"] for row in rows),
            "decision_rate": len(decided) / len(rows),
            "wrong_decision_rate_among_decided": (sum(row["wrong"] for row in decided) / len(decided)
                                                  if decided else None),
            "wrong_decision_rate_all_runs": sum(row["wrong"] for row in rows) / len(rows),
            "wrong_decisions": sum(row["wrong"] for row in rows),
            "terminals": {terminal: sum(row["terminal"] == terminal for row in rows)
                          for terminal in ("accept", "none_better", "unresolved")},
        }
    return summary


def study_rows(tables, records, methods, seed_count):
    rows = []
    for table in tables:
        round_records = [record for record in records if record["round"] == table["round"]]
        row = {"round": table["round"],
               "cells": (len(table["candidate_ids"]) + 1) * sum(len(tasks) for tasks in table["task_ids"].values()),
               "candidates": len(table["candidate_ids"]), "qualifying": round_records[0]["qualifying"]}
        for name in methods:
            runs = [record for record in round_records if record["method"] == name]
            decided = [run for run in runs if run["decided"]]
            row[name] = {"median_cells": statistics.median(run["cells"] for run in runs),
                         "decision_rate": len(decided) / len(runs),
                         "agreement_rate": (sum(not run["wrong"] for run in decided) / len(decided)
                                            if decided else None),
                         "terminals": sorted({run["terminal"] for run in runs}), "seeds": seed_count}
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rounds", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--first-seed", type=int, default=20260923)
    parser.add_argument("--methods", nargs="+", choices=sorted(METHODS), default=list(METHODS))
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--budget-shares", type=float, nargs="+",
                        help="write a budget ladder at these shares of the table instead of the full-budget study")
    parser.add_argument("--full-records", type=Path,
                        help="full-budget records of this study, truncated post hoc for the anytime rules")
    args = parser.parse_args()
    tables = json.loads(args.rounds.read_text())["rounds"]
    if args.budget_shares:
        if args.full_records is None:
            parser.error("--budget-shares needs --full-records")
        report = budget_ladder_study(tables, args)
        args.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        for name, row in report["summary"].items():
            print(name, " ".join(f"{share}:{level['share_correct']:.2f}/{level['total_error_rate']:.2f}"
                                  for share, level in row["ladder"].items()))
        return
    seeds = [args.first_seed + step for step in range(args.seeds)]
    jobs = [(table, name, args.alpha, seed) for name in args.methods for table in tables for seed in seeds]
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        records = list(pool.map(replay, jobs, chunksize=1))
    summary = summarize(records, args.methods)
    args.output.write_text(json.dumps({"schema": "branchcert-bandit-subsample-baselines-v3", "alpha": args.alpha,
                                       "seeds": args.seeds, "seed_values": seeds,
                                       "subset_size_per_target": SUBSET_SIZE, "pull_limit": PULL_LIMIT,
                                       "methods": args.methods, "summary": summary,
                                       "rows": study_rows(tables, records, args.methods, args.seeds),
                                       "records": records}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
