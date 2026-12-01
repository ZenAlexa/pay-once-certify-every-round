import concurrent.futures
import json
import math
from pathlib import Path

import numpy as np

from branchcert import requirements
from experiments.baselines.av_aivat_baseline import replay_record, study_arguments, table_budget, write_study
from experiments.baselines.discern_baseline import predictable_plugin_bounds
from experiments.baselines.eval_baselines_2026 import factor_priors, parent_keyed_scores, qualifying, sigmoid

PULL_BATCH = 1
INIT_CELLS_PER_ARM = 64
INIT_TABLE_SHARE = 1 / 8
EXPLORATION = 1.0
REFIT_PERIOD = 1000
NEWTON_STEPS = 12
ACCURACY_RANGE = (-1.0, 2.0)
PAIRED_RANGE = (-3.0, 3.0)
DEVIATIONS = [
    "The native PULSE loop (UCB-E index mu_i + sqrt(a/|O_i|) with a = 1, uniform sampling without replacement "
    "from the arm's unread examples, doubly robust estimator theta_i^t with the predictable lambda of the released "
    "code, low-rank logistic predictions sigma(u_i^T v_j) with task factors V frozen from side information and model "
    "factors U refit on the observed cells every tau steps) is kept; arms are the round's candidates and the "
    "benchmark is the required target, since PULSE identifies the best model on one benchmark.",
    "Batch size B = 1 (the paper's single-example exposition) replaces the experimental B = 64, so the refit period "
    "tau = 1000 steps is 1000 cells; the initialization reads min(64, ceil(n/8)) cells per arm, the native 64-cell "
    "warm batch capped for small tables, and the code's 10 percent observation-only warm-up is dropped as in "
    "Algorithm 1.",
    "Side information on HELM Lite is the logistic factor model fitted on the other HELM Lite models' per-instance "
    "rows of the round's tasks (eval_baselines_2026.factor_priors, rank and weight decay chosen by the 1-SE rule on "
    "a held-out split, as PULSE chooses its factorization); V is frozen from it and each U row is the MAP logistic "
    "fit on the observed cells under the per-dimension Normal prior of the side-information model factors, the "
    "released code's SI_SMART_U_INIT initialisation, fit by Newton steps; the released code fits U by Adam epochs.",
    "PULSE is a fixed-budget method with no stopping or elimination rule and returns argmax mu_i; Theorem 1's "
    "Freedman interval needs an a-priori bound v on the conditional residual variance, whose only data-free value "
    "for binary scores removes the benefit of the predictions. The certificate therefore runs the time-uniform "
    "predictable plug-in empirical-Bernstein confidence sequence on the same martingale sequence theta_i^s, whose "
    "conditional mean is mu_i by Lemma 1 and whose values lie in [-1, 2], and identification stops at the first "
    "step where the leader's lower bound reaches every other arm's upper bound.",
    "Set-level wrapper: the identified best candidate i is then certified against the parent with the same doubly "
    "robust estimator on the paired difference S_i - S_parent (predictions sigma_i - sigma_parent, values in "
    "[-3, 3]), sampling tasks without replacement on every target in lockstep. ACCEPT when every target's lower "
    "bound reaches the requirement; NONE BETTER when the required target's upper bound falls below it, since i "
    "has the largest required gain; UNDECIDED (unresolved) when the control target fails or the budget runs out.",
    "Error accounting: wrong ACCEPT needs the accepted candidate's lower bound to fail on one target, so each "
    "paired lower bound runs one-sided at alpha/(2K); wrong NONE BETTER needs a wrong identification or a wrong "
    "upper bound for the true best candidate, so identification runs two-sided at alpha/(4K) per arm and the "
    "paired upper bound one-sided at alpha/(4Q), mirroring the Q split of sigma_certificate.py.",
    "ToolFailBench rounds carry no history of other models, so no factor model exists, the predictions are zero "
    "and PULSE runs as its UCB-E observation-only baseline with the same confidence sequences.",
]


class LowRankPredictor:
    def __init__(self, prior, observed):
        self.task_factors = None if prior is None else np.asarray(prior["task_factors"], dtype=float)
        self.observed = observed
        self.size = len(observed)
        if self.task_factors is None:
            self.probability = np.zeros(self.size)
            return
        self.prior_mean = np.asarray(prior["mean"], dtype=float)
        rank = len(self.prior_mean)
        spread = np.diag(np.asarray(prior["covariance"], dtype=float).reshape(rank, rank))
        self.prior_precision = 1 / np.maximum(spread, 1e-6)
        self.factor = self.prior_mean.copy()
        self.probability = sigmoid(self.task_factors @ self.factor)
        self.fitted_count = 0

    def refit(self):
        if self.task_factors is None:
            return
        seen = np.flatnonzero(~np.isnan(self.observed))
        if len(seen) == self.fitted_count:
            return
        self.fitted_count = len(seen)
        factors, labels = self.task_factors[seen], self.observed[seen]
        factor = self.factor.copy()
        for _ in range(NEWTON_STEPS):
            probability = sigmoid(factors @ factor)
            gradient = factors.T @ (probability - labels) + self.prior_precision * (factor - self.prior_mean)
            curvature = (factors * (probability * (1 - probability))[:, None]).T @ factors + np.diag(
                self.prior_precision)
            factor -= np.linalg.solve(curvature, gradient)
        self.factor = factor
        self.probability = sigmoid(self.task_factors @ factor)


class Round:
    def __init__(self, round_table, scores, priors, seed):
        self.candidates = list(round_table["candidate_ids"])
        self.targets = list(round_table["task_ids"])
        self.sizes = {target: len(round_table["task_ids"][target]) for target in self.targets}
        self.needed = requirements(round_table)
        self.scores = {program: {target: np.asarray(rows[target], dtype=float) for target in self.targets}
                       for program, rows in scores.items()}
        self.known = {(program, target): np.full(self.sizes[target], np.nan)
                      for program in [None, *self.candidates] for target in self.targets}
        self.predictors = {(program, target): LowRankPredictor(priors.get(target) if priors else None,
                                                               self.known[program, target])
                           for program in [None, *self.candidates] for target in self.targets}
        self.rng = np.random.default_rng(seed)
        self.cells = 0
        self.steps = 0

    def read(self, program, target, index):
        known = self.known[program, target]
        if np.isnan(known[index]):
            known[index] = self.scores[program][target][index]
            self.cells += 1
        return known[index]

    def prediction(self, program, target):
        return self.predictors[program, target].probability

    def refit(self):
        for predictor in self.predictors.values():
            predictor.refit()

    def tick(self):
        self.steps += 1
        if self.steps % REFIT_PERIOD == 0:
            self.refit()


class DoublyRobustMean:
    def __init__(self, state, target, value, prediction, value_range, rng):
        self.state, self.target, self.value, self.prediction, self.rng = state, target, value, prediction, rng
        self.size = state.sizes[target]
        self.low, self.high = value_range
        self.unread = np.ones(self.size, dtype=bool)
        self.observed_sum = 0.0
        self.estimates = []
        self.residual_mean = 0.0
        self.residual_count = 0
        self.refits_seen = 0

    @property
    def draws(self):
        return self.size - int(self.unread.sum())

    @property
    def exhausted(self):
        return not self.unread.any()

    def initialize(self, cells):
        picks = self.rng.choice(self.size, size=min(cells, self.size), replace=False)
        values = np.array([self.value(index) for index in picks])
        self.unread[picks] = False
        self.observed_sum += values.sum()
        self.estimates.append(values.mean())

    def weight(self, predicted, pool):
        if self.residual_mean <= 0.0:
            return 1.0
        inclusion = PULL_BATCH / pool
        total = predicted.sum()
        spread = (1 - inclusion) / inclusion * (predicted * predicted).sum() + total * total
        return float(np.clip(1 - total * self.residual_mean / spread, 0.0, 1.0)) if spread > 0 else 1.0

    def step(self):
        refits = self.state.steps // REFIT_PERIOD
        if refits != self.refits_seen:
            self.refits_seen, self.residual_mean, self.residual_count = refits, 0.0, 0
        remaining = np.flatnonzero(self.unread)
        prediction = self.prediction()
        predicted = prediction[remaining]
        weight = self.weight(predicted, len(remaining))
        index = int(remaining[self.rng.integers(len(remaining))])
        value = self.value(index)
        residual = len(remaining) * (value - weight * prediction[index])
        self.estimates.append((self.observed_sum + weight * predicted.sum() + residual) / self.size)
        self.residual_count += 1
        self.residual_mean += (residual - self.residual_mean) / self.residual_count
        self.unread[index] = False
        self.observed_sum += value

    def bounds(self, lower_delta, upper_delta):
        if self.exhausted:
            exact = self.observed_sum / self.size
            return exact, exact
        scale = self.high - self.low
        unit = (np.asarray(self.estimates) - self.low) / scale
        lower = predictable_plugin_bounds(unit, lower_delta)[0][-1] * scale + self.low
        upper = predictable_plugin_bounds(unit, upper_delta)[1][-1] * scale + self.low
        return lower, upper


def identify_best(state, target, delta, budget):
    arms = {}
    init_cells = min(INIT_CELLS_PER_ARM, math.ceil(state.sizes[target] * INIT_TABLE_SHARE))
    for candidate in state.candidates:
        arms[candidate] = DoublyRobustMean(state, target, lambda index, program=candidate: state.read(
            program, target, index), lambda program=candidate: state.prediction(program, target), ACCURACY_RANGE,
                                           state.rng)
        arms[candidate].initialize(init_cells)
    state.refit()
    bounds = {candidate: arm.bounds(delta, delta) for candidate, arm in arms.items()}
    while True:
        leader = max(state.candidates, key=lambda candidate: bounds[candidate][0])
        if all(bounds[leader][0] >= bounds[other][1] for other in state.candidates if other != leader):
            return leader
        open_arms = [candidate for candidate in state.candidates if not arms[candidate].exhausted]
        if not open_arms or state.cells + 1 > budget:
            return None
        chosen = max(open_arms, key=lambda candidate: np.mean(arms[candidate].estimates) + math.sqrt(
            EXPLORATION / arms[candidate].draws))
        arms[chosen].step()
        state.tick()
        bounds[chosen] = arms[chosen].bounds(delta, delta)


def certify_against_parent(state, best, required, lower_delta, upper_delta, budget):
    def paired_value(target):
        return lambda index: state.read(best, target, index) - state.read(None, target, index)

    def paired_prediction(target):
        return lambda: state.prediction(best, target) - state.prediction(None, target)

    processes = {target: DoublyRobustMean(state, target, paired_value(target), paired_prediction(target),
                                          PAIRED_RANGE, state.rng) for target in state.targets}
    verdicts = {target: None for target in state.targets}
    while True:
        if verdicts[required] == "below":
            return "none_better"
        if any(verdict == "below" for verdict in verdicts.values()):
            return "unresolved"
        if all(verdict == "at_least" for verdict in verdicts.values()):
            return "accept"
        open_targets = [target for target in state.targets if verdicts[target] is None]
        if state.cells + 2 > budget:
            return "unresolved"
        target = min(open_targets, key=lambda name: processes[name].draws / state.sizes[name])
        processes[target].step()
        state.tick()
        lower, upper = processes[target].bounds(lower_delta, upper_delta)
        threshold = state.needed[target] / state.sizes[target] - 1e-12
        if lower >= threshold:
            verdicts[target] = "at_least"
        elif upper < threshold:
            verdicts[target] = "below"


def pulse_certificate(round_table, scores, alpha, seed, budget, priors=None):
    state = Round(round_table, scores, priors, seed)
    candidates, targets = state.candidates, state.targets
    required = "required" if "required" in targets else targets[0]
    identification_delta = alpha / (4 * len(candidates))
    lower_delta = 2 * alpha / (2 * len(candidates))
    upper_delta = 2 * alpha / (4 * len(targets))
    best = identify_best(state, required, identification_delta, budget)
    identification_cells = state.cells
    if best is None:
        return {"terminal": "unresolved", "accepted": None, "cells": min(state.cells, budget),
                "identified": None, "identification_cells": identification_cells}
    terminal = certify_against_parent(state, best, required, lower_delta, upper_delta, budget)
    return {"terminal": terminal, "accepted": best if terminal == "accept" else None,
            "cells": min(state.cells, budget), "identified": best, "identification_cells": identification_cells}


def replay_round(arguments):
    round_table, alpha, seeds, factor_cache = arguments
    scores = parent_keyed_scores(round_table)
    truth = qualifying(round_table, scores)
    priors = factor_priors(round_table, factor_cache=factor_cache) if "required_family" in round_table else None
    return [replay_record(round_table, scores, truth, "pulse", seed,
                          pulse_certificate(round_table, scores, alpha, seed, table_budget(round_table), priors))
            for seed in seeds]


def main():
    parser = study_arguments("PULSE best-model identification (Tolochinsky et al., arXiv 2605.10405) with the "
                             "BranchCert set-level wrapper.")
    parser.add_argument("--factor-cache", type=Path)
    args = parser.parse_args()
    tables = json.loads(args.rounds.read_text())["rounds"][:args.limit]
    seeds = [args.first_seed + step for step in range(args.seeds)]
    cache = str(args.factor_cache) if args.factor_cache else None
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        records = [record for batch in pool.map(replay_round, [(table, args.alpha, seeds, cache) for table in tables])
                   for record in batch]
    write_study(args.output, "branchcert-best-model-identification-v1", tables, records, args.alpha, seeds,
                DEVIATIONS, {"history": "required_family" in tables[0], "rounds_file": str(args.rounds)})


if __name__ == "__main__":
    main()
