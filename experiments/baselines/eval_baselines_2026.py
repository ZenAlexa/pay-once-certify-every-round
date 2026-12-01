import argparse
import concurrent.futures
import json
import math
import statistics
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import norm

from branchcert import requirements

HELM_DIRECTORY = Path(__file__).resolve().parents[2] / "data" / "helm-lite"
FACTOR_RANKS = (8, 16, 32, 64)
FACTOR_WEIGHT_DECAYS = (1e1, 1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5)
FACTOR_EPOCHS = 2000
FACTOR_LEARNING_RATE = 1e-2
FACTOR_SEED = 858
FACTOR_HOLDOUT_SHARE = 0.2
BET_ATOM_BINS = 64
BET_NEWTON_STEPS = 8
BET_RANGE_SHRINK = 0.99
UNBOUNDED_BET = 1e6
CELEUS_BETA_MIN = 0.4
CELEUS_HEDGE_WEIGHT = 0.5
CELEUS_CAP_OFFSET = 0.5
FAQ_UNIFORM_SHARE = 0.05
FAQ_TEMPERING = 1.0
FAQ_PLANNED_BUDGET_SHARE = 0.25
FAQ_BUDGET_GRID_STEP = 0.025


def sigmoid(logits):
    return 1.0 / (1.0 + np.exp(-logits))


def fit_factor_model(history, rank, weight_decay, observed):
    rng = np.random.default_rng(FACTOR_SEED)
    models, tasks = history.shape
    model_factors = rng.standard_normal((models, rank))
    task_factors = rng.standard_normal((tasks, rank))
    labels = np.nan_to_num(history)
    count = observed.sum()
    moments = [[np.zeros_like(model_factors), np.zeros_like(model_factors)],
               [np.zeros_like(task_factors), np.zeros_like(task_factors)]]
    for epoch in range(1, FACTOR_EPOCHS + 1):
        residual = (sigmoid(model_factors @ task_factors.T) - labels) * observed / count
        gradients = (residual @ task_factors, residual.T @ model_factors)
        for parameter, gradient, (first, second) in zip((model_factors, task_factors), gradients, moments, strict=True):
            parameter *= 1 - FACTOR_LEARNING_RATE * weight_decay
            first *= 0.9
            first += 0.1 * gradient
            second *= 0.999
            second += 0.001 * gradient * gradient
            parameter -= FACTOR_LEARNING_RATE * (first / (1 - 0.9 ** epoch)) / (
                np.sqrt(second / (1 - 0.999 ** epoch)) + 1e-8)
    return model_factors, task_factors


def select_factor_prior(history):
    observed = ~np.isnan(history)
    holdout = observed & (np.random.default_rng(FACTOR_SEED).random(history.shape) < FACTOR_HOLDOUT_SHARE)
    training = observed & ~holdout
    labels = history[holdout]
    scored = []
    for rank in FACTOR_RANKS:
        for weight_decay in FACTOR_WEIGHT_DECAYS:
            model_factors, task_factors = fit_factor_model(history, rank, weight_decay, training)
            accuracy = float(np.mean(((model_factors @ task_factors.T)[holdout] > 0) == (labels > 0.5)))
            scored.append((accuracy, rank, weight_decay))
    best = max(accuracy for accuracy, _, _ in scored)
    tolerance = math.sqrt(best * (1 - best) / len(labels))
    _, rank, weight_decay = min((entry for entry in scored if entry[0] >= best - tolerance),
                                key=lambda entry: (entry[1], -entry[2]))
    model_factors, task_factors = fit_factor_model(history, rank, weight_decay, observed)
    return {"task_factors": task_factors, "mean": model_factors.mean(axis=0),
            "covariance": np.cov(model_factors.T), "rank": rank, "weight_decay": weight_decay}


@lru_cache(maxsize=1)
def helm_families():
    return json.loads((HELM_DIRECTORY / "scores.json").read_text())["families"]


def helm_history(round_table):
    families = helm_families()
    round_models = {round_table["parent_id"], *round_table["candidate_ids"]}
    history = {}
    for target, tasks in round_table["task_ids"].items():
        rows = families[round_table[f"{target}_family"]]
        history[target] = np.array([[rows[model].get(task, np.nan) for task in tasks]
                                    for model in sorted(rows) if model not in round_models], dtype=float)
    return history


def factor_priors(round_table, predictions=None, factor_cache=None):
    history = predictions if predictions is not None else helm_history(round_table)
    priors = {}
    for target, matrix in history.items():
        cached = Path(factor_cache) / f"{round_table['round']}-{target}.npz" if factor_cache else None
        if cached is not None and cached.exists():
            with np.load(cached) as stored:
                priors[target] = {name: stored[name] for name in stored.files}
            continue
        priors[target] = select_factor_prior(np.asarray(matrix, dtype=float))
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cached, **priors[target])
    return priors


class FactorPosterior:
    def __init__(self, prior, values):
        self.task_factors = prior["task_factors"]
        self.mean = np.array(prior["mean"], dtype=float)
        self.covariance = np.array(prior["covariance"], dtype=float).reshape(len(self.mean), len(self.mean))
        self.values = values
        self.known = np.full(len(values), np.nan)
        self.model_probability = np.clip(sigmoid(self.task_factors @ self.mean), 1e-12, 1 - 1e-12)
        self.probability = self.model_probability.copy()

    def observe(self, index):
        value = self.values[index]
        if not np.isnan(self.known[index]):
            return value
        weight = self.model_probability[index] * (1 - self.model_probability[index])
        factor = self.task_factors[index]
        spread = self.covariance @ factor
        self.covariance -= weight * np.outer(spread, spread) / (1 + weight * factor @ spread)
        self.covariance = (self.covariance + self.covariance.T) / 2
        self.mean += self.covariance @ ((value - self.model_probability[index]) * factor)
        self.known[index] = value
        self.model_probability = np.clip(sigmoid(self.task_factors @ self.mean), 1e-12, 1 - 1e-12)
        self.probability = np.where(np.isnan(self.known), self.model_probability, self.known)
        return value

    @property
    def lowest(self):
        return np.where(np.isnan(self.known), 0.0, self.known)

    @property
    def highest(self):
        return np.where(np.isnan(self.known), 1.0, self.known)


class PairedView:
    def __init__(self, candidate, parent):
        candidate_probability, parent_probability = candidate.probability, parent.probability
        self.prediction = candidate_probability - parent_probability
        self.up = candidate_probability * (1 - parent_probability)
        self.down = (1 - candidate_probability) * parent_probability
        self.variance = candidate_probability * (1 - candidate_probability) + parent_probability * (
            1 - parent_probability)
        self.lowest = candidate.lowest - parent.highest
        self.highest = candidate.highest - parent.lowest

    def expected_absolute_residual(self):
        still = 1 - self.up - self.down
        return (self.up * np.abs(1 - self.prediction) + self.down * np.abs(-1 - self.prediction)
                + still * np.abs(self.prediction))


class RoundState:
    def __init__(self, round_table, scores, priors):
        self.candidates = list(round_table["candidate_ids"])
        self.targets = list(round_table["task_ids"])
        self.sizes = {target: len(round_table["task_ids"][target]) for target in self.targets}
        self.needed = requirements(round_table)
        self.posteriors = {(program, target): FactorPosterior(priors[target],
                                                              np.asarray(scores[program][target], dtype=float))
                           for program in [None, *self.candidates] for target in self.targets}
        self.cells = 0

    def read(self, program, target, index):
        posterior = self.posteriors[program, target]
        self.cells += int(np.isnan(posterior.known[index]))
        return posterior.observe(index)

    def paired_difference(self, candidate, target, index):
        return self.read(candidate, target, index) - self.read(None, target, index)

    def view(self, candidate, target):
        return PairedView(self.posteriors[candidate, target], self.posteriors[None, target])


class TotalDecision:
    def __init__(self, size, needed):
        self.totals = np.arange(-size, size + 1)
        self.grid = self.totals / size
        self.needed = needed
        self.alive = np.ones(len(self.totals), dtype=bool)
        self.feasible = np.ones(len(self.totals), dtype=bool)

    def restrict(self, lowest_total, highest_total):
        self.feasible &= (self.totals >= lowest_total - 1e-9) & (self.totals <= highest_total + 1e-9)

    def plausible(self):
        joint = self.alive & self.feasible
        return joint if joint.any() else self.feasible

    @property
    def verdict(self):
        plausible = self.totals[self.plausible()]
        if plausible.min() >= self.needed:
            return "at_least"
        if plausible.max() < self.needed:
            return "below"
        return None


class HsuShekharBetting(TotalDecision):
    def __init__(self, state, candidate, target, level, rng):
        super().__init__(state.sizes[target], state.needed[target])
        self.state, self.candidate, self.target, self.rng = state, candidate, target, rng
        self.log_threshold = math.log(1 / level)
        self.log_wealth = np.zeros(len(self.totals))
        self.draws = 0
        self.horizon = state.sizes[target]

    @property
    def exhausted(self):
        return self.draws >= self.horizon

    def step(self):
        size = self.state.sizes[self.target]
        view = self.state.view(self.candidate, self.target)
        center = view.prediction.mean()
        residuals = np.concatenate([1 - view.prediction, -view.prediction, -1 - view.prediction])
        weights = np.concatenate([view.up, 1 - view.up - view.down, view.down]) / size
        bins = np.clip(((residuals + 2) / 4 * BET_ATOM_BINS).astype(int), 0, BET_ATOM_BINS - 1)
        mass = np.bincount(bins, weights, BET_ATOM_BINS)
        present = mass > 1e-15
        atoms = np.bincount(bins, weights * residuals, BET_ATOM_BINS)[present] / mass[present]
        mass = mass[present]
        live = np.flatnonzero(self.alive)
        offset = center - self.grid[live]
        smallest = offset + (view.lowest - view.prediction).min()
        largest = offset + (view.highest - view.prediction).max()
        upper_bet = np.where(smallest < 0, BET_RANGE_SHRINK / np.maximum(-smallest, 1e-12), UNBOUNDED_BET)
        lower_bet = np.where(largest > 0, -BET_RANGE_SHRINK / np.maximum(largest, 1e-12), -UNBOUNDED_BET)
        outcomes = offset[:, None] + atoms[None, :]
        bet = np.clip((outcomes * mass).sum(axis=1) / np.maximum((outcomes ** 2 * mass).sum(axis=1), 1e-12),
                      lower_bet, upper_bet)
        for _ in range(BET_NEWTON_STEPS):
            ratio = outcomes / (1 + bet[:, None] * outcomes)
            slope = (ratio * mass).sum(axis=1)
            curvature = (ratio ** 2 * mass).sum(axis=1)
            bet = np.clip(bet + slope / np.maximum(curvature, 1e-12), lower_bet, upper_bet)
        index = int(self.rng.integers(size))
        difference = self.state.paired_difference(self.candidate, self.target, index)
        estimate = center + difference - view.prediction[index]
        self.log_wealth[live] += np.log1p(bet * (estimate - self.grid[live]))
        self.alive[live] &= self.log_wealth[live] < self.log_threshold
        self.draws += 1
        settled = self.state.view(self.candidate, self.target)
        self.restrict(settled.lowest.sum(), settled.highest.sum())


class CeleusEProcess(TotalDecision):
    def __init__(self, state, candidate, target, level, rng):
        super().__init__(state.sizes[target], state.needed[target])
        self.state, self.candidate, self.target, self.rng = state, candidate, target, rng
        self.log_threshold = math.log(1 / level)
        self.onsbet_numerator = 2 * math.log(2 / level)
        self.remaining = np.ones(state.sizes[target], dtype=bool)
        self.observed_sum = 0.0
        self.log_wealth_upper = np.zeros(len(self.totals))
        self.log_wealth_lower = np.zeros(len(self.totals))
        self.squared_deviation = np.zeros(len(self.totals))
        self.draws = 0

    @property
    def exhausted(self):
        return not self.remaining.any()

    def sampling_distribution(self, view, remaining):
        size = self.state.sizes[self.target]
        floor = CELEUS_BETA_MIN / size
        magnitude = view.expected_absolute_residual()[remaining]
        if len(remaining) * floor >= 1 or magnitude.sum() < 1e-12:
            return np.full(len(remaining), 1 / len(remaining))
        return floor + (1 - len(remaining) * floor) * magnitude / magnitude.sum()

    def step(self):
        size = self.state.sizes[self.target]
        view = self.state.view(self.candidate, self.target)
        remaining = np.flatnonzero(self.remaining)
        probabilities = self.sampling_distribution(view, remaining)
        plug_in = (self.observed_sum + view.prediction[remaining].sum()) / size
        lower_bound = plug_in + ((view.lowest - view.prediction)[remaining] / (size * probabilities)).min()
        upper_bound = plug_in + ((view.highest - view.prediction)[remaining] / (size * probabilities)).max()
        pick = int(self.rng.choice(len(remaining), p=probabilities))
        index = remaining[pick]
        difference = self.state.paired_difference(self.candidate, self.target, index)
        estimate = plug_in + (difference - view.prediction[index]) / (size * probabilities[pick])
        self.remaining[index] = False
        self.observed_sum += difference
        self.draws += 1
        scale = upper_bound - lower_bound
        if scale > 1e-12:
            self.update_confidence_sequence(estimate, lower_bound, scale)
        settled = self.state.view(self.candidate, self.target)
        unread = self.remaining
        self.restrict(self.observed_sum + settled.lowest[unread].sum(), self.observed_sum + settled.highest[unread].sum())

    def update_confidence_sequence(self, estimate, lower_bound, scale):
        scaled_estimate = (estimate - lower_bound) / scale
        scaled_grid = (self.grid - lower_bound) / scale
        self.alive &= (scaled_grid >= 0) & (scaled_grid <= 1)
        variance = np.maximum((0.25 + self.squared_deviation) / self.draws, 1e-6)
        onsbet = np.sqrt(self.onsbet_numerator / (variance * self.draws * math.log(self.draws + 1)))
        bet_upper = np.minimum(onsbet, 1 / (np.maximum(scaled_grid, 1e-10) + CELEUS_CAP_OFFSET))
        bet_lower = np.minimum(onsbet, 1 / (np.maximum(1 - scaled_grid, 1e-10) + CELEUS_CAP_OFFSET))
        deviation = scaled_estimate - scaled_grid
        with np.errstate(divide="ignore", invalid="ignore"):
            self.log_wealth_upper += np.where(1 + bet_upper * deviation > 0,
                                              np.log(np.maximum(1 + bet_upper * deviation, 1e-300)), -np.inf)
            self.log_wealth_lower += np.where(1 - bet_lower * deviation > 0,
                                              np.log(np.maximum(1 - bet_lower * deviation, 1e-300)), -np.inf)
        hedged = np.logaddexp(math.log(CELEUS_HEDGE_WEIGHT) + self.log_wealth_upper,
                              math.log(1 - CELEUS_HEDGE_WEIGHT) + self.log_wealth_lower)
        self.alive &= hedged < self.log_threshold
        self.squared_deviation += deviation ** 2


def run_sequential(process_type, round_table, scores, alpha, seed, budget, predictions, factor_cache):
    state = RoundState(round_table, scores, factor_priors(round_table, predictions, factor_cache))
    rng = np.random.default_rng(seed)
    level = alpha / (len(state.candidates) * len(state.targets))
    processes = {(candidate, target): process_type(state, candidate, target, level, rng)
                 for candidate in state.candidates for target in state.targets}
    excluded = set()
    while True:
        for candidate in state.candidates:
            if candidate in excluded:
                continue
            verdicts = [processes[candidate, target].verdict for target in state.targets]
            if all(verdict == "at_least" for verdict in verdicts):
                return {"terminal": "accept", "accepted": candidate, "cells": state.cells}
            if "below" in verdicts:
                excluded.add(candidate)
        active = [candidate for candidate in state.candidates if candidate not in excluded]
        if not active:
            return {"terminal": "none_better", "accepted": None, "cells": state.cells}
        steps = {(candidate, target) for candidate in active for target in state.targets
                 if not processes[candidate, target].exhausted and processes[candidate, target].verdict is None}
        if not steps or state.cells + 2 > budget:
            return {"terminal": "unresolved", "accepted": None, "cells": state.cells}
        target = min({target for _, target in steps}, key=lambda name: min(
            processes[candidate, name].draws for candidate in active if (candidate, name) in steps) / state.sizes[name])
        for candidate in active:
            if (candidate, target) in steps:
                processes[candidate, target].step()


def hsu_shekhar(round_table, scores, alpha, seed, budget, predictions=None, factor_cache=None):
    return run_sequential(HsuShekharBetting, round_table, scores, alpha, seed, budget, predictions, factor_cache)


def celeus(round_table, scores, alpha, seed, budget, predictions=None, factor_cache=None):
    return run_sequential(CeleusEProcess, round_table, scores, alpha, seed, budget, predictions, factor_cache)


class ProActiveInference:
    def __init__(self, state, candidate, target, level, rng):
        self.state, self.candidate, self.target, self.rng = state, candidate, target, rng
        self.size = state.sizes[target]
        self.critical = norm.ppf(1 - level / 2)
        self.estimate_sum = 0.0
        self.squared_correction_sum = 0.0
        self.weighted_outcome_sum = 0.0
        self.prediction_sums = []

    def step(self):
        view = self.state.view(self.candidate, self.target)
        spread = np.sqrt(view.variance)
        oracle = spread / spread.sum() if spread.sum() > 1e-12 else np.full(self.size, 1 / self.size)
        tempered = oracle ** FAQ_TEMPERING
        probabilities = FAQ_UNIFORM_SHARE / self.size + (1 - FAQ_UNIFORM_SHARE) * tempered / tempered.sum()
        index = int(self.rng.choice(self.size, p=probabilities))
        difference = self.state.paired_difference(self.candidate, self.target, index)
        prediction_sum = view.prediction.sum()
        correction = (difference - view.prediction[index]) / probabilities[index]
        self.estimate_sum += prediction_sum + correction
        self.squared_correction_sum += correction ** 2
        self.weighted_outcome_sum += difference / probabilities[index]
        self.prediction_sums.append(prediction_sum)

    def verdict(self):
        draws = len(self.prediction_sums)
        if draws == 0:
            return None
        mean_total = self.estimate_sum / draws
        centered = self.weighted_outcome_sum / draws - np.asarray(self.prediction_sums)
        variance = max(self.squared_correction_sum / draws - (centered ** 2).sum() / draws, 0.0)
        half_width = self.critical * math.sqrt(variance / draws)
        view = self.state.view(self.candidate, self.target)
        lower = max(mean_total - half_width, view.lowest.sum())
        upper = min(mean_total + half_width, view.highest.sum())
        needed = self.state.needed[self.target]
        if lower >= needed:
            return "at_least"
        if upper < needed:
            return "below"
        return None


def run_faq(round_table, scores, alpha, seed, budget, predictions, factor_cache, checkpoints):
    state = RoundState(round_table, scores, factor_priors(round_table, predictions, factor_cache))
    rng = np.random.default_rng(seed)
    level = alpha / (len(state.candidates) * len(state.targets))
    excluded = 0
    for candidate in state.candidates:
        verdicts = []
        for target in state.targets:
            process = ProActiveInference(state, candidate, target, level, rng)
            verdict = None
            for checkpoint in checkpoints(state.sizes[target]):
                while len(process.prediction_sums) < checkpoint and state.cells + 2 <= budget:
                    process.step()
                verdict = process.verdict()
                if verdict is not None:
                    break
            verdicts.append(verdict)
            if verdict == "below":
                break
        if "below" in verdicts:
            excluded += 1
        elif all(verdict == "at_least" for verdict in verdicts):
            return {"terminal": "accept", "accepted": candidate, "cells": state.cells}
    terminal = "none_better" if excluded == len(state.candidates) else "unresolved"
    return {"terminal": terminal, "accepted": None, "cells": state.cells}


def planned_checkpoint(size):
    return [math.ceil(FAQ_PLANNED_BUDGET_SHARE * size)]


def first_certifying_checkpoints(size):
    steps = round(1 / FAQ_BUDGET_GRID_STEP)
    return [math.ceil(size * step / steps) for step in range(1, steps + 1)]


def faq(round_table, scores, alpha, seed, budget, predictions=None, factor_cache=None):
    return run_faq(round_table, scores, alpha, seed, budget, predictions, factor_cache, planned_checkpoint)


def faq_first_certifying_budget(round_table, scores, alpha, seed, budget, predictions=None, factor_cache=None):
    return run_faq(round_table, scores, alpha, seed, budget, predictions, factor_cache, first_certifying_checkpoints)


METHODS = {
    "hsu_shekhar": hsu_shekhar,
    "celeus": celeus,
    "faq": faq,
    "faq_first_certifying_budget": faq_first_certifying_budget,
}


def qualifying(round_table, scores):
    needed = requirements(round_table)
    return {candidate for candidate in round_table["candidate_ids"]
            if all(sum(scores[candidate][target]) - sum(scores[None][target]) >= needed[target]
                   for target in round_table["task_ids"])}


def parent_keyed_scores(round_table):
    return {None if program == round_table["parent_id"] else program: rows
            for program, rows in round_table["scores"].items()}


def replay_round(arguments):
    round_table, method_name, alpha, seed, factor_cache = arguments
    scores = parent_keyed_scores(round_table)
    budget = (len(round_table["candidate_ids"]) + 1) * sum(len(tasks) for tasks in round_table["task_ids"].values())
    outcome = METHODS[method_name](round_table, scores, alpha, seed, budget, factor_cache=factor_cache)
    truth = qualifying(round_table, scores)
    decided = outcome["terminal"] != "unresolved"
    correct = (outcome["terminal"] == "accept" and outcome["accepted"] in truth) or (
        outcome["terminal"] == "none_better" and not truth)
    return {"round": round_table["round"], "method": method_name, "seed": seed, **outcome,
            "share_read": outcome["cells"] / budget, "decided": decided, "wrong": decided and not correct,
            "qualifying": len(truth)}


def prepare_priors(arguments):
    round_table, factor_cache = arguments
    priors = factor_priors(round_table, factor_cache=factor_cache)
    return round_table["round"], {target: (int(prior["rank"]), float(prior["weight_decay"]))
                                  for target, prior in priors.items()}


def summarize(records):
    summary = {}
    for method in sorted({record["method"] for record in records}):
        rows = [record for record in records if record["method"] == method]
        decided = [row for row in rows if row["decided"]]
        summary[method] = {
            "runs": len(rows),
            "mean_share_read": statistics.fmean(row["share_read"] for row in rows),
            "decision_rate": len(decided) / len(rows),
            "wrong_decision_rate_among_decided": (sum(row["wrong"] for row in decided) / len(decided)
                                                  if decided else None),
            "wrong_decision_rate_all_runs": sum(row["wrong"] for row in rows) / len(rows),
            "terminals": {terminal: sum(row["terminal"] == terminal for row in rows)
                          for terminal in ("accept", "none_better", "unresolved")},
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=Path, default=HELM_DIRECTORY / "rounds.json")
    parser.add_argument("--factor-cache", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--first-seed", type=int, default=20260923)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--methods", nargs="+", choices=sorted(METHODS), default=sorted(METHODS))
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    tables = json.loads(args.rounds.read_text())["rounds"][:args.limit]
    seeds = [args.first_seed + step for step in range(args.seeds)]
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        factor_settings = dict(pool.map(prepare_priors, [(table, str(args.factor_cache)) for table in tables]))
        jobs = [(table, method, args.alpha, seed, str(args.factor_cache))
                for table in tables for method in args.methods for seed in seeds]
        records = list(pool.map(replay_round, jobs, chunksize=1))
    summary = summarize(records)
    args.output.write_text(json.dumps({"schema": "branchcert-eval-baselines-2026-v1", "alpha": args.alpha,
                                       "seeds": seeds, "factor_settings": factor_settings, "summary": summary,
                                       "records": records}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
