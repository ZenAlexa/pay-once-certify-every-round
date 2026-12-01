"""BranchCert-Sigma+H (Section 4.2, Theorem 2): bets on the residuals of a prediction fixed from the paid history."""

from collections import defaultdict, namedtuple

import numpy as np

from .sigma import BETTING_FRACTIONS, FinitePopulationTotal, sigma_certificate

TaskPrediction = namedtuple("TaskPrediction", ["mean", "low", "high"])
TaskPrediction.__doc__ = "Per-task arrays of a row: the prediction p of each paired difference and its range [a, c]."

WIDE_BET_FLOOR = 0.05


def uninformed_prediction(tasks):
    """p = 0 and the range [-1, 1] on every task, which recovers BranchCert-Sigma."""
    return TaskPrediction(np.zeros(tasks), -np.ones(tasks), np.ones(tasks))


class ResidualFinitePopulationTotal(FinitePopulationTotal):
    """The confidence sequence of eq. 4: bets on the residuals of a frozen TaskPrediction of the row."""

    def __init__(self, prediction, alpha, fractions=BETTING_FRACTIONS, exact_range=True, upper_alpha=None,
                 wide=False, shrinkages=(1.0,), without_replacement=True):
        super().__init__(len(prediction.mean), alpha, without_replacement, fractions, exact_range,
                         upper_alpha=upper_alpha, wide=wide)
        self.prediction = TaskPrediction(*(np.asarray(values, dtype=float) for values in prediction))
        self.shrinkages = np.asarray(shrinkages, dtype=float)[:, None, None]
        self.unread = np.ones(self.tasks, dtype=bool)
        self.log_wealth = np.zeros((2 * self.shrinkages.size * len(self.fractions), len(self.totals)))

    def residual_bets(self, residual_mean, residual_low, residual_high):
        fractions = self.fractions[None]
        if self.wide:
            up = fractions / np.maximum(residual_mean - residual_low, WIDE_BET_FLOOR)
            down = fractions / np.maximum(residual_high - residual_mean, WIDE_BET_FLOOR)
        else:
            up = down = np.broadcast_to(fractions / (residual_high - residual_low),
                                        (self.shrinkages.size, len(self.fractions), len(self.totals)))
        return up, down

    def observe_cell(self, index, difference):
        if not self.prediction.low[index] <= difference <= self.prediction.high[index]:
            raise ValueError(f"paired difference {difference} at task {index} lies outside the declared range "
                             f"[{self.prediction.low[index]}, {self.prediction.high[index]}]")
        if self.without_replacement:
            unread = self.tasks - self.count
            mean, low, high = (values[self.unread] for values in self.prediction)
            conditional_mean = (self.totals - self.observed_sum) / unread
            self.feasible &= (conditional_mean >= self.low) & (conditional_mean <= self.high)
        else:
            mean, low, high = self.prediction
            conditional_mean = self.totals / self.tasks
        conditional_mean = np.clip(conditional_mean, self.low, self.high)
        residual_mean = conditional_mean - self.shrinkages * mean.mean()
        residual_low = (low - self.shrinkages * mean).min(axis=-1, keepdims=True)
        residual_high = (high - self.shrinkages * mean).max(axis=-1, keepdims=True)
        increment = difference - self.shrinkages * self.prediction.mean[index] - residual_mean
        up, down = self.residual_bets(residual_mean, residual_low, residual_high)
        self.log_wealth += np.concatenate([np.log1p(up * increment).reshape(-1, len(self.totals)),
                                           np.log1p(-down * increment).reshape(-1, len(self.totals))])
        half = len(self.log_wealth) // 2
        if self.one_sided:
            self.surviving &= self.mixture(self.log_wealth[:half]) < self.log_threshold
            self.surviving_upper &= self.mixture(self.log_wealth[half:]) < self.upper_log_threshold
        else:
            self.surviving &= self.mixture(self.log_wealth) < self.log_threshold
            self.surviving_upper = self.surviving
        self.unread[index] = False
        self.count += 1
        self.observed_sum += difference
        if self.exact_range:
            unread = self.tasks - self.count
            self.feasible &= ((self.totals >= self.observed_sum + self.low * unread)
                              & (self.totals <= self.observed_sum + self.high * unread))


def sigma_history_certificate(round_table, scores, predictions, alpha=0.05, seed=None, budget=None, adaptive=False,
                              exact_range=True, fractions=BETTING_FRACTIONS, shuffle=True, one_sided=True, wide=True,
                              lazy_parent=True, completion=0.5, accept_share=0.5, shrinkages=(1.0,),
                              without_replacement=True, paid=None, programs=None, orders=None):
    """BranchCert-Sigma+H for one round. The defaults are the configuration of the paper.

    Takes the arguments of `sigma_certificate` and `predictions[candidate][target]`, a TaskPrediction fixed from the
    paid history before the round; a missing entry is uninformed. Every range must contain its paired difference, and
    a read outside it raises ValueError. Returns what `sigma_certificate` returns with trace=True.
    """
    sizes = {target: len(tasks) for target, tasks in round_table["task_ids"].items()}

    def row_total(candidate, target, lower_level, upper_level):
        prediction = predictions.get(candidate, {}).get(target) or uninformed_prediction(sizes[target])
        return ResidualFinitePopulationTotal(prediction, lower_level, fractions, exact_range, upper_alpha=upper_level,
                                             wide=wide, shrinkages=shrinkages,
                                             without_replacement=without_replacement)

    return sigma_certificate(round_table, scores, alpha, seed, budget, adaptive=adaptive, exact_range=exact_range,
                             fractions=fractions, shuffle=shuffle, one_sided=one_sided, wide=wide,
                             lazy_parent=lazy_parent, completion=completion, accept_share=accept_share,
                             row_total=row_total, paid=paid, programs=programs, orders=orders, trace=True)


def chain_row(bits, indices=None):
    row = np.array([int(bit) for bit in bits], dtype=float)
    if indices is None:
        return row, np.ones(len(row), dtype=bool)
    seen = np.zeros(len(row), dtype=bool)
    seen[list(indices)] = True
    return np.where(seen, row, np.nan), seen


def paid_indices(paid):
    grouped = defaultdict(list)
    for program_hash, target, index in paid:
        grouped[program_hash, target].append(index)
    return grouped


def chain_predictions(chain_record, round_index, paid=None, prior_strength=2.0):
    """The chain predictor of eq. 3 for round `round_index` of a recorded chain.

    p is the difficulty of a task over the programs read on it in earlier rounds, shrunk toward their mean score with
    the pseudo-count kappa = `prior_strength`, minus the paid parent score; a task without a paid parent cell keeps
    p = 0 and the range [-1, 1]. `paid` holds the (program, target, task index) cells a run paid for, and None reads
    every cell of the earlier rounds.
    """
    rounds = chain_record["rounds"]
    current = rounds[round_index]
    targets = list(current["requirements"])
    bought = None if paid is None else paid_indices(paid)
    history = {}
    for earlier in rounds[:round_index]:
        names = {"parent": earlier["parent_hash"], **earlier["candidate_hashes"]}
        for program, program_hash in names.items():
            for target in targets:
                indices = None if bought is None else bought.get((program_hash, target), [])
                row, seen = chain_row(earlier["table"][program][target], indices)
                stored = history.setdefault((program_hash, target), (np.full(len(row), np.nan),
                                                                     np.zeros(len(row), dtype=bool)))
                stored[0][seen] = row[seen]
                stored[1][:] |= seen
    predictions = {candidate: {} for candidate in current["candidate_hashes"]}
    for target in targets:
        tasks = len(current["table"]["parent"][target])
        stacked = [values for (program_hash, name), values in history.items() if name == target]
        if not stacked:
            continue
        values = np.array([row for row, _ in stacked])
        seen = np.array([mask for _, mask in stacked])
        counts = seen.sum(axis=0)
        overall = np.nansum(values) / max(seen.sum(), 1)
        difficulty = (np.nansum(values, axis=0) + prior_strength * overall) / (counts + prior_strength)
        parent_row, parent_seen = history.get((current["parent_hash"], target),
                                              (np.full(tasks, np.nan), np.zeros(tasks, dtype=bool)))
        mean = np.where(parent_seen, difficulty - np.nan_to_num(parent_row), 0.0)
        low = np.where(parent_seen, -np.nan_to_num(parent_row), -1.0)
        high = np.where(parent_seen, 1.0 - np.nan_to_num(parent_row), 1.0)
        for candidate in current["candidate_hashes"]:
            predictions[candidate][target] = TaskPrediction(mean, low, high)
    return predictions
