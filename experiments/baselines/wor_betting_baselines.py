import argparse
import concurrent.futures
import functools
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np

from branchcert import (
    FinitePopulationTotal,
    chain_predictions,
    full_table_budget,
    qualifying,
    sigma_certificate,
    sigma_history_certificate,
    uninformed_prediction,
)
from experiments.replays.sigma_history import (
    ROOT,
    chain_paths,
    chain_round,
    helm_predictions,
    helm_round,
    outcome_row,
    provenance,
    summarize,
    summary_by,
    write_json,
)

FIRST_SEED = 20260923
HEDGE_TRUNCATION = 0.5
EMPIRICAL_BERNSTEIN_CAP = 0.5
ALPHA_PRIOR_DRAWS = 100
KELLY_TRUNCATION = 0.5
BOUNDARY = 1e-12
WEALTH_FLOOR = 1e-300


class BettingProcessTotal(FinitePopulationTotal):
    processes = ("up", "down")

    def __init__(self, tasks, alpha, upper_alpha, prediction):
        super().__init__(tasks, alpha, upper_alpha=upper_alpha)
        self.side_information = np.clip((np.asarray(prediction.mean, dtype=float) + 1) / 2, 0, 1)
        self.unread = np.ones(tasks, dtype=bool)
        self.population_mean = (self.totals / tasks + 1) / 2
        self.wealth = {name: np.zeros(len(self.totals)) for name in self.processes}
        if self.one_sided:
            self.bet_log_levels = (math.log(1 / alpha), math.log(1 / upper_alpha))
        else:
            self.bet_log_levels = (math.log(2 / alpha),) * 2
        self.sample_sum = 0.0

    def two_sided_log_wealth(self):
        return np.maximum(self.wealth["up"], self.wealth["down"]) - math.log(2)

    def observe_cell(self, index, difference):
        conditional_mean = (self.totals - self.observed_sum) / (self.tasks - self.count)
        self.feasible &= (conditional_mean >= self.low) & (conditional_mean <= self.high)
        null = (np.clip(conditional_mean, self.low, self.high) - self.low) / (self.high - self.low)
        value = (difference - self.low) / (self.high - self.low)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for name, increment in self.log_increments(index, value, null).items():
                self.wealth[name] += increment
        if self.one_sided:
            self.surviving &= self.wealth["up"] < self.log_threshold
            self.surviving_upper &= self.wealth["down"] < self.upper_log_threshold
        else:
            self.surviving &= self.two_sided_log_wealth() < self.log_threshold
            self.surviving_upper = self.surviving
        self.learn(index, value)
        self.sample_sum += value
        self.unread[index] = False
        self.count += 1
        self.observed_sum += difference
        unread = self.tasks - self.count
        self.feasible &= ((self.totals >= self.observed_sum + self.low * unread)
                          & (self.totals <= self.observed_sum + self.high * unread))

    def learn(self, index, value):
        pass


def safe_log(factor):
    return np.log(np.maximum(factor, WEALTH_FLOOR))


class HedgedCapitalTotal(BettingProcessTotal):
    def __init__(self, tasks, alpha, upper_alpha, prediction):
        super().__init__(tasks, alpha, upper_alpha, prediction)
        self.squared_deviation_sum = 0.25

    def plug_in_bet(self, log_level):
        step = self.count + 1
        variance = self.squared_deviation_sum / step
        return math.sqrt(2 * log_level / (variance * step * math.log(step + 1)))

    def log_increments(self, index, value, null):
        up_level, down_level = self.bet_log_levels
        up = np.minimum(self.plug_in_bet(up_level), HEDGE_TRUNCATION / null)
        down = np.minimum(self.plug_in_bet(down_level), HEDGE_TRUNCATION / (1 - null))
        return {"up": safe_log(1 + up * (value - null)), "down": safe_log(1 - down * (value - null))}

    def two_sided_log_wealth(self):
        return np.logaddexp(self.wealth["up"], self.wealth["down"]) - math.log(2)

    def learn(self, index, value):
        step = self.count + 1
        running_mean = (0.5 + self.sample_sum + value) / (step + 1)
        self.squared_deviation_sum += (value - running_mean) ** 2


class EmpiricalBernsteinTotal(BettingProcessTotal):
    def __init__(self, tasks, alpha, upper_alpha, prediction):
        super().__init__(tasks, alpha, upper_alpha, prediction)
        self.squared_deviation_sum = 0.25
        self.estimate_numerator = 0.0
        self.estimate_denominator = 0.0
        self.estimate = 0.5

    @staticmethod
    def psi(bet):
        return (-math.log1p(-bet) - bet) / 4

    def plug_in_bet(self, log_level):
        step = self.count + 1
        variance = self.squared_deviation_sum / step
        return min(math.sqrt(2 * log_level / (variance * step * math.log(step + 1))), EMPIRICAL_BERNSTEIN_CAP)

    def log_increments(self, index, value, null):
        penalty = 4 * (value - self.estimate) ** 2
        up_level, down_level = self.bet_log_levels
        up, down = self.plug_in_bet(up_level), self.plug_in_bet(down_level)
        return {"up": up * (value - null) - penalty * self.psi(up),
                "down": down * (null - value) - penalty * self.psi(down)}

    def learn(self, index, value):
        step = self.count + 1
        self.estimate_numerator += value + self.sample_sum / (self.tasks - step + 1)
        self.estimate_denominator += 1 + (step - 1) / (self.tasks - step + 1)
        self.estimate = self.estimate_numerator / self.estimate_denominator
        self.squared_deviation_sum += (value - self.estimate) ** 2


class AlphaMartingaleTotal(BettingProcessTotal):
    prior = "half"

    def __init__(self, tasks, alpha, upper_alpha, prediction):
        super().__init__(tasks, alpha, upper_alpha, prediction)
        if self.prior == "half":
            self.up_prior = np.full(len(self.totals), 0.5)
            self.down_prior = np.full(len(self.totals), 0.5)
        elif self.prior == "adaptive":
            self.up_prior = (1 + self.population_mean) / 2
            self.down_prior = (2 - self.population_mean) / 2
        else:
            history_mean = float(self.side_information.mean())
            self.up_prior = np.full(len(self.totals), history_mean)
            self.down_prior = np.full(len(self.totals), 1 - history_mean)

    def shrink_trunc_factor(self, value, null, prior, population_mean, sample_sum):
        step = self.count + 1
        weight = ALPHA_PRIOR_DRAWS + step - 1
        offset = np.maximum(prior - population_mean, 0) / 2 / math.sqrt(weight)
        estimate = np.minimum(np.maximum((ALPHA_PRIOR_DRAWS * prior + sample_sum) / weight, null + offset), 1)
        null = np.clip(null, BOUNDARY, 1 - BOUNDARY)
        bet = (estimate - null) / (null * (1 - null))
        return safe_log(1 + bet * (value - null))

    def log_increments(self, index, value, null):
        return {"up": self.shrink_trunc_factor(value, null, self.up_prior, self.population_mean, self.sample_sum),
                "down": self.shrink_trunc_factor(1 - value, 1 - null, self.down_prior, 1 - self.population_mean,
                                                 self.count - self.sample_sum)}


class AdaptivePriorAlphaTotal(AlphaMartingaleTotal):
    prior = "adaptive"


class HistoryPriorAlphaTotal(AlphaMartingaleTotal):
    prior = "history"


class ControlVariateTotal(BettingProcessTotal):
    processes = ("up", "down", "signed")

    def __init__(self, tasks, alpha, upper_alpha, prediction):
        super().__init__(tasks, alpha, upper_alpha, prediction)
        size = len(self.totals)
        self.payoff_sum = np.zeros(size)
        self.payoff_square_sum = np.zeros(size)
        self.cross_sum = np.zeros(size)
        self.control_square_sum = 0.0
        self.pending = None

    def two_sided_log_wealth(self):
        return self.wealth["signed"]

    def log_increments(self, index, value, null):
        scale = (self.tasks - self.count) / self.tasks
        remaining = self.side_information[self.unread]
        control_mean = remaining.mean()
        control = self.side_information[index] - control_mean
        coefficient = (np.clip(-self.cross_sum / self.control_square_sum, -1, 1) if self.control_square_sum > 0
                       else np.zeros(len(self.totals)))
        centered = scale * (value - null)
        payoff = centered + coefficient * control
        spread = np.stack([coefficient * (remaining.min() - control_mean), coefficient * (remaining.max() - control_mean)])
        lowest = -scale * null + spread.min(axis=0)
        highest = scale * (1 - null) + spread.max(axis=0)
        kelly = np.where(self.payoff_square_sum > 0, self.payoff_sum / np.maximum(self.payoff_square_sum, BOUNDARY), 0)
        bet = np.clip(kelly, -KELLY_TRUNCATION / np.maximum(highest, BOUNDARY),
                      KELLY_TRUNCATION / np.maximum(-lowest, BOUNDARY))
        self.pending = (centered, control, payoff)
        return {"signed": safe_log(1 + bet * payoff), "up": safe_log(1 + np.maximum(bet, 0) * payoff),
                "down": safe_log(1 + np.minimum(bet, 0) * payoff)}

    def learn(self, index, value):
        centered, control, payoff = self.pending
        self.payoff_sum += payoff
        self.payoff_square_sum += payoff ** 2
        self.cross_sum += centered * control
        self.control_square_sum += control ** 2


CONFIDENCE_SEQUENCES = {
    "branchcert": {"process": None, "history": False},
    "branchcert_h": {"process": None, "history": True},
    "wsr_hedged": {"process": HedgedCapitalTotal, "history": False},
    "wsr_empirical_bernstein": {"process": EmpiricalBernsteinTotal, "history": False},
    "alpha_half": {"process": AlphaMartingaleTotal, "history": False},
    "alpha_adaptive": {"process": AdaptivePriorAlphaTotal, "history": False},
    "alpha_h": {"process": HistoryPriorAlphaTotal, "history": True},
    "shekhar": {"process": ControlVariateTotal, "history": False},
    "shekhar_h": {"process": ControlVariateTotal, "history": True},
}

WRAPPERS = {
    "branchcert": {"one_sided": True, "lazy_parent": True},
    "bonferroni": {"one_sided": False, "lazy_parent": True},
    "bonferroni_eager_parent": {"one_sided": False, "lazy_parent": False},
}

METHODS = {f"{sequence}+{wrapper}": (sequence, wrapper) for sequence in CONFIDENCE_SEQUENCES for wrapper in WRAPPERS}

HEADLINE_METHODS = {
    "branchcert_h+branchcert": "BranchCert-Sigma+H (reference)",
    "branchcert+branchcert": "BranchCert-Sigma (reference)",
    "branchcert_h+bonferroni_eager_parent": "BranchCert CS with Bonferroni wrapper and eager parent row",
    "branchcert+bonferroni_eager_parent": "BranchCert CS without history, Bonferroni wrapper, eager parent row",
    "wsr_hedged+bonferroni_eager_parent": "Waudby-Smith and Ramdas WoR hedged capital, Bonferroni, eager parent",
    "wsr_empirical_bernstein+bonferroni_eager_parent": "Waudby-Smith and Ramdas 2020 WoR empirical Bernstein, "
                                                       "Bonferroni, eager parent",
    "alpha_h+bonferroni_eager_parent": "ALPHA shrink-trunc with history prior, Bonferroni, eager parent",
    "shekhar_h+bonferroni_eager_parent": "Shekhar et al. control-variate WoR betting, Bonferroni, eager parent",
    "wsr_hedged+branchcert": "WoR hedged capital with BranchCert set-level accounting",
    "alpha_h+branchcert": "ALPHA with BranchCert set-level accounting",
    "shekhar_h+branchcert": "Shekhar et al. with BranchCert set-level accounting",
}

DEFINITIONS = {
    "method": "'<confidence sequence>+<wrapper>'; every method runs sigma_certificate.sigma_certificate with the "
              "same shared reading order per target (seeded random.Random), the same parent cache and first-read "
              "billing, the same exact-interval fallback (exact range, parent-row tightening), and the same "
              "leader and step selection; only the per-comparison row total and the wrapper options differ",
    "wrappers": {
        "branchcert": "one-sided intersection-union levels: lower alpha/(2K) per candidate-target, upper "
                      "alpha/(2Q) per candidate-target, lazy parent row completed at half the target",
        "bonferroni": "two-sided alpha/(K Q) per candidate-target, lazy parent row",
        "bonferroni_eager_parent": "two-sided alpha/(K Q) per candidate-target, full parent row read first",
    },
    "confidence_sequences": {
        "branchcert": "sigma_certificate.FinitePopulationTotal, wide bets, fixed-fraction mixture",
        "branchcert_h": "sigma_history.ResidualFinitePopulationTotal (BranchCert-Sigma+H, shrinkage 1)",
        "wsr_hedged": "Waudby-Smith and Ramdas hedged capital WoR CS, Theorem 4 of arXiv 2010.09686, predictable "
                      "plug-in bets (26) truncated at c/m_t and c/(1-m_t), c = 1/2, theta = 1/2",
        "wsr_empirical_bernstein": "Waudby-Smith and Ramdas NeurIPS 2020 (arXiv 2006.04347) Theorem 3.2 WoR "
                                   "empirical-Bernstein supermartingale with the predictable plug-in bets (3.13) "
                                   "and the WoR mean estimator (3.1)",
        "alpha_half": "ALPHA (Stark, arXiv 2201.02707) eq. (6) with the shrink-trunc estimator (14), eta_0 = 1/2",
        "alpha_adaptive": "ALPHA with the paper's fully adaptive eta_0 = (u + mu)/2",
        "alpha_h": "ALPHA with eta_0 the mean of the frozen history predictor on the [0, 1] scale",
        "shekhar": "Shekhar, Xu, Lipton, Liang, Ramdas (arXiv 2305.06884) wealth process with ApproxKelly bets, "
                   "uniform weights, no side information (beta_t U_t = 0)",
        "shekhar_h": "Shekhar et al. with the Section 4 control variate U_t = S(I_t) - mean of S over unread tasks, "
                     "S the frozen history predictor, predictable beta_t in [-1, 1]",
    },
    "share": "cells / ((candidates + 1) * total tasks), as sigma_history.outcome_row",
    "decided": "terminal accept or none_better",
    "wrong": "accept outside the complete-table qualifying set, or none_better with a nonempty qualifying set",
}

DEVIATIONS = [
    "Attribution: the NeurIPS 2020 paper (refs key waudbysmith2020wor, arXiv 2006.04347) gives the "
    "prior-posterior-ratio CS for binary data, a Hoeffding-type and an empirical-Bernstein-type WoR "
    "supermartingale (Theorems 3.1 and 3.2); the hedged capital WoR betting CS with predictable plug-in bets is "
    "Theorem 4 of the companion paper arXiv 2010.09686 (JRSSB 2024). Both are run: wsr_hedged is the betting CS "
    "and wsr_empirical_bernstein is the NeurIPS 2020 Theorem 3.2 CS.",
    "Scale: paired differences in {-1, 0, 1} map to x = (d + 1)/2 in [0, 1]; the grid of population totals, the "
    "WoR conditional null mean m_t = (N m - sum of read x)/(N - t + 1) and the exact-range fallback are those of "
    "sigma_certificate.FinitePopulationTotal.",
    "wsr_hedged: the two-sided test uses the convex combination M = (K+ + K-)/2 < 1/alpha, which Theorem 4 and "
    "Theorem 3 of arXiv 2010.09686 state is valid and tighter than max(theta K+, (1 - theta) K-). Under the "
    "BranchCert wrapper K+ and K- run alone at their one-sided levels and the plug-in bet uses log(1/alpha_side) "
    "in place of log(2/alpha).",
    "wsr_empirical_bernstein: the variance proxy sigma_t^2 = (1/4 + sum (x_i - mu_i)^2)/(t + 1) of the paper's "
    "fixed-time recipe is used inside the time-uniform bet (3.13), mu_i being the WoR estimator (3.1) with mu_0 = "
    "1/2; the two-sided CS is the union of the two one-sided bounds at alpha/2 each, as in the theorem.",
    "ALPHA: d = 100 (the setting the paper reports best for polling audits with many non-votes, the analogue of "
    "tied paired cells), epsilon_i = c/sqrt(d + i - 1) with c = max(eta_0 - m, 0)/2 for the null population mean "
    "m, eta_i capped at u = 1 as in (14). ALPHA is a one-sided test; the lower-total side runs it on 1 - x with "
    "prior 1 - eta_0, and the Bonferroni wrapper splits alpha/(K Q) equally between the two sides.",
    "ALPHA with history (alpha_h): eta_0 is the mean over the target's tasks of the frozen history prediction of "
    "the paired difference, mapped to [0, 1]; the paper sets eta_0 from reported results. Without a history "
    "predictor (ToolFailBench) alpha_h equals alpha_half.",
    "Shekhar et al.: weights are uniform (pi(i) = 1/N) because the certified quantity is an unweighted total, so "
    "their prop-M sampling is uniform sampling and the shared random reading order is a uniform WoR draw; "
    "prop-MS sampling is not used because every method must share the scheduler. Z_t - mu_t(m) = ((N - t + 1)/N)"
    "(x_t - m_t). ApproxKelly bets lambda_t = A_{t-1}/V_{t-1} (zero at t = 1) are truncated so that "
    "1 + lambda_t y >= 1/2 over the support of y_t = Z_t + beta_t U_t - mu_t(m), the paper leaving the "
    "predictable factor c_t free. The two-sided CS is the paper's single signed wealth process at 1/alpha; the "
    "BranchCert wrapper splits it into the positive-part and negative-part bet processes at the one-sided levels.",
    "Side information: the history predictor is the BranchCert-Sigma+H predictor (sigma_history.helm_predictions "
    "on HELM Lite, sigma_history.chain_predictions from each method's own earlier purchases on chains, none on "
    "ToolFailBench), used as S(i) = (prediction + 1)/2 for shekhar_h and as eta_0 for alpha_h.",
    "Set-level decision for every method is sigma_certificate's: ACCEPT when a candidate's lower bounds clear every "
    "target requirement, the candidate excluded when an upper bound falls below a requirement, NONE BETTER when "
    "every candidate is excluded, unresolved at the full-table budget.",
]


def process_row_total(process, predictions, sizes):
    def row_total(candidate, target, lower_level, upper_level):
        prediction = predictions.get(candidate, {}).get(target) or uninformed_prediction(sizes[target])
        return process(sizes[target], lower_level, upper_level, prediction)
    return row_total


def run_method(name, table, scores, alpha, seed, predictions, paid=None, programs=None):
    sequence, wrapper = METHODS[name]
    budget = full_table_budget(table)
    options = {**WRAPPERS[wrapper], "paid": paid, "programs": programs}
    process = CONFIDENCE_SEQUENCES[sequence]["process"]
    if sequence == "branchcert":
        return sigma_certificate(table, scores, alpha, seed, budget, wide=True, trace=True, **options)
    if sequence == "branchcert_h":
        return sigma_history_certificate(table, scores, predictions, alpha, seed, budget, **options)
    sizes = {target: len(tasks) for target, tasks in table["task_ids"].items()}
    row_total = process_row_total(process, predictions if CONFIDENCE_SEQUENCES[sequence]["history"] else {}, sizes)
    return sigma_certificate(table, scores, alpha, seed, budget, wide=True, row_total=row_total, trace=True,
                             **options)


def record(name, label, seed, table, truth, result, **extra):
    row = outcome_row(name, label, seed, table, truth, result, **extra)
    row["wrong_accept"] = row["terminal"] == "accept" and row["accepted"] not in truth
    row["wrong_none_better"] = row["terminal"] == "none_better" and bool(truth)
    return row


TABLES = {}


def load_rounds(path):
    TABLES.clear()
    TABLES.update(enumerate(json.loads(Path(path).read_text())["rounds"]))


@functools.lru_cache(maxsize=4)
def scores_json(path):
    return json.loads(Path(path).read_text())


@functools.lru_cache(maxsize=32)
def round_predictions(index, scores_path):
    table = TABLES[index]
    if scores_path and "required_family" in table:
        return helm_predictions(table, scores_json(scores_path))
    return {}


def table_run(arguments):
    index, seed, alpha, methods, scores_path = arguments
    table = TABLES[index]
    scores = helm_round(table)
    truth = qualifying(table, scores)
    predictions = round_predictions(index, scores_path)
    rows = []
    for name in methods:
        started = time.time()
        result = run_method(name, table, scores, alpha, seed, predictions)
        rows.append(record(name, table["round"], seed, table, truth, result, alpha=alpha, round=table["round"],
                           seconds=time.time() - started))
    return rows


def chain_trajectory(arguments):
    path, order_seed, methods = arguments
    chain = json.loads(Path(path).read_text())
    name = Path(path).stem
    caches = {method: set() for method in methods}
    rows = []
    for index, current in enumerate(chain["rounds"]):
        table, scores, programs = chain_round(chain, index)
        truth = qualifying(table, scores)
        seed = 1_000_003 * order_seed + 7919 * current["round"] + len(name)
        label = f"{name}-r{current['round']}"
        for method in methods:
            paid = frozenset(caches[method])
            history = CONFIDENCE_SEQUENCES[METHODS[method][0]]["history"]
            predictions = chain_predictions(chain, index, paid=paid) if history else {}
            started = time.time()
            result = run_method(method, table, scores, current["alpha"], seed, predictions, paid, programs)
            rows.append(record(method, label, order_seed, table, truth, result, protocol="main", chain=name,
                               round=current["round"], alpha=current["alpha"], seconds=time.time() - started))
            caches[method] |= result["purchased"]
    return rows


def pool_rows(function, jobs, workers, initializer=None, initargs=()):
    rows, started = [], time.time()
    with concurrent.futures.ProcessPoolExecutor(workers, initializer=initializer, initargs=initargs) as pool:
        futures = [pool.submit(function, job) for job in jobs]
        for done, future in enumerate(concurrent.futures.as_completed(futures), 1):
            rows.extend(future.result())
            print(f"{done}/{len(futures)} jobs {time.time() - started:.0f}s", flush=True)
    return rows


def headline(summaries):
    return {name: {"label": label, "mean_share": summaries[name]["mean_share"],
                   "decision_rate": summaries[name]["decision_rate"], "wrong": summaries[name]["wrong"],
                   "runs": summaries[name]["runs"]}
            for name, label in HEADLINE_METHODS.items() if name in summaries}


def ingredient_contrasts(summaries):
    share = {name: value["mean_share"] for name, value in summaries.items()}
    contrasts = {}
    for sequence in CONFIDENCE_SEQUENCES:
        eager, lazy, branchcert = (share.get(f"{sequence}+{wrapper}") for wrapper in
                                   ("bonferroni_eager_parent", "bonferroni", "branchcert"))
        if None not in (eager, lazy, branchcert):
            contrasts[sequence] = {"lazy_parent_row_saving": 1 - lazy / eager,
                                   "one_sided_allocation_saving_given_lazy_parent": 1 - branchcert / lazy,
                                   "full_set_level_saving": 1 - branchcert / eager}
    for wrapper in WRAPPERS:
        reference = share.get(f"branchcert_h+{wrapper}")
        if reference is not None:
            contrasts[f"share_ratio_to_branchcert_h+{wrapper}"] = {
                sequence: share[f"{sequence}+{wrapper}"] / reference for sequence in CONFIDENCE_SEQUENCES
                if f"{sequence}+{wrapper}" in share}
    return contrasts


def with_error_split(rows, summaries, *keys):
    for name, summary in summaries.items():
        chosen = [row for row in rows if " ".join(str(row[key]) for key in keys) == name]
        summary["wrong_accept"] = sum(row["wrong_accept"] for row in chosen)
        summary["wrong_none_better"] = sum(row["wrong_none_better"] for row in chosen)
        summary["mean_seconds"] = sum(row["seconds"] for row in chosen) / len(chosen)
    return summaries


def study_rows(records, tables):
    rows = []
    for table in tables:
        truth = qualifying(table, helm_round(table))
        runs_of = [record for record in records if record["label"] == table["round"]]
        row = {"round": table["round"], "cells": full_table_budget(table), "candidates": len(table["candidate_ids"]),
               "qualifying": len(truth)}
        for method in dict.fromkeys(record["method"] for record in runs_of):
            runs = [record for record in runs_of if record["method"] == method]
            decided = [run for run in runs if run["decided"]]
            row[method] = {"median_cells": statistics.median(run["cells"] for run in runs),
                           "decision_rate": len(decided) / len(runs),
                           "agreement_rate": (sum(not run["wrong"] for run in decided) / len(decided)
                                              if decided else None),
                           "terminals": sorted({run["terminal"] for run in runs}), "seeds": len(runs)}
        rows.append(row)
    return rows


REPORT_KEYS = {"schema", "generated_utc", "git_revision", "definitions", "deviations", "by_alpha", "overall",
               "records", "alpha", "rows", "runtime_seconds"}


def report(schema, rows, extra, tables=None):
    by_alpha = {}
    for alpha in sorted({row["alpha"] for row in rows}) if "chain" not in rows[0] else [None]:
        chosen = [row for row in rows if alpha is None or row["alpha"] == alpha]
        summaries = with_error_split(chosen, summary_by(chosen, "method"), "method")
        block = by_alpha["chain_alpha" if alpha is None else str(alpha)] = {
            "methods": summaries, "headline": headline(summaries), "ingredient_contrasts": ingredient_contrasts(
                summaries), "per_round": summary_by(chosen, "label", "method")}
        if tables is not None:
            block["rows"] = study_rows(chosen, tables)
    payload = {"schema": schema, **provenance(), **extra, "definitions": DEFINITIONS, "deviations": DEVIATIONS,
               "by_alpha": by_alpha}
    if tables is not None and "0.05" in by_alpha:
        payload.update(alpha=0.05, rows=by_alpha["0.05"]["rows"])
    return {**payload, "overall": summarize(rows), "records": rows}


def main():
    parser = argparse.ArgumentParser(description="Without-replacement betting confidence sequences plugged into "
                                                 "the BranchCert-Sigma scheduler, cache and fallback.")
    commands = parser.add_subparsers(dest="command", required=True)
    tables = commands.add_parser("tables")
    tables.add_argument("--rounds", type=Path, default=ROOT / "data/helm-lite/rounds.json")
    tables.add_argument("--scores", type=Path)
    tables.add_argument("--alphas", nargs="+", type=float, default=[0.05])
    tables.add_argument("--seeds", type=int, default=16)
    tables.add_argument("--limit", type=int)
    chains = commands.add_parser("chains")
    chains.add_argument("--directory", type=Path, default=ROOT / "artifacts/results/sigma-chain")
    chains.add_argument("--pattern", default="v3-math35-n1500*-s0[1-6].json")
    chains.add_argument("--seeds", type=int, default=8)
    for command in (tables, chains):
        command.add_argument("output", type=Path)
        command.add_argument("--methods", nargs="+", choices=sorted(METHODS), default=list(METHODS))
        command.add_argument("--workers", type=int, default=8)
    resummarize = commands.add_parser("resummarize")
    resummarize.add_argument("records", type=Path)
    resummarize.add_argument("output", type=Path)
    resummarize.add_argument("--rounds", type=Path)
    args = parser.parse_args()
    started = time.time()
    if args.command == "resummarize":
        previous = json.loads(args.records.read_text())
        extra = {key: value for key, value in previous.items() if key not in REPORT_KEYS}
        extra.update(records_generated_utc=previous["generated_utc"], runtime_seconds=previous["runtime_seconds"])
        if args.rounds:
            load_rounds(args.rounds)
        tables = [TABLES[index] for index in sorted(TABLES)][:previous.get("rounds")] if args.rounds else None
        write_json(args.output, report(previous["schema"], previous["records"], extra, tables))
        return
    if args.command == "tables":
        load_rounds(args.rounds)
        indices = list(TABLES)[:args.limit]
        scores_path = str(args.scores) if args.scores else None
        jobs = [(index, FIRST_SEED + step, alpha, args.methods, scores_path) for alpha in args.alphas
                for index in indices for step in range(args.seeds)]
        rows = pool_rows(table_run, jobs, args.workers, load_rounds, (args.rounds,))
        extra = {"rounds_file": str(args.rounds.relative_to(ROOT)) if args.rounds.is_relative_to(ROOT)
                 else str(args.rounds), "history": scores_path is not None, "alphas": args.alphas,
                 "orders_per_round": args.seeds, "rounds": len(indices)}
        payload = report("branchcert-wor-betting-baselines-tables-v1", rows, extra,
                         [TABLES[index] for index in indices])
    else:
        paths = chain_paths(args.directory, args.pattern)
        jobs = [(str(path), order_seed, [method]) for method in args.methods for path in paths
                for order_seed in range(args.seeds)]
        rows = pool_rows(chain_trajectory, jobs, args.workers)
        extra = {"chains": {path.stem: len(json.loads(path.read_text())["rounds"]) for path in paths},
                 "orders_per_round": args.seeds,
                 "protocol": "every method starts each chain from an empty cache and pays each cell on first "
                             "read; history methods predict round r from the cells that method bought earlier"}
        payload = report("branchcert-wor-betting-baselines-chains-v1", rows, extra)
    payload["runtime_seconds"] = time.time() - started
    write_json(args.output, payload)
    for alpha, block in payload["by_alpha"].items():
        for name, value in block["methods"].items():
            print(f"{alpha} {name:48s} share={value['mean_share']:.4f} decided={value['decision_rate']:.3f} "
                  f"wrong={value['wrong']} runs={value['runs']} sec={value['mean_seconds']:.2f}")


if __name__ == "__main__":
    main()
