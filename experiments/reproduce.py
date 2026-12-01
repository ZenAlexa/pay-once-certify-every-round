"""Recompute every reported table and in-text number of BranchCert from the compact result records.

Writes one JSON document keyed by paper artifact and, with --expected, compares it value by value.
"""

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "artifacts/results"
CHAIN_ROUNDS = 8
HISTORY_METHOD = "sigma_h_read_history"
DECIDED_TERMINALS = ("certified_child", "supply_absent", "accept", "none_better", "leader_named")
DEDUPLICATION_RULES = ("majority_vote_deduped", "single_read_deduped")
GRANITE_CELL_AUDITS = {round_id: f"distinct-cell-accounting-granite-round{round_id}.json" for round_id in (1, 2, 3, 4)}
PROPOSAL_BUDGET_FILE = "budget-candidate-quality-four-sources.json"
ROUND_OF_BIRTH = {
    "d06405034bd8dd304ec8d46b56d18adf51a1f7473044013a06824c6c01372eaa": "Round 1",
    "0ea755c69385d12797bf93039e715b5be0e3c3cfc72ffeabdef09c037a028f60": "Round 2",
    "f2910a0abd98e5a431139b8e41d14dcd2455f5630e4ba97eb1987f1319a8da93": "Round 3",
    "b7c7fd87a257d43d750aca66568b58152c9d1c566c10ffe84e0aba329c6fdc1f": "Round 4",
}
PRESELECTED_CANDIDATE = {
    "Round 1": "1626ae3bae4da90e8e692de6fd9981df43f3f069a83be0d6f01de3aa94e5dad1",
    "Round 2": "10a4d6c83a891c943f8f1c2fcb73ebef10f544478b1ea59e56dc6d60b311f5ac",
    "Round 3": "da9575694075c987688eaa352232565597d24ee0b2611340d920974313ed90a7",
    "Round 4": "eb0df48e8ee0df0cf0d6f20e7e88e0044601e41543a795bfb82eebb3b5497b94",
}


def read_result(name):
    return json.loads((RESULTS / name).read_text())


def rounded(value, digits):
    return float(Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP))


def fixed(value, digits):
    """The number as the paper prints it with Python's fixed-point formatting."""
    return float(f"{value:.{digits}f}")


def deduplicated_terminal(audit):
    terminals = {audit["certificate_decision_sensitivity"][rule]["decision"]["terminal"] for rule in DEDUPLICATION_RULES}
    if len(terminals) != 1:
        raise ValueError("majority vote and single read disagree")
    return terminals.pop()


def cell_audits():
    return {round_id: read_result(name) for round_id, name in GRANITE_CELL_AUDITS.items()}


def live_episodes():
    episodes = {}
    for name in ("live-allocation-first-cohort.json", "live-allocation-positive-complete.json"):
        for episode in read_result(name)["episodes"]:
            if episode["acquisition_status"] == "complete":
                episodes[ROUND_OF_BIRTH[episode["source_birth_id"]], episode["schedule"]] = {
                    "budget": episode["acquisition_budget"], "rollouts": episode["attempted_physical_cells"],
                    "terminal": episode["certificate"]["terminal"]}
    return episodes


def admission():
    """Appendix E.5 text: distinct cells per rule on the two live Granite rounds and the Qwen3.5-9B matrix."""
    live = live_episodes()
    audits = cell_audits()
    matrix = read_result("offline-baselines-round04-qwen35.json")
    offline = {row["method"]: row for row in matrix["results"]}
    keep = {row["round"]: row for row in read_result("keep-better-granite.json")["rows"]}
    rules = ("paired", "two_gate", "keep_better", "anytime_valid_gate", "successive_halving", "lucb_control",
             "halfspace", "child_first", "incumbent_first", "prefix_commitment")
    rows = {}
    for key in rules:
        row = {}
        for round_id in (3, 4):
            name = f"Round {round_id}"
            if key == "paired":
                audit = audits[round_id]
                row[f"round{round_id}_cells"] = audit["shared_accounting_cost"]["distinct_cells"]
                row[f"round{round_id}_decided"] = deduplicated_terminal(audit) != "defer"
                continue
            entry = keep.get(round_id) if key == "keep_better" else live.get((name, key))
            if entry is not None:
                row[f"round{round_id}_cells"] = entry["rollouts"]
                row[f"round{round_id}_decided"] = entry.get("decided", entry.get("terminal") in ("accept", "none_better"))
            row[f"round{round_id}_budget"] = live[name, "prefix_commitment"]["budget"]
        if key in offline:
            entry = offline[key]
            row["matrix_cells"] = fixed(entry["rollouts"], 0)
            row["matrix_decides_percent"] = fixed(100 * entry["decision_rate"], 0)
            agreement = entry.get("agreement_rate")
            row["matrix_agrees_percent"] = None if agreement is None else fixed(100 * agreement, 0)
        rows[key] = row
    return {"matrix_budget": matrix["budget"], "rules": rows}


def supply():
    """Appendix D.3 text: candidate supply per Granite round and the paired proposal-budget intervention."""
    record = read_result(PROPOSAL_BUDGET_FILE)
    budgets = sorted(int(budget) for budget in record["budgets"])
    rounds, totals = {}, {budget: Counter() for budget in budgets}
    for birth in record["births"]:
        name = ROUND_OF_BIRTH[birth["source_study"]["source_birth_id"]]
        rounds[name] = {"candidates": birth["distinct_children"],
                        "improve_percent": rounded(100 * birth["distinct_child_eligibility"]["eligible"]
                                                   / birth["distinct_children"], 0)}
        for slot in birth["source_slots"]:
            totals[slot["budget"]]["qualifying"] += bool(slot["eligible"])
            totals[slot["budget"]]["valid_edits"] += slot["slot_disposition"] == "valid_edit"
            totals[slot["budget"]]["truncated"] += slot.get("finish_reason") == "length"
    budget_rows = {}
    for budget in budgets:
        slots = record["budgets"][str(budget)]["planned_source_slots"]
        budget_rows[str(budget)] = {"slots": slots, **{f"{field}_percent": rounded(100 * totals[budget][field] / slots, 0)
                                                        for field in ("valid_edits", "qualifying", "truncated")}}
    return {"rounds": rounds,
            "all_candidates": record["distinct_children"],
            "all_improve_percent": rounded(100 * record["distinct_child_eligibility"]["eligible"]
                                           / record["distinct_children"], 0),
            "output_budgets": budget_rows}


def gates():
    """Figure 6 (Appendix E.7): the fixed-batch paired test on each Granite round."""
    audits = cell_audits()
    eligibility = {}
    for birth in read_result(PROPOSAL_BUDGET_FILE)["births"]:
        for slot in birth["source_slots"]:
            if slot["evaluation_kind"] == "candidate":
                eligibility.setdefault(slot["state_sha256"], slot["eligible"])
    rows = {}
    for round_id, audit in sorted(audits.items()):
        raw = audit["certificate_decision_sensitivity"]["raw_reported"]
        rows[f"round{round_id}"] = {
            "distinct_cells": audit["shared_accounting_cost"]["distinct_cells"],
            "rollouts": audit["shared_accounting_cost"]["attempted_physical_calls"],
            "control_pairs": raw["observations"]["control"]["pairs"],
            "required_pairs": raw["observations"]["required"]["pairs"],
            "duplication_factor": fixed(audit["shared_accounting_cost"]["duplication_factor"], 1),
            "unsettled_cells": audit["determinism_precondition_audit"]["flip_cells"],
            "required_positive_pairs": raw["observations"]["required"]["positive"],
            "required_negative_pairs": raw["observations"]["required"]["negative"],
            "drawn_pairs_terminal": raw["decision"]["terminal"],
            "per_cell_terminal": deduplicated_terminal(audit),
            "preselected_candidate_improves": eligibility[PRESELECTED_CANDIDATE[f"Round {round_id}"]],
        }
    return rows


def budget_sweep():
    """Table 13 (Appendix E.5): every rule at four budget fractions on the five complete tables."""
    tables = {}
    for entry in read_result("offline-baselines-budget-sweep.json")["tables"]:
        blocks = {}
        for block in entry["budgets"]:
            blocks[str(block["budget"])] = {
                key: {"cells": fixed(result["rollouts"], 0),
                      "decided": result["terminal"] in DECIDED_TERMINALS,
                      "decides_percent": fixed(100 * result.get("decision_rate", 0), 0),
                      "agrees_percent": None if result.get("agreement_rate") is None
                      else fixed(100 * result["agreement_rate"], 0)}
                for key, result in block["results"].items()}
        tables[f"{entry['task_model'].split('-')[0]}-R{entry['round']}"] = {
            "candidates": entry["candidates"], "qualifying": entry["qualifying"], "cells": entry["cells"],
            "budgets": blocks}
    return tables


def degraded():
    """Appendix E.5 text: degraded conditions replayed on two complete tables."""
    output = {}
    for name in ("degraded-candidates-round04-qwen35.json", "degraded-candidates-round03-granite42.json"):
        record = read_result(name)
        rows = [{"expected": row["expected"], "observed": row["observed"], "cells": row["cost"]["cells"],
                 "matches_expected": row["matches_expected"]}
                for group in ("evidence_missing", "cost_overrun", "order_violating") for row in record["groups"][group]]
        output[name.removesuffix(".json")] = {"baseline_cells": record["baseline"]["cells"],
                                              "baseline_terminal": record["baseline"]["terminal"], "rows": rows}
    return output


def confirmation():
    """Section 5.5 and Appendix E.9 text: live paired re-execution and fresh held-out gains."""
    rounds = {record["method"]: record for record in read_result("sigma-chain/fixed-round-live-20260925.json")["methods"]}
    holdout = read_result("sigma-chain-fresh-heldout-20260925.json")
    required = [chain["final_against_noop"]["required"]["success_delta_points"] for chain in holdout["chains"]]
    control = [chain["final_against_noop"]["control"]["success_delta_points"] for chain in holdout["chains"]]
    numbers = {"fresh_tasks_per_target": holdout["protocol"]["fresh_tasks_per_target"],
               "fresh_required_mean_gain_points": fixed(statistics.fmean(required), 1),
               "fresh_control_mean_change_points": fixed(statistics.fmean(control), 1),
               "fresh_required_largest_gain_points": fixed(max(required), 1),
               "fresh_chains_gaining": sum(gain > 0 for gain in required), "fresh_chains": len(required),
               "physical_cells": rounds["sigma"]["physical_cells"]}
    for method in ("sigma", "sigma_h"):
        numbers[method] = {"rescored_cells": rounds[method]["raw_rescored_cells"],
                           "score_mismatches": len(rounds[method]["regenerated_score_differences"]),
                           "certificate_cells": rounds[method]["certificate_cells"]}
    return numbers


def run_summary(runs):
    decided = [run for run in runs if run["decided"]]
    return {"median_cells": statistics.median(run["cells"] for run in runs), "decision_rate": len(decided) / len(runs),
            "agreement_rate": (sum(not run["wrong"] for run in decided) / len(decided)) if decided else None,
            "seeds": len(runs)}


def slice_wise_round_summaries(records, alpha=0.05):
    """Slice-wise incumbent fallback counts as undecided; read costs stay as recorded."""
    grouped = defaultdict(list)
    for record in records:
        if record["method"] == "slice_wise" and record["alpha"] == alpha:
            if record["terminal"] == "none_better":
                record = {**record, "terminal": "unresolved", "decided": False, "wrong_none_better": False}
            grouped[record["round"]].append(record)
    summaries = {}
    for name, runs in grouped.items():
        decided = [run for run in runs if run["decided"]]
        correct = sum(not (run["wrong_accept"] or run["wrong_none_better"]) for run in decided)
        summaries[name] = {"median_cells": statistics.median(run["cells"] for run in runs),
                           "decision_rate": len(decided) / len(runs),
                           "agreement_rate": correct / len(decided) if decided else None,
                           "terminals": sorted({run["terminal"] for run in runs}), "seeds": len(runs)}
    return summaries


def slice_wise_level_summaries(records):
    """Slice-wise runs at every saved level with the incumbent fallback counted as undecided."""
    grouped = defaultdict(list)
    for record in records:
        if record["method"] == "slice_wise":
            if record["terminal"] == "none_better":
                record = {**record, "terminal": "unresolved", "decided": False, "wrong_none_better": False}
            grouped[record["alpha"]].append(record)
    summaries = {}
    for alpha, runs in sorted(grouped.items()):
        wrong_accept = sum(run["wrong_accept"] for run in runs)
        wrong_none_better = sum(run["wrong_none_better"] for run in runs)
        summaries[str(alpha)] = {
            "runs": len(runs), "mean_share_read": statistics.fmean(run["share_read"] for run in runs),
            "share_decided": sum(run["decided"] for run in runs) / len(runs),
            "wrong_accept_rate": wrong_accept / len(runs), "wrong_none_better_rate": wrong_none_better / len(runs),
            "wrong_accept_within_half_alpha": wrong_accept / len(runs) <= alpha / 2,
            "wrong_none_better_within_half_alpha": wrong_none_better / len(runs) <= alpha / 2}
    return summaries


def sigma_summary(rows, key, seeds=1):
    entries = [row[key] for row in rows]
    if key == "parent_first_exact":
        return (statistics.fmean(entry["cells"] / row["cells"] for entry, row in zip(entries, rows, strict=True)),
                statistics.fmean(entry["terminal"] != "unresolved" for entry in entries), 0.0)
    shares = [entry["median_cells"] / row["cells"] for entry, row in zip(entries, rows, strict=True)]
    decided = sum(round(entry["decision_rate"] * entry.get("seeds", seeds)) for entry in entries)
    wrong = sum(round((1 - entry["agreement_rate"]) * entry["decision_rate"] * entry.get("seeds", seeds))
                for entry in entries if entry["agreement_rate"] is not None)
    return (statistics.fmean(shares), statistics.fmean(entry["decision_rate"] for entry in entries),
            wrong / decided if decided else None)


SIGMA_ROWS = ("sigma_history", "sigma", "sigma_without_lazy_parent", "sigma_without_one_sided_levels",
              "sigma_without_wide_bets", "sigma_without_confidence_sequence", "sigma_without_finite_population",
              "sigma_paired_without_parent_row", "sigma_without_row_shuffle", "sigma_without_set_level_correction",
              "parent_first_exact", "wsr_hedged+bonferroni_eager_parent",
              "wsr_empirical_bernstein+bonferroni_eager_parent", "alpha_h+bonferroni_eager_parent",
              "alpha_adaptive+bonferroni_eager_parent", "shekhar_h+bonferroni_eager_parent",
              "branchcert+bonferroni_eager_parent", "branchcert_h+bonferroni_eager_parent", "discern", "slice_wise",
              "celeus", "hsu_shekhar", "av_aivat_asympcs", "av_aivat", "pulse", "faq", "good_arm",
              "one_identification", "tiny_benchmarks", "mince_sized", "successive_halving", "hoeffding_race",
              "paired_iid_betting", "bayesian_stopping")
NATIVE_BASELINES = {"sigma-helm-lite-av-aivat.json": ("av_aivat", "av_aivat_asympcs"),
                    "sigma-helm-lite-best-model-identification.json": ("pulse",),
                    "sigma-helm-lite-bandit-baselines.json": ("good_arm", "one_identification", "tiny_benchmarks",
                                                              "mince_sized")}


def helm_table():
    """Figure 2, Section 5.1 and Table 4: every rule on the HELM Lite rounds at alpha 0.05, plus its cited numbers."""
    study = read_result("sigma-helm-lite-study.json")
    rows = study["rows"]
    slice_wise = slice_wise_round_summaries(read_result("sigma-helm-lite-alpha-sweep.json")["records"])
    grouped = defaultdict(list)
    for record in read_result("sigma-helm-lite-eval-baselines-2026.json")["records"]:
        grouped[record["method"], record["round"]].append(record)
    for record in read_result("sigma-helm-lite-history.json")["records"]:
        if record["method"] == "sigma_h_shrinkage_1":
            grouped["sigma_history", record["label"]].append(record)
    for record in read_result("sigma-wor-betting-tables.json")["records"]:
        grouped[record["method"], record["label"]].append(record)
    natives = {name: {row["round"]: row for row in read_result(name)["rows"]} for name in NATIVE_BASELINES}
    for row in rows:
        row["slice_wise"] = slice_wise[row["round"]]
        for method in ("celeus", "hsu_shekhar", "faq", "sigma_history"):
            row[method] = run_summary(grouped[method, row["round"]])
        for key in SIGMA_ROWS:
            if "+bonferroni" in key:
                row[key] = run_summary(grouped[key, row["round"]])
        for name, methods in NATIVE_BASELINES.items():
            for method in methods:
                row[method] = natives[name][row["round"]][method]
    table = {}
    for key in SIGMA_ROWS:
        share, decides, wrong = sigma_summary(rows, key, study["seeds"])
        table[key] = {"cells_percent": fixed(100 * share, 1),
                      "decides_percent": fixed(100 * decides, 1 if key == "slice_wise" else 0),
                      "wrong_percent": None if wrong is None else fixed(100 * wrong, 1)}
    decided_sigma = sum(round(row["sigma"]["decision_rate"] * study["seeds"]) for row in rows)
    numbers = {"rounds": len(rows), "seeds": study["seeds"], "runs": len(rows) * study["seeds"],
               "sigma_share_percent": fixed(100 * sigma_summary(rows, "sigma")[0], 1),
               "sigma_wrong_runs": round(sigma_summary(rows, "sigma", study["seeds"])[2] * decided_sigma)}
    return {"rules": table, "numbers": numbers}


def saving_over_exact():
    """Figure 5: median saving of BranchCert-Sigma over the exact certificate and per-round shares read."""
    cells = defaultdict(list)
    sweep_rows = read_result("sigma-helm-lite-difficulty-sweep.json")["rows"]
    for row in sweep_rows:
        selection, gain = row["round"].split("-")[-2:]
        cells[selection, int(gain[1:])].append(100 * (1 - row["sigma"]["median_cells"] / row["parent_first_exact"]["cells"]))
    rows = read_result("sigma-helm-lite-study.json")["rows"]
    return {"difficulty_sweep_rounds": len(sweep_rows),
            "panel_a_median_saving_percent": {f"{selection}-gain-{gain / 100:.2f}": fixed(statistics.median(values), 0)
                                              for (selection, gain), values in sorted(cells.items())},
            "panel_b_sigma_share_percent": sorted(fixed(100 * row["sigma"]["median_cells"] / row["cells"], 1) for row in rows),
            "panel_b_exact_share_percent": sorted(fixed(100 * row["parent_first_exact"]["cells"] / row["cells"], 1)
                                                  for row in rows)}


def live_table():
    """Figure 4 and Table 12: distinct cells on the seven complete live tables (ToolFailBench rounds, Qwen3.5 matrix)."""
    record = read_result("sigma-toolfailbench-study.json")
    rows = {}
    for row in record["rows"]:
        exact, sigma = row["parent_first_exact"]["cells"], round(row["sigma"]["median_cells"])
        gates = {}
        for key in ("discern", "slice_wise"):
            gate = dict(row[key])
            if key == "slice_wise" and "none_better" in gate["terminals"]:
                if not set(gate["terminals"]) <= {"none_better", "unresolved"}:
                    raise ValueError("mixed slice-wise summaries require individual runs")
                gate.update(decision_rate=0.0, agreement_rate=None)
            gates[key] = {"median_cells": round(gate["median_cells"]), "decided": gate["decision_rate"] > 0,
                          "always_agrees": gate["agreement_rate"] == 1}
        rows[row["round"]] = {"cells": row["cells"], "sigma_median_cells": sigma, "parent_first_cells": exact,
                              **gates, "saving_percent": fixed(100 * (1 - sigma / exact), 1)}
    return {"seeds": record["seeds"], "tables": rows}


def order_means(records):
    by_seed = defaultdict(list)
    for record in records:
        by_seed[record["seed"]].append(record["share"])
    return {seed: 100 * statistics.fmean(values) for seed, values in by_seed.items()}


def order_summary(records):
    means = list(order_means(records).values())
    return statistics.fmean(means), statistics.stdev(means) / math.sqrt(len(means))


def saving_of(history_records, sigma_records):
    history, sigma = order_means(history_records), order_means(sigma_records)
    sigma_mean = statistics.fmean(sigma.values())
    ratio = statistics.fmean(history.values()) / sigma_mean
    residuals = [history[seed] - ratio * sigma[seed] for seed in history]
    return 100 * (1 - ratio), 100 * statistics.stdev(residuals) / (sigma_mean * math.sqrt(len(residuals)))


def chain_labels():
    labels = {}
    for name in ("summary-v3-math35-n1500.json", "summary-v3-math35-n1500-t8192.json"):
        labels.update({chain["chain"]: chain for chain in read_result(f"sigma-chain/{name}")["chains"]
                       if len(chain["rounds"]) == CHAIN_ROUNDS})
    return labels


def chains():
    """Table 1 and Figure 3: six self-improvement chains, plus the Section 5.2 numbers."""
    labels = chain_labels()
    history = read_result("sigma-chain-history.json")["records"]
    replayed = defaultdict(set)
    for record in history:
        replayed[record["label"].rsplit("-r", 1)[0]].add(int(record["label"].rsplit("-r", 1)[1]))
    labels = {label: chain for label, chain in labels.items() if replayed[label] >= set(range(1, CHAIN_ROUNDS + 1))}
    runs, shares = defaultdict(list), defaultdict(list)
    for record in history:
        chain, index = record["label"].rsplit("-r", 1)
        if chain in labels:
            runs[record["method"], chain].append(record)
            shares[record["method"], chain, int(index)].append(record["share"])
    for record in read_result("sigma-ablations.json")["chains"]["records"]:
        if record["method"] == "exact_on_sigma_policy" and record["chain"] in labels:
            runs["exact", record["chain"]].append(record)
    methods = ("exact", "sigma", HISTORY_METHOD)
    table, savings, per_chain, rounds = {}, {}, {}, []
    for label, chain in labels.items():
        rounds.extend(chain["rounds"])
        per_chain[label] = {method: order_summary(runs[method, label]) for method in methods}
        savings[label] = saving_of(runs[HISTORY_METHOD, label], runs["sigma", label])
        table[str(chain["chain_seed"])] = {
            "accepted": sum(bool(row["accepted"]) for row in chain["rounds"]),
            **{f"{method}_share_percent": [fixed(value, 1) for value in per_chain[label][method]] for method in methods},
            "saving_percent": [fixed(value, 1) for value in savings[label]],
            "math_first_percent": fixed(100 * chain["rounds"][0]["heldout_parent"]["required"], 1),
            "math_last_percent": fixed(100 * chain["rounds"][-1]["heldout_next_parent"]["required"], 1)}
    pooled_runs = {method: [record for label in labels for record in runs[method, label]] for method in methods}
    table["All"] = {"accepted": sum(bool(row["accepted"]) for row in rounds),
                    **{f"{method}_share_percent": [fixed(value, 1) for value in order_summary(pooled_runs[method])]
                       for method in methods},
                    "saving_percent": [fixed(value, 1) for value in saving_of(pooled_runs[HISTORY_METHOD],
                                                                               pooled_runs["sigma"])],
                    "math_first_percent": fixed(statistics.fmean(100 * chain["rounds"][0]["heldout_parent"]["required"]
                                                                 for chain in labels.values()), 1),
                    "math_last_percent": fixed(statistics.fmean(100 * chain["rounds"][-1]["heldout_next_parent"]["required"]
                                                                for chain in labels.values()), 1)}

    def mean_share(method, indices):
        return statistics.fmean(value for (name, _, index), group in shares.items() for value in group
                                if name == method and index in indices)

    for record in runs_exact_rounds(labels):
        shares["exact", record["chain"], record["round"]].append(record["share"])
    per_round = {str(index): {method: fixed(100 * mean_share(method, {index}), 1) for method in ("exact", "sigma", HISTORY_METHOD)}
                 for index in range(1, CHAIN_ROUNDS + 1)}
    per_chain_round_saving = {
        str(chain["chain_seed"]): {str(index): fixed(100 * (1 - statistics.fmean(shares[HISTORY_METHOD, label, index])
                                                           / statistics.fmean(shares["sigma", label, index])), 1)
                                   for index in range(1, CHAIN_ROUNDS + 1)}
        for label, chain in labels.items()}
    variation = read_result("sigma-chain-variation.json")["prediction_explanatory_power"]
    rank = variation["saving_vs_residual_share"]["residual_variance_share_full_history"]
    weakest = min(labels, key=lambda label: 1 - per_chain[label][HISTORY_METHOD][0] / per_chain[label]["sigma"][0])
    wrong = sum(record["wrong"] for record in history if record["method"] in ("sigma", HISTORY_METHOD)
                and record["label"].rsplit("-r", 1)[0] in labels)
    numbers = {"chains": len(labels), "rounds": len(rounds),
               "orders": len(pooled_runs[HISTORY_METHOD]) // len(rounds),
               "cells_per_round": rounds[0]["complete_cells"],
               "none_better_rounds": sum(not row["accepted"] for row in rounds),
               "history_share_percent": table["All"][f"{HISTORY_METHOD}_share_percent"][0],
               "history_round_one_saving_percent": fixed(100 * (1 - mean_share(HISTORY_METHOD, {1})
                                                               / mean_share("sigma", {1})), 0),
               "history_late_saving_percent": fixed(100 * (1 - mean_share(HISTORY_METHOD, {5, 6, 7, 8})
                                                          / mean_share("sigma", {5, 6, 7, 8})), 1),
               "wrong_runs_sigma_and_history": wrong,
               "spearman_saving_vs_residual_share": fixed(rank["spearman_over_chain_rounds"], 2),
               "spearman_rounds": rank["chain_rounds"],
               "weakest_chain": labels[weakest]["chain_seed"]}
    return {"table": table, "figure3a_mean_share_per_round_percent": per_round,
            "figure3b_saving_per_chain_and_round_percent": per_chain_round_saving,
            "figure3b_mean_saving_per_round_percent": {
                str(index): fixed(statistics.fmean(100 * (1 - statistics.fmean(shares[HISTORY_METHOD, label, index])
                                                          / statistics.fmean(shares["sigma", label, index]))
                                                   for label in labels), 1)
                for index in range(1, CHAIN_ROUNDS + 1)},
            "numbers": numbers}


def runs_exact_rounds(labels):
    return [record for record in read_result("sigma-ablations.json")["chains"]["records"]
            if record["method"] == "exact_on_sigma_policy" and record["chain"] in labels]


ABLATION_ROWS = (
    ("sigma_h_read_history", "sigma_h_shrinkage_1"),
    ("sigma_h_zero_prediction_history_ranges", "sigma_h_shrinkage_0"),
    ("sigma_h_read_history_without_finite_population", "sigma_h_shrinkage_1_without_finite_population"),
    ("sigma_h_read_history_parent_billed_per_candidate", "sigma_h_shrinkage_1_parent_billed_per_candidate"),
    ("sigma", "sigma"),
    ("sigma_parent_billed_per_candidate", "sigma_parent_billed_per_candidate"),
    ("exact_on_sigma_policy", "exact_on_sigma_policy"),
    ("sigma_exact_on_sigma_trace", "sigma_exact_on_sigma_trace"),
)


def summarize_runs(records):
    return {"read_percent": fixed(100 * statistics.fmean(record["share"] for record in records), 1),
            "decides_percent": fixed(100 * statistics.fmean(bool(record["decided"]) for record in records), 0),
            "wrong_runs": sum(bool(record["wrong"]) for record in records), "runs": len(records)}


def ablations():
    """Table 3 and Section 5.4: mechanism ablations on the chains and HELM Lite, paired history and behaviour checks."""
    record = read_result("sigma-ablations.json")
    seen = defaultdict(set)
    for entry in record["chains"]["records"]:
        seen[entry["chain"]].add(entry["round"])
    complete = {chain for chain, rounds in seen.items() if rounds >= set(range(1, CHAIN_ROUNDS + 1))}
    chain_records, helm_records = defaultdict(list), defaultdict(list)
    for entry in record["chains"]["records"]:
        if entry["chain"] in complete:
            chain_records[entry["method"]].append(entry)
    for entry in record["helm"]["records"]:
        helm_records[entry["method"]].append(entry)
    ablation_methods = set(helm_records)
    for entry in read_result("sigma-helm-lite-history.json")["records"]:
        if entry["method"] not in ablation_methods:
            helm_records[entry["method"]].append(entry)
    table = {chain_key: {"chains": summarize_runs(chain_records[chain_key]), "helm": summarize_runs(helm_records[helm_key])}
             for chain_key, helm_key in ABLATION_ROWS}
    wor = {key: summarize_runs(helm_records[key]) for key in ("sigma_without_row_shuffle",
                                                               "sigma_without_set_level_correction")
           if key in helm_records}
    paired = summarize_runs([entry for entry in read_result("sigma-chain-history-paired.json")["records"]
                             if entry["chain"] in complete and entry["method"] == "sigma_h_paired"])
    behaviour = read_result("behaviour-checks.json")
    return {"table": table, "helm_condition_breaks": wor, "paired_history": paired,
            "behaviour_checks": {"holding": behaviour["holding"], "scenarios": behaviour["scenarios"]}}


def alpha_sweep():
    """Table 5 and the level-sweep text: HELM Lite rounds at five levels."""
    sweep = read_result("sigma-helm-lite-alpha-sweep.json")
    summary = dict(sweep["summary"])
    summary["slice_wise"] = slice_wise_level_summaries(sweep["records"])
    levels = {}
    for method in ("sigma", "sigma_history", "celeus", "discern", "hsu_shekhar", "faq", "parent_first_exact",
                   "bayesian_stopping", "successive_halving", "slice_wise"):
        if method in summary:
            levels[method] = {alpha: {"mean_share_read_percent": fixed(100 * entry["mean_share_read"], 1),
                                      "share_decided_percent": fixed(100 * entry["share_decided"], 0),
                                      "larger_wrong_verdict_rate_percent": fixed(100 * max(
                                          entry["wrong_accept_rate"], entry["wrong_none_better_rate"]), 2),
                                      "wrong_accept_within_half_alpha": entry["wrong_accept_within_half_alpha"],
                                      "wrong_none_better_within_half_alpha": entry["wrong_none_better_within_half_alpha"]}
                              for alpha, entry in summary[method].items()}
    alphas = sorted(summary["sigma"], key=float)
    return {"alphas": alphas, "runs_per_level": summary["sigma"][alphas[0]]["runs"], "levels": levels}


def bandit():
    """Table 4: bandit and subset baselines on the HELM Lite rounds."""
    record = read_result("sigma-helm-lite-bandit-baselines.json")
    return {"rounds": len(record["rows"]),
            "rules": {key: {"read_percent": fixed(100 * entry["mean_share_read"], 1),
                            "decides_percent": fixed(100 * entry["decision_rate"], 0),
                            "wrong_percent": fixed(100 * entry["wrong_decision_rate_all_runs"], 1)}
                      for key, entry in record["summary"].items()
                      if key in ("good_arm", "good_arm_lucb", "one_identification", "tiny_benchmarks", "mince",
                                 "mince_sized")}}


def matched_table():
    """Appendix E.5: the matched Qwen3.5-9B table, three stopping outcomes, and the cells two methods buy."""
    record = read_result("complete-table-round04-qwen35.json")
    live = {}
    for name in ("live-allocation-first-cohort.json", "live-allocation-positive-complete.json"):
        for episode in read_result(name)["episodes"]:
            if episode["acquisition_status"] == "complete":
                live[ROUND_OF_BIRTH[episode["source_birth_id"]], episode["schedule"]] = episode
    outcomes = {}
    for round_name, schedule in (("Round 4", "prefix_commitment"), ("Round 3", "prefix_commitment"),
                                 ("Round 3", "child_first")):
        episode = live[round_name, schedule]
        outcomes[f"{round_name}/{schedule}"] = {
            "terminal": episode["certificate"]["terminal"], "cells": episode["attempted_physical_cells"],
            "table_cells": episode["full_table_physical_cells"],
            "certified": len(episode["certificate"]["certified_candidates"])}
    matrix = {row["method"]: row for row in read_result("offline-baselines-round04-qwen35.json")["results"]}
    return {"panel_a_cells": record["cells"], "panel_a_cells_scoring_one": sum(row["value"] for row in record["rows"]),
            "panel_a_candidates": len(record["candidate_ids"]), "panel_b_outcomes": outcomes,
            "panel_c_certificate_cells": matrix["prefix_commitment"]["rollouts"],
            "panel_c_paired_test_cells": read_result(GRANITE_CELL_AUDITS[4])["shared_accounting_cost"]["distinct_cells"]}


def proposal_transitions():
    """Appendix D.3: the 32 proposal slots at the two output budgets."""
    record = read_result(PROPOSAL_BUDGET_FILE)
    budgets = sorted(int(budget) for budget in record["budgets"])
    transitions, per_round = Counter(), {}
    for birth in record["births"]:
        eligibility = {(slot["source_arm"], slot["source_slot"], slot["budget"]): slot for slot in birth["source_slots"]}
        slots = sorted({key[:2] for key in eligibility})
        for arm, index in slots:
            transitions["->".join(str(bool(eligibility[arm, index, budget]["eligible"])) for budget in budgets)] += 1
        per_round[ROUND_OF_BIRTH[birth["source_study"]["source_birth_id"]]] = {
            str(budget): {"valid_edits": sum(slot["slot_disposition"] == "valid_edit" for key, slot in eligibility.items()
                                             if key[2] == budget),
                          "improving": sum(bool(slot["eligible"]) for key, slot in eligibility.items() if key[2] == budget)}
            for budget in budgets}
    return {"budgets": budgets, "improving_transitions_low_to_high": dict(transitions), "per_round": per_round}


def audit_rules(audit):
    rules = {}
    for rule in ("raw_reported", "single_read_deduped", "majority_vote_deduped"):
        entry = audit["certificate_decision_sensitivity"][rule]
        required = entry["observations"]["required"]
        interval = entry["decision"]["intervals"].get("required")
        rules[rule] = {"terminal": entry["decision"]["terminal"], "alpha": fixed(entry["decision"]["alpha"], 4),
                       "pairs": required["pairs"],
                       "positive": required["positive"], "negative": required["negative"],
                       "required_interval": None if interval is None else [fixed(float(value), 3) for value in interval]}
    return rules


def majority_error(rate, repeats):
    return sum(math.comb(repeats, wins) * rate ** wins * (1 - rate) ** (repeats - wins)
               for wins in range(repeats // 2 + 1, repeats + 1))


def smallest_clearing_repeat(error, target=0.05):
    return next(repeats for repeats in range(1, 200, 2) if error(repeats) <= target)


def repeated_read_audits():
    """Figure 6 and the repeated-read audit text of Appendix E.7."""
    rounds = {}
    for round_id, audit in cell_audits().items():
        precondition = audit["determinism_precondition_audit"]
        rounds[f"round{round_id}"] = {
            "distinct_cells": audit["shared_accounting_cost"]["distinct_cells"],
            "unsettled_cells": precondition["flip_cells"], "unsettled_share_percent": fixed(100 * precondition["flip_rate"], 1),
            "first_read_disagrees_with_majority": sum(detail["first_read_disagrees_with_majority"]
                                                      for detail in precondition["flip_cell_detail"].values()),
            "minority_read_shares": sorted(
                fixed(detail["outcome_tally"][str(not detail["majority_outcome"]).lower()] / detail["repeat_count"], 4)
                for detail in precondition["flip_cell_detail"].values()),
            "charging_rules": audit_rules(audit)}
    recovery = read_result("distinct-cell-accounting-cpu22-recovery.json")
    cost = recovery["shared_accounting_cost"]
    raw = recovery["certificate_decision_sensitivity"]["raw_reported"]["observations"]["required"]
    replicates = {}
    for name in ("round03-granite-replicate-repetition-audit.json", "round04-granite-replicate-repetition-audit.json",
                 "round04-replicate-repetition-audit.json"):
        audit = read_result(name)
        schedules = {rule: [(entry["method"], entry["accepted"], entry["rollouts"])
                            for entry in audit["certificate_decision_sensitivity"][rule]["certificate_schedules"]]
                     for rule in ("majority_vote", "single_read")}
        replicates[name.removesuffix(".json")] = {
            "distinct_cells": audit["distinct_cells"], "replicates": audit["replicate_count"],
            "moving_cells": audit["flip_cells"],
            "schedules_agree_under_majority_and_first_read": schedules["majority_vote"] == schedules["single_read"]}
    return {"granite_rounds": rounds,
            "round1_reexecution": {"distinct_cells": cost["distinct_cells"],
                                   "reads_per_cell_min": cost["repeat_count_minimum"],
                                   "reads_per_cell_max": cost["repeat_count_maximum"],
                                   "unsettled_cells": recovery["determinism_precondition_audit"]["flip_cells"],
                                   "required_draws": raw["pairs"], "non_tied_pairs": raw["positive"] + raw["negative"],
                                   "original_stream_non_tied_pairs": sum(
                                       cell_audits()[1]["certificate_decision_sensitivity"]["raw_reported"]
                                       ["observations"]["required"][key] for key in ("positive", "negative")),
                                   "charging_rules": audit_rules(recovery)},
            "complete_table_replicates": replicates,
            "figure10b_first_odd_repeat_count_below_0.05_at_rate_2_over_11": {
                "binomial_table_error": smallest_clearing_repeat(
                    lambda r: 1 - (1 - majority_error(2 / 11, r)) ** max(rounds[k]["distinct_cells"] for k in rounds)),
                "proposition_threshold_r": fixed(math.log(max(rounds[k]["distinct_cells"] for k in rounds) / 0.05)
                                                 / (2 * (0.5 - 2 / 11) ** 2), 2),
                "proposition_bound": smallest_clearing_repeat(
                    lambda r: max(rounds[k]["distinct_cells"] for k in rounds) * math.exp(-2 * r * (0.5 - 2 / 11) ** 2))}}


def finite_model(path):
    """Table 14 and its worked examples, regenerated by enumerate_finite_model_schedules.py."""
    record = json.loads(Path(path).read_text())
    return {"setting_and_budget_pairs": record["setting_and_budget_pairs"],
            "envelope_summary": record["envelope_summary"], "worked_examples": record["worked_examples"]}


def betting_grid():
    study = read_result("sigma-betting-grid.json")["betting"]
    records = defaultdict(list)
    for row in study["records"]:
        records[row["method"]].append(row)
    summary = {}
    for name, rows in records.items():
        method = name.rsplit("_", 1)[0]
        baseline = {(row["label"], row["seed"]): row for row in records[method + "_default"]}
        summary[name] = {
            "runs": len(rows),
            "mean_read_percent": fixed(100 * statistics.fmean(row["share"] for row in rows), 2),
            "paired_change_points": fixed(100 * statistics.fmean(
                row["share"] - baseline[row["label"], row["seed"]]["share"] for row in rows), 2),
            "pooled_cells": sum(row["cells"] for row in rows),
            "wrong": sum(row["wrong"] for row in rows),
            "accept": sum(row["terminal"] == "accept" for row in rows),
            "none_better": sum(row["terminal"] == "none_better" for row in rows),
        }
    return {"grids": study["grids"], "mixture_weights": study["mixture_weights"], "rows": summary}


ARTIFACTS = {
    "betting_grid_sensitivity": betting_grid,
    "helm_lite_rules": helm_table,
    "helm_lite_alpha_sweep": alpha_sweep,
    "helm_lite_bandit_baselines": bandit,
    "self_improvement_chains": chains,
    "mechanism_ablations": ablations,
    "live_tables": live_table,
    "live_reexecution_and_fresh_heldout": confirmation,
    "admission_costs": admission,
    "candidate_supply": supply,
    "fixed_batch_paired_gates": gates,
    "budget_sweep": budget_sweep,
    "degraded_conditions": degraded,
    "helm_lite_saving_over_exact": saving_over_exact,
    "matched_table": matched_table,
    "proposal_transitions": proposal_transitions,
    "repeated_read_audits": repeated_read_audits,
}


def differences(expected, observed, path=""):
    if isinstance(expected, dict) and isinstance(observed, dict):
        found = [f"{path}/{key}: missing" for key in expected.keys() - observed.keys()]
        found += [f"{path}/{key}: unexpected" for key in observed.keys() - expected.keys()]
        for key in expected.keys() & observed.keys():
            found += differences(expected[key], observed[key], f"{path}/{key}")
        return found
    return [] if expected == observed else [f"{path}: expected {expected!r}, got {observed!r}"]


def main():
    global RESULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected", type=Path)
    parser.add_argument("--finite-model", type=Path, required=True,
                        help="output of experiments/replays/enumerate_finite_model_schedules.py")
    args = parser.parse_args()
    RESULTS = args.results_root
    builds = {**ARTIFACTS, "finite_model_schedules": lambda: finite_model(args.finite_model)}
    observed = json.loads(json.dumps({name: build() for name, build in builds.items()}))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(observed, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    if args.expected is None:
        return 0
    expected = json.loads(args.expected.read_text())
    failures = 0
    for name in builds:
        found = differences(expected.get(name), observed[name], name)
        failures += bool(found)
        print(f"{'match' if not found else 'MISMATCH':9} {name}")
        for line in found[:20]:
            print(f"          {line}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
