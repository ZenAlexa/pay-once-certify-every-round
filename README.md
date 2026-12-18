<div align="center">

<h1>Pay Once, Certify Every Round:<br>Anytime-Valid Verdicts for Self-Improving Programs</h1>

[Ziming Wang](https://openreview.net/profile?id=~Ziming_Wang17)<sup>1</sup>&ensp;
[Jingmin Zhu](https://openreview.net/profile?id=~Jingmin_Zhu1)<sup>2</sup>&ensp;
[Yuheng He](https://openreview.net/profile?id=~Yuheng_He7)<sup>3</sup>&ensp;
[Qingyu Yin](https://openreview.net/profile?id=~Qingyu_Yin4)<sup>4</sup>&ensp;
[Xiuyu Li](https://openreview.net/profile?id=~Xiuyu_Li2)<sup>5</sup>

<sup>1</sup>The Hong Kong University of Science and Technology&emsp;<sup>2</sup>Monash University&emsp;<sup>3</sup>Sun Yat-sen University<br><sup>4</sup>National University of Singapore&emsp;<sup>5</sup>Renmin University of China

<a href="https://openreview.net/forum?id=HF7HXJsUGx"><img src="https://img.shields.io/badge/ICLR%202027-Accepted-176B54.svg" alt="Accepted at ICLR 2027"></a>
<a href="https://arxiv.org/abs/2611.41181"><img src="https://img.shields.io/badge/arXiv-2611.41181-b31b1b.svg?logo=arxiv&logoColor=white" alt="arXiv 2611.41181"></a>
<a href="https://github.com/ZenAlexa/pay-once-certify-every-round/actions/workflows/reproduce.yml"><img src="https://github.com/ZenAlexa/pay-once-certify-every-round/actions/workflows/reproduce.yml/badge.svg" alt="reproduce"></a>
<a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.12-3776ab.svg?logo=python&logoColor=white" alt="Python 3.12"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-750014.svg" alt="Code license MIT"></a>
<a href="https://creativecommons.org/licenses/by/4.0/"><img src="https://img.shields.io/badge/records-CC%20BY%204.0-ef9421.svg" alt="Records license CC BY 4.0"></a>

[Paper PDF](https://arxiv.org/pdf/2611.41181) · [OpenReview](https://openreview.net/forum?id=HF7HXJsUGx) · [Quick start](#quick-start) · [Reproduce results](#reproducing-the-paper) · [BibTeX](#citation)

**BranchCert decides whether to accept an update to a self-improving program by evaluating only part of the score table.**
Across six recorded Qwen3.5-9B chains, BranchCert-Σ+H read 19.4% of the scores on average and matched full evaluation in all 48 rounds.

</div>

<p align="center"><img src="assets/overview.png" width="100%" alt="One recorded round of a Qwen3.5-9B chain: the cells BranchCert-Σ+H and BranchCert-Σ pay for, the interval of one candidate after each read, and the fresh tasks gained by each chain"></p>

*Round 3 of chain 6 (Figure 1). BranchCert-Σ+H pays for 4,729 and BranchCert-Σ for 4,886 of the 27,000 cells.*

## News

- **2026-12-17** 🎉 Our paper has been accepted at **[ICLR 2027](https://openreview.net/forum?id=HF7HXJsUGx&noteId=tGjFltldc6)**!
- **2026-12-01** Code and recorded outcomes released.
- **2026-11-30** Paper released on arXiv: [2611.41181](https://arxiv.org/abs/2611.41181).

## Overview

A program that improves itself works in rounds. Each round proposes a batch of edited copies of the program, the candidates, scores them and the program it currently runs, the parent, on a fixed set of tasks, and keeps at most one candidate. BranchCert returns ACCEPT for a named candidate that meets the required improvement over the parent, NONE BETTER when no candidate does, or UNDECIDED when the budget runs out first. At level α a wrong ACCEPT and a wrong NONE BETTER each have probability at most α/2.

BranchCert-Σ reads every candidate and the shared parent along one random order of the tasks, so each parent score is paid for once and the tasks read so far form a uniform random sample. Confidence sequences for sampling without replacement let the round stop as soon as it is decided and keep the error bound at every stopping time (Theorem 2). BranchCert-Σ+H also reuses the scores that earlier rounds paid for. It predicts every paired score difference before the round starts and bets only on what the prediction misses, so any prediction fixed in advance keeps the guarantee and an accurate one lowers the cost. BranchCert-E runs the exact certificate of Theorem 1, which bounds every unread score by its extreme values, with a planner that chooses the next cell.

Key results, at α = 0.05 per round:

| Setting | BranchCert-Σ+H | Reference | Record |
| --- | --- | --- | --- |
| Six Qwen3.5-9B self-improvement chains, 384 runs | reads **19.4%** of the table, no wrong verdict | the exact certificate reads 39.9% | [`sigma-chain-history.json`](artifacts/results/sigma-chain-history.json) |
| HELM Lite, 24 rounds, 384 runs | reads **37.8%**, 0.3% wrong verdicts | the exact certificate reads 44.7% | [`sigma-helm-lite-history.json`](artifacts/results/sigma-helm-lite-history.json), [`sigma-helm-lite-study.json`](artifacts/results/sigma-helm-lite-study.json) |
| SWE-bench Verified leaderboard as a loop, 8,704 runs | reads **35.9%**, no wrong verdict | the exact certificate reads 39.9% | [`swe-bench-stream.json`](artifacts/results/swe-bench-stream.json) |
| Own loop at a budget of four complete tables | final MATH test accuracy **92.4%** | full evaluation reaches 86.5% | [`sigma-chain-gate-loops.json`](artifacts/results/sigma-chain-gate-loops.json) |

## Installation

The release needs Python 3.12 and runs on CPU. With [uv](https://docs.astral.sh/uv/), which installs Python 3.12 and the pinned NumPy, SciPy and scikit-learn from `uv.lock`:

```bash
git clone https://github.com/ZenAlexa/pay-once-certify-every-round.git
cd pay-once-certify-every-round
uv sync --frozen
```

With pip, in a Python 3.12 environment:

```bash
pip install -e .
```

The distribution is `pay-once-certify-every-round`; Python imports `branchcert`. `make reproduce` also needs GNU make.

## Quick start

A round is a table of 0/1 scores with one row per program, the parent under the key `None`, and one column per task, grouped into targets. Each target carries a requirement on the mean paired difference, a gain on a required target and a tolerated loss on a control target. [`examples/quickstart.py`](examples/quickstart.py) decides one synthetic round with each form of BranchCert:

```python
"""Decide one round of a self-improving program from part of its score table."""

import numpy as np

from branchcert import (
    TaskPrediction,
    full_table_budget,
    parent_first_exact,
    qualifying,
    sigma_certificate,
    sigma_history_certificate,
)

# The parent (key None) and three candidates, scored 0/1 on 600 MATH and 400 MMLU tasks.
# MATH is the required target (a gain of at least 2 points), MMLU the control target
# (a loss of at most 2 points).
rng = np.random.default_rng(0)
tasks = {
    "required": [f"math-{i}" for i in range(600)],
    "control": [f"mmlu-{i}" for i in range(400)],
}
round_table = {
    "candidate_ids": ["a", "b", "c"],
    "task_ids": tasks,
    "thresholds": {"required": 0.02, "control": -0.02},
}
difficulty = {target: rng.random(len(ids)) for target, ids in tasks.items()}
accuracy = {
    None: {"required": 0.60, "control": 0.80},
    "a": {"required": 0.59, "control": 0.81},
    "b": {"required": 0.68, "control": 0.80},
    "c": {"required": 0.66, "control": 0.71},
}
scores = {}
for program, level in accuracy.items():
    scores[program] = {t: (difficulty[t] < level[t]).astype(int).tolist() for t in tasks}
cells = full_table_budget(round_table)
print("qualifying on the complete table:", sorted(qualifying(round_table, scores)))


def report(name, verdict):
    print(f"{name:<20}{verdict['terminal']} {verdict['accepted']} "
          f"after {verdict['cells']} of {cells} cells")


report("BranchCert-Sigma", sigma_certificate(round_table, scores, alpha=0.05, seed=0))

# Paid history: an earlier round paid for the parent row, and five earlier programs give
# each task a solve rate. The prediction of a paired difference is that rate minus the
# known parent score, fixed before the round starts.
paid = {(None, target, index) for target, ids in tasks.items() for index in range(len(ids))}
earlier = (0.56, 0.6, 0.62, 0.64, 0.7)  # accuracies of the five earlier programs
solve_rate = {}
parent = {}
for target, values in difficulty.items():
    solve_rate[target] = np.mean([values < level for level in earlier], axis=0)
    parent[target] = np.array(scores[None][target])
prediction = {
    t: TaskPrediction(mean=solve_rate[t] - parent[t], low=-parent[t], high=1 - parent[t])
    for t in tasks
}
predictions = {candidate: prediction for candidate in round_table["candidate_ids"]}
verdict = sigma_history_certificate(
    round_table, scores, predictions, alpha=0.05, seed=0, paid=paid
)
report("BranchCert-Sigma+H", verdict)

report("Exact certificate", parent_first_exact(round_table, scores, budget=cells))
```

`uv run python examples/quickstart.py` prints

```text
qualifying on the complete table: ['b']
BranchCert-Sigma    accept b after 1172 of 4000 cells
BranchCert-Sigma+H  accept b after 984 of 4000 cells
Exact certificate   accept b after 2502 of 4000 cells
```

The verdict names follow the released records. `terminal` is `accept` (ACCEPT), `none_better` (NONE BETTER) or `unresolved` (UNDECIDED), and the `Certificate` of the exact certificate reports `certified_child`, `supply_absent` or `unresolved`. The defaults of `sigma_certificate` and `sigma_history_certificate` are the configuration of the paper: level 0.05, the whole table as budget, one-sided levels, wide bets and the lazy parent row. Numbering follows the arXiv version.

| Call | Implements |
| --- | --- |
| `sigma_certificate(round_table, scores, alpha=0.05, seed=None, budget=None, paid=None, programs=None)` | BranchCert-Σ, Section 4.1 and Algorithm 2, with the guarantee of Theorem 2 and Lemma 1 |
| `sigma_history_certificate(round_table, scores, predictions, alpha=0.05, seed=None, budget=None, paid=None, programs=None)` | BranchCert-Σ+H, Section 4.2 and Theorem 2 |
| `TaskPrediction(mean, low, high)`, `uninformed_prediction(tasks)` | the prediction p and the range [a, c] of Section 4.2; the uninformed one recovers BranchCert-Σ |
| `chain_predictions(chain_record, round_index, paid=None)` | the chain predictor of eq. 3 |
| `FinitePopulationTotal`, `ResidualFinitePopulationTotal` | the confidence sequences of eq. 4, Theorem 2(i) |
| `exact_certificate(candidates, parent, thresholds)` | the exact certificate, eq. 2 and Theorem 1 |
| `ExactPlanner(candidates, parent, thresholds).acquire(reveal, budget=B, schedule="prefix_commitment")` | BranchCert-E, Algorithm 1 and Appendix B.3 |
| `completion_probability(planner, state, budget)` | the completion probability of eq. 8, Theorem 3, Propositions 2 and 3 |
| `parent_first_exact(round_table, scores, budget)` | the exact certificate read parent first, the exact reference on HELM Lite |
| `qualifying(round_table, scores)`, `requirements(round_table)`, `full_table_budget(round_table)` | the qualifying set and the total requirements of eq. 1, and the distinct cells of a round after Proposition 1 |

## Reproducing the paper

`make reproduce` recomputes every number of the paper from the compact records in `artifacts/results/` on CPU, in about 30 seconds on an Apple M4 Pro laptop (12 cores). It reruns the exact finite models of Table 14, writes 18 groups of numbers to `reproduced/paper_numbers.json` and compares them value by value with `artifacts/paper_numbers.json`. It also replays the physical re-execution of two complete tables (Appendix E.8), which recomputes all 220 binary outcomes against the original table, the qualifying set and four exact-certificate schedules at budgets 80 and 220, and requires the regenerated records to equal the released ones byte for byte. It ends with

```text
match     betting_grid_sensitivity
match     helm_lite_rules
match     helm_lite_alpha_sweep
match     helm_lite_bandit_baselines
match     self_improvement_chains
match     mechanism_ablations
match     live_tables
match     live_reexecution_and_fresh_heldout
match     admission_costs
match     candidate_supply
match     fixed_batch_paired_gates
match     budget_sweep
match     degraded_conditions
match     helm_lite_saving_over_exact
match     matched_table
match     proposal_transitions
match     repeated_read_audits
match     finite_model_schedules
match physical reexecution qwen35
match physical reexecution granite42
```

`make replay-chains` reruns both certificates on the 48 recorded rounds of the six Qwen3.5-9B chains (27,000 cells per round, 8 reading orders each) and checks every run record (cells read, verdict, accepted candidate, agreement with the complete table) against `sigma-chain-history.json` and `sigma-chain-history-paired.json`. It uses 8 worker processes by default (`make replay-chains WORKERS=12` sets another count) and takes about 7 minutes on the same laptop. It ends with

```text
match     artifacts/results/sigma-chain-history.json (768 recorded runs, 768 replayed)
match     artifacts/results/sigma-chain-history-paired.json (768 recorded runs, 768 replayed)
```

Every analysis runs from the repository root as a module, `python -m experiments.<directory>.<module>`, and writes the record named on its command line. The HELM Lite drivers read `data/helm-lite/`, for example

```bash
uv run --frozen python -m experiments.replays.sigma_study \
  data/helm-lite/rounds.json out/sigma-helm-lite-study.json --methods sigma
uv run --frozen python -m experiments.replays.sigma_history helm \
  --output out/sigma-helm-lite-history.json
uv run --frozen python -m experiments.replays.alpha_sweep --help
```

The first command replays BranchCert-Σ and the parent-first exact certificate on the 24 rounds with 16 reading orders each in about 3.5 minutes on the same laptop, and its `sigma` and `parent_first_exact` entries equal those of `artifacts/results/sigma-helm-lite-study.json`. Without `--methods` it runs every rule of the HELM Lite comparison.

The public tables in `data/` rebuild from their sources. `python -m experiments.public_tables.collect_helm_lite_scores data/helm-lite/scores.json` downloads the binary per-instance HELM Lite scores from the public release (bucket `crfm-helm-public`), and `python -m experiments.public_tables.build_helm_rounds data/helm-lite/scores.json data/helm-lite/rounds.json` builds the 24 rounds. `uv run --with pyarrow python -m experiments.public_tables.collect_swe_bench_verified data/swe-bench-verified/scores.json` rebuilds the resolution table of the 135 SWE-bench Verified submissions that publish per-instance results in `SWE-bench/experiments` (commit 40f164d5) and `skipped.json`, the 47 folders without `results/results.json`.

<details>
<summary>Paper → code map for every figure, table and in-text number</summary>

Output keys refer to `reproduced/paper_numbers.json`, and `none` means the paper reads the record directly. Records live in `artifacts/results/` and generators in `experiments/`.

| Paper artifact | Output key | Records | Generator of the records |
| --- | --- | --- | --- |
| Figure 1 (overview) | none | `sigma-chain-history.json`, `sigma-chain/v3-math35-n1500-t8192-s06.json`, `sigma-chain-fresh-heldout-20260925.json` | `replays/sigma_history.py chains`, `chains/eval_fresh_holdout.py` |
| Figure 2; Section 5.1; Table 4 and Table 5 (Appendix E.1) | `helm_lite_rules`, `helm_lite_alpha_sweep`, `helm_lite_bandit_baselines` | `sigma-helm-lite-study.json`, `sigma-helm-lite-eval-baselines-2026.json`, `sigma-helm-lite-history.json`, `sigma-wor-betting-tables.json`, `sigma-helm-lite-av-aivat.json`, `sigma-helm-lite-best-model-identification.json`, `sigma-helm-lite-bandit-baselines.json`, `sigma-helm-lite-alpha-sweep.json`, `sigma-helm-lite-budget-ladder.json`, `sigma-helm-lite-bandit-budget-ladder.json` | `replays/sigma_study.py`, `baselines/eval_baselines_2026.py`, `replays/sigma_history.py helm`, `baselines/wor_betting_baselines.py tables`, `baselines/av_aivat_baseline.py`, `baselines/best_model_identification_baseline.py`, `baselines/bandit_subsample_baselines.py` (`--budget-shares` for the ladder), `replays/alpha_sweep.py`, `replays/budget_ladder.py` |
| Figure 3; Table 1; Section 5.2 | `self_improvement_chains` | `sigma-chain-history.json`, `sigma-ablations.json` (exact bounds), `sigma-chain/summary-*.json`, `sigma-chain-variation.json`, `sigma-chain/v3-math35-n1500*-s0[1-6].json` | `replays/sigma_history.py chains`, `replays/sigma_ablations.py --suite chains`, `chains/summarize_sigma_chain.py`, `replays/chain_variation_runtime.py`, `chains/run_sigma_chain.py` |
| Section 5.2 text (published without-replacement sequences inside the same wrapper, chains as independent units) and Appendix E.9 text (compute time of the certificate) | none | `sigma-chain-wor-betting.json` | `baselines/wor_betting_baselines.py chains` |
| Table 2; Section 5.3 (replays of the GEPA rules and the random subset of matched size) | none | `sigma-chain-minibatch-gates.json` | `baselines/minibatch_gate_baselines.py` |
| Table 2; Section 5.3 and Appendix D.5 (own loops at an equal budget) | none | `sigma-chain-gate-loops.json` | `chains/gate_loops.py`, `chains/collect_gate_loops.py` |
| Table 3; Section 5.4; behavior checks of Appendix B.5 | `mechanism_ablations` | `sigma-ablations.json`, `sigma-helm-lite-history.json`, `sigma-chain-history-paired.json`, `behaviour-checks.json` | `replays/sigma_ablations.py`, `replays/sigma_history.py`, `replays/behaviour_checks.py` |
| Figure 4; Section 5.5; Table 12 (Appendix E.5) | `live_tables` | `sigma-toolfailbench-study.json`, `complete-table-*.json` | `replays/complete_tables_as_rounds.py`, `replays/sigma_study.py` |
| Section 5.5 and Appendix E.9 text (live re-execution and fresh held-out tasks) | `live_reexecution_and_fresh_heldout` | `sigma-chain/fixed-round-live-20260925.json`, `sigma-chain-fresh-heldout-20260925.json` | `chains/eval_fixed_round_live.py`, `chains/analyze_fixed_round_live.py`, `chains/eval_fresh_holdout.py`, `chains/analyze_fresh_holdout.py` |
| Figure 5 (Appendix E.1) | `helm_lite_saving_over_exact` | `sigma-helm-lite-difficulty-sweep.json`, `sigma-helm-lite-study.json` | `replays/helm_full_study.py` on `data/helm-lite/rounds-sweep.json`, `replays/sigma_study.py` |
| Table 6 (Appendix E.1), batch width and target count | none | `sigma-helm-lite-batch-width.json` | `replays/scale_and_constants.py batch-width` |
| Table 7 (Appendix E.2), betting grids | `betting_grid_sensitivity` | `sigma-betting-grid.json` | `replays/sigma_ablations.py --suite betting` |
| Table 8 (Appendix E.3), settings and task refresh | none | `sigma-chain-constants.json`, `sigma-chain-task-refresh.json` | `replays/scale_and_constants.py constants`, `replays/sigma_history.py chains --refresh` |
| Table 9 (Appendix E.3), table size | none | `sigma-chain-table-size.json` | `replays/scale_and_constants.py table-size` |
| Table 10 (Appendix E.3), history quality, boundary stress tests and stale cache | none | `sigma-chain-history-stress-quality.json`, `sigma-chain-history-stress-boundary.json`, `sigma-chain-history-stress-reexecution.json` | `replays/history_stress.py quality`, `replays/history_stress.py boundary` |
| Table 11 (Appendix D.6 and E.4), the SWE-bench Verified stream | none | `swe-bench-stream.json` | `replays/swe_bench_stream.py` on `data/swe-bench-verified/scores.json`, built by `public_tables/collect_swe_bench_verified.py` |
| Table 13 (Appendix E.5) | `budget_sweep` | `offline-baselines-budget-sweep.json` | `replays/budget_sweep.py` |
| Appendix E.5 text, matched table, admission costs and degraded conditions | `matched_table`, `admission_costs`, `degraded_conditions` | `complete-table-round04-qwen35.json`, `offline-baselines-round04-qwen35.json`, `keep-better-granite.json`, `live-allocation-*.json`, `distinct-cell-accounting-granite-round?.json`, `degraded-candidates-*.json` | `baselines/offline_baselines.py`, `replays/keep_better_granite.py`, `replays/degraded_candidates.py` |
| Appendix D.3 text, candidate supply and proposal transitions | `candidate_supply`, `proposal_transitions` | `budget-candidate-quality-four-sources.json` | |
| Table 14 (Appendix E.6), exact finite models | `finite_model_schedules` | regenerated by `make reproduce` | `replays/enumerate_finite_model_schedules.py` |
| Figure 6 (Appendix E.7), repeated rollouts of the fixed-batch paired test | `fixed_batch_paired_gates`, `repeated_read_audits` | `distinct-cell-accounting-granite-round?.json`, `distinct-cell-accounting-cpu22-recovery.json`, `round03-granite-replicate-repetition-audit.json`, `round04-granite-replicate-repetition-audit.json`, `round04-replicate-repetition-audit.json`, `budget-candidate-quality-four-sources.json` | |
| Appendix E.8, re-execution of two complete tables | complete JSON replays in `reproduced/round04-*-physical-reexecution-20261002.json` | `round04-qwen35-physical-reexecution-20261002.json`, `round04-granite42-physical-reexecution-20261002.json` | `replays/physical_reexecution.py` |
| Table 15 and Figure 7 (Appendix E.9), end-to-end cost of a re-executed round | none | `sigma-chain-reexecution-cost.json`, `sigma-chain/fixed-round-live-20260925.json` | `chains/eval_fixed_round_live.py --method`, `chains/analyze_reexecution_cost.py` |

</details>

### Reimplemented baselines

The compared rules are reimplemented from their papers. Modules live in `experiments/`.

| Module | Method and source |
| --- | --- |
| `baselines/best_model_identification_baseline.py` | [PULSE, valid best-model identification via low-rank factorization](https://arxiv.org/abs/2605.10405) |
| `baselines/eval_baselines_2026.py` | [CELEUS](https://arxiv.org/abs/2606.20820); [active confidence sequences](https://arxiv.org/abs/2607.17409); [FAQ](https://arxiv.org/abs/2601.20251) |
| `baselines/av_aivat_baseline.py` | [AV-AIVAT](https://arxiv.org/abs/2608.06362) |
| `baselines/discern_baseline.py` | [DISCERN](https://arxiv.org/abs/2609.17560) |
| `baselines/slice_wise_baseline.py` | [Slice-wise non-regression certification](https://arxiv.org/abs/2609.13714) |
| `baselines/bandit_subsample_baselines.py` | [HDoC good-arm identification](https://arxiv.org/abs/1710.06360); [1-identification](https://arxiv.org/abs/2601.15620); [tinyBenchmarks](https://arxiv.org/abs/2402.14992); [MINCE](https://arxiv.org/abs/2606.22826) |
| `baselines/wor_betting_baselines.py` | [Hedged-capital betting](https://arxiv.org/abs/2010.09686); [without-replacement confidence sequences](https://proceedings.neurips.cc/paper/2020/hash/e96c7de8f6390b1e6c71556e4e0a4959-Abstract.html); [ALPHA](https://arxiv.org/abs/2201.02707); [weighted without-replacement risk audits](https://arxiv.org/abs/2305.06884) |
| `baselines/minibatch_gate_baselines.py`, `chains/gate_loops.py` | [GEPA](https://proceedings.iclr.cc/paper_files/paper/2026/hash/0e9e708b6f48e14fd0ac29e167413f76-Abstract-Conference.html) minibatch acceptance and pipeline |
| `baselines/offline_baselines.py`, `replays/sigma_study.py` | [Successive halving](https://proceedings.mlr.press/v28/karnin13.html); [LUCB Hoeffding race](https://icml.cc/2012/papers/359.pdf); [PACE-style paired gate](https://arxiv.org/abs/2606.08106); [BEACON-style stopping](https://arxiv.org/abs/2510.15945); [betting screen](https://arxiv.org/abs/2607.00871); [score-and-keep](https://arxiv.org/abs/2505.22954) |
| `baselines/halfspace_order.py` | [Explainable halfspace evaluation order](https://arxiv.org/abs/2111.05687) |
| `baselines/two_gate.py` | [Two-Gate safe harness self-evolution](https://arxiv.org/abs/2609.08175) |

## Results

Share of the score table read before the verdict (%) and the wrong verdicts among the runs, at level α = 0.05 per round (spent over rounds in the SWE-bench loop). The first two rows come from `reproduced/paper_numbers.json` after `make reproduce` and the third from `artifacts/results/swe-bench-stream.json`.

| Setting | Runs per rule | BranchCert-Σ+H | BranchCert-Σ | Exact certificate | Wrong verdicts of BranchCert |
| --- | --- | --- | --- | --- | --- |
| Six Qwen3.5-9B self-improvement chains (48 rounds, 27,000 cells each) | 384 | **19.4** | 23.2 | 39.9 | 0 of 384 for each form |
| HELM Lite (24 rounds) | 384 | **37.8** | 38.2 | 44.7 | 0.3% (Σ+H), 0.5% (Σ) |
| SWE-bench Verified leaderboard as a loop (135 submissions, 17 rounds) | 8,704 | **35.9** | 37.2 | 39.9 | 0 of 8,704 for each form |

The exact certificate is the parent-first exact certificate on HELM Lite and the exact certificate in the order of BranchCert-Σ on the chains and on SWE-bench Verified.

Gates on the same chains (Table 2). The replay columns come from `artifacts/results/sigma-chain-minibatch-gates.json`, the 384 recorded runs, where full evaluation defines the correct verdict. Required is the MATH test accuracy of the final parent of the gate's own loop, from `artifacts/results/sigma-chain-gate-loops.json`, the mean over three loops per gate, each with a budget of 108,000 acceptance cells (four complete tables) and at most 12 rounds.

| Gate | Read (%) | Correct (%) | Wrong ACCEPT (%) | Required, own loop (%) |
| --- | --- | --- | --- | --- |
| BranchCert-Σ+H | 19.4 | **100.0** | 0.0 | **92.4** |
| GEPA pipeline | 18.0 | 89.6 | 0.0 | 88.0 |
| GEPA gate, 3 tasks | 0.2 | 38.5 | 57.8 | 80.3 |
| Random subset, matched size | 19.3 | 78.9 | 16.9 | — |
| Full evaluation | — | — | — | 86.5 |

## GPU stages

The records in `artifacts/results/` hold the outputs of the GPU stages, so every analysis above runs on CPU. Running a stage again needs `vllm` 0.29.0, `datasets` and `math-verify` in the environment.

- Self-improvement chains (Figure 3, Table 1). The runner serves [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) at revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` with vLLM on one H200 GPU, scores MATH and MMLU tasks, and writes `artifacts/results/sigma-chain/v3-math35-n1500*-s0[1-6].json`. One eight-round chain takes 4.3 to 6.2 hours. Chains 3 to 6 run as

  ```bash
  python -m experiments.chains.run_sigma_chain --model <Qwen3.5-9B> --data-root <HF_HOME> --output <directory> \
    --label v3-math35-n1500-t8192- --schedule 3:8 4:8 5:8 6:8 --required math --evaluation 1500 \
    --math-levels "Level 3" "Level 4" "Level 5" --proposer diverse --task-max-tokens 8192 --max-model-len 10240
  ```

  and chains 1 and 2 with `--label v3-math35-n1500- --schedule 1:8 2:8 --task-max-tokens 4096 --max-model-len 8192`.
- Live paired re-execution, end-to-end cost and fresh held-out tasks (Section 5.5, Appendix E.9) run `experiments.chains.eval_fixed_round_live` and `experiments.chains.eval_fresh_holdout` on the same GPU setup, with the protocols `experiments/chains/fixed-round-live-protocol-20260925.json` and `experiments/chains/fresh-heldout-protocol-20260925.json`.
- Loops at an equal budget (Table 2, Appendix D.5) run `experiments.chains.gate_loops`, one loop per gate against a vLLM server (`--endpoint`) on one H100 GPU.

## Repository structure

```text
pay-once-certify-every-round/
├── branchcert/              BranchCert-Σ, BranchCert-Σ+H, BranchCert-E, exact certificate
├── examples/                quickstart.py, the example of Quick start
├── experiments/             analyses of the paper (python -m experiments.<dir>.<module>)
│   ├── replays/             replays on recorded tables, ablations, sweeps and audits
│   ├── baselines/           the reimplemented compared rules
│   ├── chains/              chain runner, live re-execution, fresh held-out tasks, gate loops
│   ├── public_tables/       collectors of the HELM Lite and SWE-bench Verified score tables
│   ├── reproduce.py         recomputes every number of the paper from the records
│   └── compare_records.py   compares replayed run records with the released ones
├── artifacts/
│   ├── results/             compact records behind every figure, table and in-text number
│   └── paper_numbers.json   the numbers that make reproduce checks
├── data/                    HELM Lite and SWE-bench Verified score tables read by the drivers
├── assets/                  the figure of this README
├── Makefile                 make reproduce and make replay-chains
├── pyproject.toml, uv.lock  package metadata and pinned dependencies
└── CITATION.cff, LICENSE
```

## Acknowledgements

The release builds on public code, models, benchmarks and data. The certificates use [NumPy](https://numpy.org), [SciPy](https://scipy.org) and [scikit-learn](https://scikit-learn.org), and the GPU stages serve models with [vLLM](https://github.com/vllm-project/vllm), load tasks with [Hugging Face Datasets](https://github.com/huggingface/datasets) and grade MATH answers with [Math-Verify](https://github.com/huggingface/Math-Verify). The loops run [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) and [Granite-4.2-8B](https://huggingface.co/ibm-granite/granite-4.2-8b) on [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math), [MMLU](https://huggingface.co/datasets/cais/mmlu) and [ToolFailBench](https://github.com/SoHarshh/ToolFailBench). The public tables come from the per-instance scores of [HELM Lite](https://crfm.stanford.edu/helm/lite/latest/) and from the submissions of [SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified) in [SWE-bench/experiments](https://github.com/SWE-bench/experiments). The GEPA rules follow [GEPA](https://github.com/gepa-ai/gepa).

## Citation

```bibtex
@inproceedings{wang2027payonce,
  title     = {Pay Once, Certify Every Round: Anytime-Valid Verdicts for Self-Improving Programs},
  author    = {Wang, Ziming and Zhu, Jingmin and He, Yuheng and Yin, Qingyu and Li, Xiuyu},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=HF7HXJsUGx}
}
```

## License

The code is released under the [MIT License](LICENSE). The recorded outcomes in `artifacts/` are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The HELM Lite scores, the SWE-bench Verified data, the benchmarks and the evaluated models keep their own licenses and terms of use.
