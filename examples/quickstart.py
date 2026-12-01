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
