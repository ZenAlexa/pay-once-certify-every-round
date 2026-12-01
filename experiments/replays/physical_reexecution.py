"""Compare a re-executed complete table with the original table of the same round (Appendix E.8).

The record holds one fresh binary outcome for every cell of the original table. Both tables are evaluated
separately, each with its qualifying set and four exact-certificate schedules at every budget, and the record gains
the cells that changed and whether the qualifying set and the schedules stay the same.
"""
import argparse
import json
from pathlib import Path

from experiments.baselines.offline_baselines import load_matrix, run_certificate_schedules, truth

ROOT = Path(__file__).resolve().parents[2]


def physical_reexecution(matrix_path, record_path, budgets=(80, 220)):
    matrix, baseline = load_matrix(matrix_path)
    compact = json.loads(record_path.read_text())
    model = compact["model_authority"]["model"]
    if matrix["task_model"].casefold() != model.rsplit("/", 1)[1].casefold():
        raise ValueError("the re-execution must run the model of the original table")
    for key in ("parent_id", "candidate_ids", "task_ids", "thresholds"):
        if compact[key] != matrix[key]:
            raise ValueError(f"the re-execution changed the {key} of the original table")
    rows = compact["table"]["rows"]
    observed = {tuple(row["coordinate"]): row["value"] for row in rows}
    if len(observed) != len(rows) or observed.keys() != baseline.keys():
        raise ValueError("the re-execution needs exactly one value for each cell of the original table")
    if any(type(value) is not int or value not in (0, 1) for value in observed.values()):
        raise ValueError("re-executed cells must be binary integers")
    changes = [{"coordinate": row["coordinate"], "baseline": baseline[tuple(row["coordinate"])],
                "reexecution": row["value"]} for row in rows
               if row["value"] != baseline[tuple(row["coordinate"])]]
    scenarios = {name: {"qualifying_candidates": truth(matrix, table),
                        "certificate_schedules": {str(budget): run_certificate_schedules(matrix, table, budget)
                                                  for budget in budgets}}
                 for name, table in (("baseline", baseline), ("reexecution", observed))}
    compact["comparison"] = {
        "matrix_locator": str(matrix_path.relative_to(ROOT)) if matrix_path.is_relative_to(ROOT) else str(matrix_path),
        "distinct_cells": len(observed), "changed_cells": len(changes),
        "changed_cell_fraction": len(changes) / len(observed), "changed_cell_detail": changes,
        "per_target": {target: {"cells": sum(cell[1] == target for cell in observed),
                                "changed_cells": sum(row["coordinate"][1] == target for row in changes),
                                "baseline_successes": sum(value for cell, value in baseline.items()
                                                          if cell[1] == target),
                                "reexecution_successes": sum(value for cell, value in observed.items()
                                                             if cell[1] == target)}
                       for target in matrix["task_ids"]},
        "truth_and_certificates": scenarios,
        "qualifying_set_unchanged": scenarios["baseline"]["qualifying_candidates"]
                                    == scenarios["reexecution"]["qualifying_candidates"],
        "certificate_schedules_unchanged": scenarios["baseline"]["certificate_schedules"]
                                           == scenarios["reexecution"]["certificate_schedules"],
        "scope": "Two complete tables are evaluated separately; each keeps its own realized outcomes."}
    return compact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True, help="complete table of the original execution")
    parser.add_argument("--record", type=Path, required=True, help="record of the re-executed table")
    parser.add_argument("--budgets", type=int, nargs="+", default=[80, 220], help="certificate budgets in cells")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = physical_reexecution(args.matrix, args.record, tuple(args.budgets))
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
