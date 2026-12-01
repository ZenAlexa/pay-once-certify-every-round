import argparse
import json
from pathlib import Path


def round_row(entry):
    accepted = entry["accepted"]
    first = entry.get("sigma_first_version", [])
    return {
        "round": entry["round"],
        "alpha": entry["alpha"],
        "qualifying": entry["qualifying"],
        "sigma_terminal": entry["sigma"][0]["terminal"],
        "accepted": accepted,
        "exact_terminal": entry["parent_first_exact"]["terminal"],
        "exact_accepted": entry["parent_first_exact"]["accepted"],
        "sigma_cells_order0": entry["sigma"][0]["cells"],
        "sigma_cells_orders": [run["cells"] for run in entry["sigma"]],
        "sigma_terminals_orders": [run["terminal"] for run in entry["sigma"]],
        "first_version_cells_order0": first[0]["cells"] if first else None,
        "first_version_cells_orders": [run["cells"] for run in first],
        "first_version_terminals_orders": [run["terminal"] for run in first],
        "wrong_acceptances_first_version": entry.get("wrong_acceptances_first_version"),
        "exact_cells": entry["parent_first_exact"]["cells"],
        "complete_cells": entry["budget_cells"],
        "wrong_acceptance": entry["wrong_acceptance"],
        "wrong_acceptances_across_orders": entry["wrong_acceptances_across_orders"],
        "parent_accuracy": entry["accuracy"]["parent"],
        "accepted_accuracy": entry["accuracy"][accepted] if accepted else None,
        "best_required_candidate": max((program for program in entry["accuracy"] if program != "parent"),
                                       key=lambda program: entry["accuracy"][program]["required"]),
        "parent_truncation": entry.get("truncation", {}).get("parent"),
        "heldout_parent": entry["heldout"]["parent"],
        "heldout_next_parent": entry["heldout"]["next_parent"],
    }


def chain_row(state):
    rounds = [round_row(entry) for entry in state["rounds"]]
    return {"chain": state["chain"], "chain_seed": state["chain_seed"], **state["summary"], "rounds": rounds}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("chains", type=Path, nargs="+")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    chains = [chain_row(json.loads(path.read_text())) for path in args.chains]
    total = {
        "chains": len(chains),
        "rounds": sum(len(chain["rounds"]) for chain in chains),
        "accepted_rounds": sum(len(chain["accepted_rounds"]) for chain in chains),
        "wrong_acceptances": sum(chain["wrong_acceptances"] for chain in chains),
        "wrong_acceptances_across_orders": sum(chain["wrong_acceptances_across_orders"] for chain in chains),
        "sigma_cells_order0": sum(chain["sigma_cells_order0"] for chain in chains),
        "first_version_cells_order0": sum(round_["first_version_cells_order0"] or 0
                                          for chain in chains for round_ in chain["rounds"]),
        "wrong_acceptances_first_version": sum(round_["wrong_acceptances_first_version"] or 0
                                               for chain in chains for round_ in chain["rounds"]),
        "exact_cells": sum(chain["exact_cells"] for chain in chains),
        "complete_cells": sum(chain["complete_cells"] for chain in chains),
        "decision_agreement_order0": sum(round_["sigma_terminal"] == round_["exact_terminal"]
                                         for chain in chains for round_ in chain["rounds"]),
    }
    args.output.write_text(json.dumps({"schema": "branchcert-sigma-chain-summary-v1", "total": total,
                                       "chains": chains}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(total))
    for chain in chains:
        print(chain["chain"], len(chain["rounds"]), "accepted", chain["accepted_rounds"],
              "wrong", chain["wrong_acceptances"], "alpha", round(chain["alpha_spent"], 4),
              "sigma", chain["sigma_cells_order0"], "exact", chain["exact_cells"], "complete", chain["complete_cells"],
              "heldout", chain["initial_heldout"], "->", chain["final_heldout"])


if __name__ == "__main__":
    main()
