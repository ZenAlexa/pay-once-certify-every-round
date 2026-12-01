import argparse
import json
import random
from pathlib import Path

CONTROL_FAMILY = {"gsm": "mmlu", "math": "openbookqa", "med_qa": "legalbench", "mmlu": "med_qa",
                  "legalbench": "gsm", "openbookqa": "math"}
PARENT_QUANTILES = (0.2, 0.4, 0.6, 0.8)
CANDIDATES = 10
SELECTIONS = ("nearest", "random", "stratified")


def select_candidates(ranked, parent, accuracy, selection, seed, candidates=CANDIDATES):
    others = [model for model in ranked if model != parent]
    if selection == "nearest":
        return sorted(others, key=lambda model: (abs(accuracy[model] - accuracy[parent]), model))[:candidates]
    if selection == "random":
        return random.Random(seed).sample(others, candidates)
    return [others[round(step * (len(others) - 1) / (candidates - 1))] for step in range(candidates)]


def second_control_family(required, control):
    """The first family after the control family in alphabetical order, cyclically, outside the round's pair."""
    order = sorted(CONTROL_FAMILY)
    start = order.index(control)
    return next(family for family in (order[(start + step) % len(order)] for step in range(1, len(order)))
                if family not in (required, control))


def complete_task_ids(rows):
    longest = max(map(len, rows.values()))
    return sorted(set.intersection(*(set(row) for row in rows.values() if len(row) == longest)))


def build_rounds(families, gain=0.02, selection="nearest", candidates=CANDIDATES, second_control=False):
    rounds = []
    for required, control in CONTROL_FAMILY.items():
        target_families = {"required": required, "control": control}
        if second_control:
            target_families["second_control"] = second_control_family(required, control)
        task_ids = {target: complete_task_ids(families[family]) for target, family in target_families.items()}
        models = sorted(model for model in families[required]
                        if all(task in families[family].get(model, {}) for target, family in target_families.items()
                               for task in task_ids[target]))
        accuracy = {model: sum(families[required][model][task] for task in task_ids["required"])
                    / len(task_ids["required"]) for model in models}
        ranked = sorted(models, key=lambda model: (accuracy[model], model))
        scale = (f"-k{candidates}" if candidates != CANDIDATES else "") + ("-t3" if second_control else "")
        for quantile in PARENT_QUANTILES:
            parent = ranked[round(quantile * (len(ranked) - 1))]
            neighbours = select_candidates(ranked, parent, accuracy, selection,
                                           f"{required}-{quantile}-{selection}", candidates)
            programs = [parent, *sorted(neighbours)]
            rounds.append({
                "round": f"{required}-{control}-q{int(100 * quantile)}-{selection}-d{round(100 * gain)}{scale}",
                "selection": selection, "gain": gain,
                "required_family": required, "control_family": control,
                **({"second_control_family": target_families["second_control"]} if second_control else {}),
                "parent_id": parent, "candidate_ids": sorted(neighbours),
                "task_ids": task_ids,
                "thresholds": {target: gain if target == "required" else -gain for target in target_families},
                "scores": {program: {target: [families[family][program][task] for task in task_ids[target]]
                                     for target, family in target_families.items()}
                           for program in programs},
            })
    return rounds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scores", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gains", type=float, nargs="+", default=[0.02])
    parser.add_argument("--selections", nargs="+", choices=SELECTIONS, default=["nearest"])
    args = parser.parse_args()
    families = json.loads(args.scores.read_text())["families"]
    rounds = [entry for gain in args.gains for selection in args.selections
              for entry in build_rounds(families, gain, selection)]
    args.output.write_text(json.dumps({"schema": "branchcert-helm-lite-rounds-v1", "rounds": rounds}) + "\n",
                           encoding="utf-8")
    for entry in rounds:
        print(entry["round"], entry["parent_id"], len(entry["task_ids"]["required"]),
              len(entry["task_ids"]["control"]))


if __name__ == "__main__":
    main()
