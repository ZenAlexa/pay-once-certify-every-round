"""Collect the reports of the gate loops into one compact record and apply the decision rule fixed before the loops.

The outcome of a loop is the accuracy of its final parent on the 1,000 required and 1,000 control test tasks.
BranchCert-Sigma+H is ahead of a gate when its mean required test accuracy over the seeds exceeds that gate's by more
than twice the standard error of the per-seed differences and its mean control test accuracy is at most 2 points lower;
it is tied when the difference lies within twice that standard error, and behind otherwise.

    python -m experiments.chains.collect_gate_loops REPORT [REPORT ...] --output artifacts/results/...
"""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

from experiments.chains.gate_loops import GATES

CONTROL_MARGIN = 0.02


def loop_record(path):
    report = json.loads(Path(path).read_text())
    summary = report["summary"]
    attempt = next((part for part in Path(path).parts if part.startswith("ht-")), None)
    return {**summary, "execution": {"attempt": attempt, "source_commit": report["execution"]["source_commit"],
                                     "started_utc": report["execution"]["started_utc"]}}


def decision(ours, theirs):
    seeds = sorted(set(ours) & set(theirs))
    required = [ours[seed]["test_final"]["required"] - theirs[seed]["test_final"]["required"] for seed in seeds]
    control = [ours[seed]["test_final"]["control"] - theirs[seed]["test_final"]["control"] for seed in seeds]
    entry = {"seeds": seeds, "required_differences": required, "control_differences": control}
    if len(seeds) < 2:
        return {**entry, "verdict": "incomplete"}
    mean, error = statistics.fmean(required), statistics.stdev(required) / math.sqrt(len(seeds))
    control_mean = statistics.fmean(control)
    if mean > 2 * error and control_mean >= -CONTROL_MARGIN:
        verdict = "ahead"
    elif abs(mean) <= 2 * error:
        verdict = "tied"
    else:
        verdict = "behind"
    return {**entry, "required_mean_difference": mean, "required_standard_error": error,
            "control_mean_difference": control_mean, "verdict": verdict if len(seeds) == 3 else f"{verdict} (partial)"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    loops = sorted((loop_record(path) for path in args.reports), key=lambda loop: (GATES.index(loop["gate"]),
                                                                                    loop["seed"]))
    by_gate = {gate: {loop["seed"]: loop for loop in loops if loop["gate"] == gate} for gate in GATES}
    record = {"schema": "branchcert-gate-loops-v1", "collected_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "decision_rule": __doc__.split("\n\n")[1].replace("\n", " "), "loops": loops,
              "decisions": {gate: decision(by_gate["sigma_h"], by_gate[gate]) for gate in GATES if gate != "sigma_h"},
              "wrong_acceptances": [{"gate": loop["gate"], "seed": loop["seed"], "count": loop["wrong_acceptances"]}
                                    for loop in loops if loop["wrong_acceptances"]]}
    args.output.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({gate: entry["verdict"] for gate, entry in record["decisions"].items()}))


if __name__ == "__main__":
    main()
