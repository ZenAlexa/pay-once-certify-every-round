"""Compare the run records of a replayed result file with the recorded one."""

import json
import sys

KEYS = ("method", "label", "seed", "cells", "terminal", "accepted", "decided", "wrong")


def runs(path):
    return sorted(tuple(json.dumps(record.get(key)) for key in KEYS) for record in json.load(open(path))["records"])


recorded, replayed = runs(sys.argv[1]), runs(sys.argv[2])
same = recorded == replayed
print(f"{'match' if same else 'MISMATCH':9} {sys.argv[1]} ({len(recorded)} recorded runs, {len(replayed)} replayed)")
raise SystemExit(0 if same else 1)
