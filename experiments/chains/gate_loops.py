"""Independent self-improvement loops, one per admission gate, under one evaluation budget.

Every loop of a seed starts from the initial prompt and the task split of the recorded chain with that seed, and each
round proposes eight candidate system prompts with the proposer of the chains. Only the admission gate differs:

* ``sigma_h``: BranchCert-Sigma+H reads cells on demand and accepts the candidate it certifies; its predictor uses the
  cells the loop paid in earlier rounds, and the error budget is spent over rounds as in the chains.
* ``complete``: score-and-keep executes the complete table and accepts the qualifying candidate with the largest
  required gain.
* ``gepa_score``: GEPA's loop shape. A candidate is admitted when it beats the parent on a fresh three-task minibatch
  of the required target; the admitted candidates and the parent are scored on every task, and the admitted candidate
  with the largest required gain among those meeting every requirement is accepted.
* ``gepa_minibatch``: GEPA's acceptance rule alone. The first candidate that beats the parent on a fresh three-task
  minibatch of the required target and does not fall below it on a three-task minibatch of the control target is
  accepted.

The gates follow `minibatch_gate_baselines.py`, which replays the same rules on the recorded tables. A loop stops when
its admission cells, every cell executed to reach a verdict including unread prefetch, reach the budget, or after the
round cap. A gate that cannot finish inside the remaining budget ends the loop: BranchCert receives the remaining budget
and returns UNDECIDED when it runs out, and the complete-table gates stop before a table they cannot pay for. The
proposer's development set and every parent's accuracy on a disjoint test split are executed outside the budget. After
the last round every accepted candidate whose gate did not read the complete table is audited on it, outside the
budget, so a wrong acceptance is visible.
"""
import argparse
import concurrent.futures
import json
import random
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

from branchcert import chain_predictions, full_table_budget, requirements, sigma_history_certificate
from experiments.chains.on_demand_table import (
    OnDemandTable,
    PurchaseLedger,
    generate_cells,
    history_view,
    reading_orders,
    round_table,
)
from experiments.chains.run_sigma_chain import (
    CANDIDATES,
    FAMILY_ALPHA,
    GAIN,
    INITIAL_PROMPTS,
    ChainStore,
    accuracy,
    evaluate,
    prompt_hash,
    propose,
    spending_alpha,
    split_tasks,
)

TARGETS = ("required", "control")
GATES = ("sigma_h", "complete", "gepa_score", "gepa_minibatch")
MINIBATCH = 3
TEST_TASKS = 1000
MODEL_LABEL = "Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a"


class ServerEngine:
    """The `Engine` interface of the chains over a vLLM OpenAI-compatible server, many requests in flight."""

    def __init__(self, endpoint, model, concurrency=512, timeout=3600, max_model_len=10240):
        self.endpoint, self.model, self.timeout = endpoint.rstrip("/"), model, timeout
        self.max_model_len = max_model_len
        self.pool = concurrent.futures.ThreadPoolExecutor(concurrency)
        self.usage = []

    @staticmethod
    def sampling_params(temperature, max_tokens, top_p=1.0, seed=None):
        return {"temperature": temperature, "max_tokens": max_tokens, "top_p": top_p, "seed": seed}

    def post(self, path, body):
        request = urllib.request.Request(f"{self.endpoint}{path}", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read())

    def request(self, messages, params):
        template = {"enable_thinking": False}
        body = {"model": self.model, "messages": messages, "temperature": params["temperature"],
                "top_p": params["top_p"], "max_tokens": params["max_tokens"], "chat_template_kwargs": template}
        if params["seed"] is not None:
            body["seed"] = params["seed"]
        failures = 0
        while True:
            try:
                reply = self.post("/v1/chat/completions", body)
                break
            except urllib.error.HTTPError as error:
                detail = error.read().decode(errors="replace")
                if error.code != 400 or "maximum context length" not in detail:
                    raise RuntimeError(f"HTTP {error.code}: {detail[:1000]}") from error
                # The server refuses a prompt longer than max_model_len - max_tokens, where the offline engine of the
                # recorded chains generates until the context is full; asking for the room left reproduces that.
                room = self.max_model_len - self.post("/tokenize", {"model": self.model, "messages": messages,
                                                                    "chat_template_kwargs": template})["count"]
                if not 0 < room < body["max_tokens"]:
                    raise RuntimeError(f"HTTP 400 with {room} tokens of room: {detail[:1000]}") from error
                body["max_tokens"] = room
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                failures += 1
                if failures == 4:
                    raise
                time.sleep(10 * failures)
        choice = reply["choices"][0]
        usage = reply.get("usage") or {}
        return (choice["message"].get("content") or "", choice.get("finish_reason"),
                usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))

    def chat(self, conversations, params):
        if isinstance(params, dict):
            params = [params] * len(conversations)
        started = time.monotonic()
        replies = list(self.pool.map(self.request, conversations, params))
        self.usage.append({"requests": len(replies), "seconds": time.monotonic() - started,
                           "input_tokens": sum(reply[2] for reply in replies),
                           "output_tokens": sum(reply[3] for reply in replies)})
        return [(text, finish) for text, finish, _, _ in replies]


def test_split(tasks, seed):
    """Tasks of the chain's pools that no split of `split_tasks` uses: the 1,000 after its held-out tasks."""
    math_tasks, mmlu_tasks = tasks
    math_order = random.Random(f"math-{seed}").sample(range(len(math_tasks)), len(math_tasks))
    mmlu_order = random.Random(f"mmlu-{seed}").sample(range(len(mmlu_tasks)), len(mmlu_tasks))
    return {"required": [math_tasks[index] for index in math_order[1900:1900 + TEST_TASKS]],
            "control": [mmlu_tasks[index] for index in mmlu_order[1800:1800 + TEST_TASKS]]}


def scores_of(store, programs, split):
    return {owner: {target: [store.cells[prompt_hash(text), task["id"]] for task in split[target]]
                    for target in TARGETS} for owner, text in programs.items()}


def gains(scores, candidates):
    return {candidate: {target: sum(scores[candidate][target]) - sum(scores[None][target]) for target in TARGETS}
            for candidate in candidates}


def best_qualifying(table, scores, candidates):
    needed = requirements(table)
    totals = gains(scores, candidates)
    passing = [candidate for candidate in candidates if all(totals[candidate][t] >= needed[t] for t in TARGETS)]
    return max(passing, key=lambda candidate: (totals[candidate]["required"], candidate)) if passing else None


class Loop:
    def __init__(self, engine, store, gate, seed, split, test, config, budget, rounds, window):
        self.engine, self.store, self.gate, self.seed = engine, store, gate, seed
        self.split, self.test, self.config = split, test, config
        self.budget, self.rounds, self.window = budget, rounds, window
        self.ledger = PurchaseLedger(store.directory / "purchased.jsonl")
        self.state = store.state

    def spent(self):
        return sum(entry["admission_cells"] for entry in self.state["rounds"])

    def executed(self, action):
        before, usage = len(self.store.cells), len(self.engine.usage)
        started = time.time()
        value = action()
        tokens = {key: sum(entry[key] for entry in self.engine.usage[usage:])
                  for key in ("requests", "input_tokens", "output_tokens")}
        return value, len(self.store.cells) - before, tokens, round(time.time() - started, 1)

    def complete_rows(self, programs):
        return {target: evaluate(self.engine, self.store, list(programs.values()), self.split[target], self.config)
                for target in TARGETS}

    def missing_cells(self, programs, targets=TARGETS):
        return sum((prompt_hash(text), task["id"]) not in self.store.cells
                   for text in programs.values() for target in targets for task in self.split[target])

    def gate_sigma_h(self, programs, table, round_number, left):
        sizes = {target: len(self.split[target]) for target in TARGETS}
        seed = 1_000_003 * self.seed + 7919 * round_number + len(self.gate)
        orders = reading_orders(seed, sizes)
        current = {"parent_hash": prompt_hash(programs[None]), "requirements": requirements(table),
                   "candidate_hashes": {name: prompt_hash(text) for name, text in programs.items() if name}}
        paid = self.ledger.before(round_number)
        predictions = chain_predictions(history_view(self.state, self.store, self.split, current),
                                        len(self.state["rounds"]), paid=paid)
        demand = OnDemandTable(self.engine, self.store, self.config, programs, self.split, orders, *self.window)
        result = sigma_history_certificate(table, demand.rows(), predictions, spending_alpha(round_number), seed,
                                           min(left, full_table_budget(table)), paid=paid,
                                           programs={owner: prompt_hash(text) for owner, text in programs.items()},
                                           orders=orders)
        self.ledger.record(round_number, result["purchased"])
        accepted = result["accepted"] if result["terminal"] == "accept" else None
        return result["terminal"], accepted, {"certificate_cells": result["cells"], "order_seed": seed,
                                              "batches": len(demand.batches), "batch_log": demand.batches}

    def gate_complete(self, programs, table, round_number, left):
        if self.missing_cells(programs) > left:
            return "budget", None, {}
        self.complete_rows(programs)
        scores = scores_of(self.store, programs, self.split)
        accepted = best_qualifying(table, scores, table["candidate_ids"])
        return ("accept" if accepted else "none_better"), accepted, {"gains": gains(scores, table["candidate_ids"])}

    def minibatch(self, round_number, candidate, target):
        rng = random.Random(f"{self.seed}-{round_number}-{candidate}-{target}")
        return [self.split[target][index] for index in rng.sample(range(len(self.split[target])), MINIBATCH)]

    def minibatch_gain(self, programs, round_number, candidate, target):
        tasks = self.minibatch(round_number, candidate, target)
        rows = evaluate(self.engine, self.store, [programs[None], programs[candidate]], tasks, self.config)
        return sum(rows[prompt_hash(programs[candidate])]) - sum(rows[prompt_hash(programs[None])])

    def run_minibatches(self, programs, round_number, targets):
        """Execute every candidate's minibatches, and the parent's cells on them, in one generation call."""
        items = [(programs[owner], task) for candidate in programs if candidate for target in targets
                 for task in self.minibatch(round_number, candidate, target) for owner in (None, candidate)]
        generate_cells(self.engine, self.store, items, self.config)

    def gate_gepa_score(self, programs, table, round_number, left):
        self.run_minibatches(programs, round_number, ("required",))
        admitted = [candidate for candidate in table["candidate_ids"]
                    if self.minibatch_gain(programs, round_number, candidate, "required") > 0]
        if not admitted:
            return "none_better", None, {"admitted": []}
        chosen = {None: programs[None], **{candidate: programs[candidate] for candidate in admitted}}
        if self.missing_cells(chosen) > left:
            return "budget", None, {"admitted": admitted}
        self.complete_rows(chosen)
        scores = scores_of(self.store, chosen, self.split)
        accepted = best_qualifying(table, scores, admitted)
        return ("accept" if accepted else "none_better"), accepted, {"admitted": admitted,
                                                                     "gains": gains(scores, admitted)}

    def gate_gepa_minibatch(self, programs, table, round_number, left):
        self.run_minibatches(programs, round_number, TARGETS)
        for candidate in table["candidate_ids"]:
            if (self.minibatch_gain(programs, round_number, candidate, "required") > 0
                    and self.minibatch_gain(programs, round_number, candidate, "control") >= 0):
                return "accept", candidate, {}
        return "none_better", None, {}

    def test_accuracy(self, program):
        rows = {target: evaluate(self.engine, self.store, [program], self.test[target], self.config)
                for target in TARGETS}
        return {target: accuracy(rows[target][prompt_hash(program)]) for target in TARGETS}

    def round(self, parent, round_number):
        started = time.time()
        (dev_scores, candidates, parsed, requests), proposer_cells, proposer_tokens, proposer_seconds = self.executed(
            lambda: self.propose(parent, round_number))
        identifiers = [f"c{slot}" for slot in range(CANDIDATES)]
        programs = {None: parent, **dict(zip(identifiers, candidates, strict=True))}
        self.state["prompts"].update({prompt_hash(text): text for text in programs.values()})
        table = round_table(round_number, identifiers, self.split)
        left = self.budget - self.spent()
        gate = getattr(self, f"gate_{self.gate}")
        (terminal, accepted, details), cells, tokens, seconds = self.executed(
            lambda: gate(programs, table, round_number, left))
        next_parent = programs[accepted] if accepted else parent
        test, test_cells, _, test_seconds = self.executed(lambda: self.test_accuracy(next_parent))
        return {"round": round_number, "alpha": spending_alpha(round_number), "parent_hash": prompt_hash(parent),
                "candidate_hashes": {name: prompt_hash(text) for name, text in programs.items() if name},
                "requirements": requirements(table), "candidate_parsed": dict(zip(identifiers, parsed, strict=True)),
                "proposer_request_hashes": [prompt_hash(request) for request in requests],
                "dev_parent_accuracy": accuracy(dev_scores), "terminal": terminal, "accepted": accepted,
                "next_parent_hash": prompt_hash(next_parent), "admission_cells": cells,
                "admission_tokens": tokens, "admission_seconds": seconds, "budget_left_before": left,
                "proposer_cells": proposer_cells, "proposer_tokens": proposer_tokens,
                "proposer_seconds": proposer_seconds, "test_next_parent": test, "test_cells": test_cells,
                "test_seconds": test_seconds, "table_cells": full_table_budget(table), "details": details,
                "seconds": round(time.time() - started, 1)}

    def propose(self, parent, round_number):
        dev_scores = evaluate(self.engine, self.store, [parent], self.split["dev"], self.config)[prompt_hash(parent)]
        candidates, parsed, requests, log = propose(self.engine, self.store, parent, self.split["dev"], dev_scores,
                                                    self.seed, round_number, self.config)
        self.store.record_proposals(round_number, log)
        return dev_scores, candidates, parsed, requests

    def run(self):
        rounds = self.state["rounds"]
        parent = self.state["prompts"][rounds[-1]["next_parent_hash"]] if rounds else self.state["initial_prompt"]
        if "test_initial" not in self.state:
            self.state["test_initial"] = self.test_accuracy(parent)
            self.store.save()
        while len(rounds) < self.rounds and self.spent() < self.budget:
            record = self.round(parent, len(rounds) + 1)
            rounds.append(record)
            parent = self.state["prompts"][record["next_parent_hash"]]
            self.store.save()
            print(json.dumps({key: record[key] for key in ("round", "terminal", "accepted", "admission_cells",
                                                           "budget_left_before", "test_next_parent", "seconds")}),
                  flush=True)
            if record["terminal"] in ("budget", "unresolved"):
                break
        self.audit()
        self.store.save()

    def audit(self):
        """Score each accepted candidate and its parent on every evaluation task, outside the budget."""
        audits = self.state.setdefault("audit", {})
        for entry in self.state["rounds"]:
            if not entry["accepted"] or self.gate in ("complete", "gepa_score") or str(entry["round"]) in audits:
                continue
            programs = {None: self.state["prompts"][entry["parent_hash"]],
                        entry["accepted"]: self.state["prompts"][entry["candidate_hashes"][entry["accepted"]]]}
            (_, cells, _, seconds) = self.executed(lambda programs=programs: self.complete_rows(programs))
            scores = scores_of(self.store, programs, self.split)
            table = round_table(entry["round"], [entry["accepted"]], self.split)
            audits[str(entry["round"])] = {"qualifies": best_qualifying(table, scores, [entry["accepted"]]) is not None,
                                           "gains": gains(scores, [entry["accepted"]])[entry["accepted"]],
                                           "cells": cells, "seconds": seconds}
            self.store.save()


def summarize(state):
    rounds = state["rounds"]
    audits = state.get("audit", {})
    accepted = [entry for entry in rounds if entry["accepted"]]
    wrong = sum(not audits[str(entry["round"])]["qualifies"] for entry in accepted if str(entry["round"]) in audits)
    final = rounds[-1]["test_next_parent"] if rounds else state["test_initial"]
    return {"gate": state["gate"], "seed": state["chain_seed"], "rounds": len(rounds),
            "terminals": [entry["terminal"] for entry in rounds], "accepted_rounds": [e["round"] for e in accepted],
            "wrong_acceptances": wrong, "admission_cells": sum(entry["admission_cells"] for entry in rounds),
            "admission_output_tokens": sum(entry["admission_tokens"]["output_tokens"] for entry in rounds),
            "admission_seconds": sum(entry["admission_seconds"] for entry in rounds),
            "test_initial": state["test_initial"], "test_final": final,
            "test_gain": {target: final[target] - state["test_initial"][target] for target in TARGETS},
            "trajectory": [{"round": entry["round"], "cells": sum(e["admission_cells"] for e in rounds[:index + 1]),
                            "test": entry["test_next_parent"]} for index, entry in enumerate(rounds)]}


def run(engine, tasks, args, execution):
    split = split_tasks(*tasks, args.seed, 1500, 100, 300, "math")
    test = test_split(tasks, args.seed)
    store = ChainStore(args.output / f"{args.gate}-s{args.seed:02d}")
    config = {"required": "math", "task_max_tokens": args.task_max_tokens, "proposer": "diverse",
              "max_model_len": args.max_model_len, "initial_prompt": "plain",
              "math_levels": ["Level 3", "Level 4", "Level 5"]}
    if store.state is None:
        initial = INITIAL_PROMPTS["plain"]
        store.state = {"schema": "branchcert-gate-loop-v1", "gate": args.gate, "chain_seed": args.seed,
                       "chain": f"{args.gate}-s{args.seed:02d}", "model": args.model_label, "config": config,
                       "gain": GAIN, "family_alpha": FAMILY_ALPHA, "candidates": CANDIDATES,
                       "budget_cells": args.budget, "round_cap": args.rounds, "minibatch": MINIBATCH,
                       "prefetch": {"window_start": args.window_start, "window_max": args.window_max},
                       "initial_prompt": initial, "prompts": {prompt_hash(initial): initial},
                       "task_ids": {part: [task["id"] for task in values] for part, values in split.items()},
                       "test_task_ids": {target: [task["id"] for task in values] for target, values in test.items()},
                       "rounds": []}
    store.state.setdefault("executions", []).append(execution)
    loop = Loop(engine, store, args.gate, args.seed, split, test, config, args.budget, args.rounds,
                (args.window_start, args.window_max))
    try:
        loop.run()
    except Exception:
        (store.directory / "FAILED").write_text(traceback.format_exc())
        raise
    store.state["summary"] = summarize(store.state)
    store.save()
    (store.directory / "DONE").write_text(json.dumps(store.state["summary"]) + "\n")
    return store.state["summary"]


def load_bank(path):
    bank = json.loads(Path(path).read_text())
    return bank["required"], bank["control"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", choices=GATES, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--task-bank", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000")
    parser.add_argument("--served-model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--model-label", default=MODEL_LABEL)
    parser.add_argument("--budget", type=int, default=4 * 27000)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--window-start", type=int, default=64)
    parser.add_argument("--window-max", type=int, default=256)
    parser.add_argument("--task-max-tokens", type=int, default=8192)
    parser.add_argument("--max-model-len", type=int, default=10240)
    parser.add_argument("--concurrency", type=int, default=512)
    args = parser.parse_args()
    engine = ServerEngine(args.endpoint, args.served_model, args.concurrency, max_model_len=args.max_model_len)
    summary = run(engine, load_bank(args.task_bank), args, {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                          time.gmtime())})
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
