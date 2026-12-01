import argparse
import concurrent.futures
import hashlib
import json
import math
import multiprocessing
import os
import random
import re
import time
import traceback
from pathlib import Path

from branchcert import parent_first_exact, requirements, sigma_certificate

INITIAL_PROMPTS = {
    "plain": "You are a helpful assistant. Answer the question and write the final answer on the last line.",
    "answer-only": "Reply with the final answer only.",
}
READING_ORDERS = range(8)
SIGMA_VERSIONS = {"full": {"one_sided": True, "wide": True, "lazy_parent": True},
                  "first": {"one_sided": False, "wide": False, "lazy_parent": False}}
CANDIDATES = 8
GAIN = 0.02
FAMILY_ALPHA = 0.05
PROPOSER_MAX_TOKENS = 1024
PROPOSER_ATTEMPTS = 3
FAILURE_EXAMPLES = 4
EDIT_DIRECTIONS = (
    "Add an explicit verification step that rechecks the result before the final answer.",
    "Rewrite the answer-format instructions so the required final line is unambiguous.",
    "Add concise problem-solving heuristics that target the failure patterns shown.",
    "Make the prompt shorter and more focused while keeping what already works.",
    "Add guidance on reading the question carefully and identifying exactly which quantity is asked for.",
    "Restructure the prompt as a short numbered procedure the assistant follows on every question.",
    "Add guidance on careful arithmetic, units, and large, negative, or fractional numbers.",
    "Take a substantially different approach from the current prompt.",
)
LETTERS = "ABCD"
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")

PROPOSER_TEMPLATE = """You are improving the system prompt of an AI assistant. The same system prompt is used for {required_description}, and for multiple-choice knowledge questions across academic subjects, scored by exact match of the chosen option letter.

Current system prompt:
<prompt>
{parent}
</prompt>

On a development set of math problems the current system prompt answered {correct} of {total} correctly. Examples of failures:

{failures}
{direction}
Write one improved system prompt that fixes these failures and keeps the multiple-choice answers correct. Reply with the new system prompt only, enclosed between <prompt> and </prompt>."""


def prompt_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def spending_alpha(round_number):
    return FAMILY_ALPHA * 6 / (math.pi ** 2 * round_number ** 2)


def parse_number(text):
    matches = NUMBER.findall(text)
    if not matches:
        return None
    try:
        return float(matches[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def final_number(response):
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", response)
    value = parse_number(boxed[-1]) if boxed else None
    return parse_number(response) if value is None else value


def gsm_correct(response, gold):
    value = final_number(response)
    return int(value is not None and abs(value - gold) < 1e-6)


def gsm_hard_correct(response, gold):
    value = final_number(response)
    if value is None:
        return 0
    if float(gold).is_integer():
        return int(abs(value - gold) < 1e-6)
    return int(round(value, 2) == round(gold, 2) or abs(value - gold) <= 1e-4 * abs(gold))


def last_boxed(text):
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth, index = 0, start + len("\\boxed")
    for position in range(index, len(text)):
        depth += {"{": 1, "}": -1}.get(text[position], 0)
        if depth == 0:
            return text[index + 1:position]
    return None


def math_correct(response, gold):
    from math_verify import parse, verify
    try:
        return int(verify(parse(f"${gold}$"), parse(response)))
    except Exception:
        return 0


def mmlu_letter(response, choices):
    boxed = re.findall(r"\\boxed\{\s*\(?([ABCD])\)?\s*\}", response)
    if boxed:
        return boxed[-1]
    stated = re.findall(r"(?i:answer)\s*(?:(?i:is))?\s*[:：\-]?\s*\**\s*\(?([ABCD])\)?(?![A-Za-z])", response)
    if stated:
        return stated[-1]
    lines = [line.strip() for line in response.strip().splitlines() if line.strip()]
    last = lines[-1] if lines else ""
    standalone = re.findall(r"(?<![A-Za-z])\(?([ABCD])\)?(?![A-Za-z])", last)
    if standalone:
        return standalone[-1]
    named = [letter for letter, choice in zip(LETTERS, choices) if choice.strip() and choice.strip().lower() in last.lower()]
    return named[-1] if len(named) == 1 else None


REQUIRED_DESCRIPTIONS = {
    "gsm8k": "grade-school math word problems, scored by exact match of the final number",
    "gsmhard": "math word problems with large or unusual numbers, scored by match of the final number",
    "math": "competition mathematics problems, scored by mathematical equivalence of the final answer",
}
MATH_SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
                 "prealgebra", "precalculus")


def load_required(family, math_levels):
    from datasets import load_dataset
    if family == "gsm8k":
        rows = load_dataset("openai/gsm8k", "main", split="test")
        return [{"id": f"gsm-{index}", "kind": "gsm8k", "text": row["question"],
                 "gold": float(row["answer"].split("####")[-1].strip().replace(",", ""))}
                for index, row in enumerate(rows)]
    if family == "gsmhard":
        rows = load_dataset("reasoning-machines/gsm-hard", split="train")
        return [{"id": f"gsmhard-{index}", "kind": "gsmhard", "text": row["input"], "gold": float(row["target"])}
                for index, row in enumerate(rows)]
    tasks = []
    for subject in MATH_SUBJECTS:
        rows = load_dataset("EleutherAI/hendrycks_math", subject, split="test")
        tasks += [{"id": f"math-{subject}-{index}", "kind": "math", "text": row["problem"],
                   "gold": last_boxed(row["solution"]), "level": row["level"]}
                  for index, row in enumerate(rows)
                  if last_boxed(row["solution"]) and row["level"] in math_levels]
    return tasks


def gold_text(task):
    return f"{task['gold']:g}" if isinstance(task["gold"], float) else str(task["gold"])


def load_tasks(data_root, family, math_levels):
    os.environ.setdefault("HF_HOME", str(data_root))
    from datasets import load_dataset
    mmlu = load_dataset("cais/mmlu", "all", split="test")
    gsm_tasks = load_required(family, math_levels)
    mmlu_tasks = [{"id": f"mmlu-{index}", "kind": "choice", "subject": row["subject"], "choices": row["choices"],
                   "gold": LETTERS[row["answer"]],
                   "text": row["question"].strip() + "\n\n" + "\n".join(
                       f"{letter}. {choice}" for letter, choice in zip(LETTERS, row["choices"]))}
                  for index, row in enumerate(mmlu)]
    return gsm_tasks, mmlu_tasks


def split_tasks(gsm_tasks, mmlu_tasks, chain_seed, evaluation, dev, heldout, family):
    gsm_order = random.Random(f"{family}-{chain_seed}").sample(range(len(gsm_tasks)), len(gsm_tasks))
    mmlu_order = random.Random(f"mmlu-{chain_seed}").sample(range(len(mmlu_tasks)), len(mmlu_tasks))
    return {
        "required": [gsm_tasks[index] for index in gsm_order[:evaluation]],
        "dev": [gsm_tasks[index] for index in gsm_order[evaluation:evaluation + dev]],
        "heldout_required": [gsm_tasks[index] for index in gsm_order[evaluation + dev:evaluation + dev + heldout]],
        "control": [mmlu_tasks[index] for index in mmlu_order[:evaluation]],
        "heldout_control": [mmlu_tasks[index] for index in mmlu_order[evaluation:evaluation + heldout]],
    }


def stated_answer(response):
    boxed = last_boxed(response)
    if boxed is not None:
        return boxed
    stated = re.findall(r"(?i:final answer|answer)\s*(?:(?i:is))?\s*[:：]\s*([^\n]+)", response)
    return stated[-1].strip() if stated else None


def score_response(task, response, finish_reason):
    if finish_reason == "length":
        response = stated_answer(response)
        if response is None:
            return 0
    if task["kind"] == "gsm8k":
        return gsm_correct(response, task["gold"])
    if task["kind"] == "gsmhard":
        return gsm_hard_correct(response, task["gold"])
    if task["kind"] == "math":
        return math_correct(response, task["gold"])
    return int(mmlu_letter(response, task["choices"]) == task["gold"])


class Engine:
    def __init__(self, model_path, max_model_len, gpu_memory_utilization=0.85, max_num_seqs=None):
        from vllm import LLM, SamplingParams
        self.sampling_params = SamplingParams
        self.usage = []
        self.llm = LLM(model=model_path, dtype="bfloat16", max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization,
                       **({} if max_num_seqs is None else {"max_num_seqs": max_num_seqs}),
                       seed=0, enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0})

    def chat(self, conversations, params):
        started = time.monotonic()
        outputs = self.llm.chat(conversations, params, use_tqdm=False,
                                chat_template_kwargs={"enable_thinking": False})
        self.usage.append({"requests": len(outputs), "seconds": time.monotonic() - started,
                           "input_tokens": sum(len(output.prompt_token_ids) for output in outputs),
                           "output_tokens": sum(len(output.outputs[0].token_ids) for output in outputs)})
        return [(output.outputs[0].text, output.outputs[0].finish_reason) for output in outputs]


class ChainStore:
    def __init__(self, directory):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.state_path = directory / "chain.json"
        self.cells_path = directory / "cells.jsonl"
        self.raw_path = directory / "raw_outputs.jsonl"
        self.cells = {}
        self.responses = {}
        self.truncated = {}
        if self.cells_path.exists():
            for line in self.cells_path.read_text().splitlines():
                entry = json.loads(line)
                self.cells[entry["prompt"], entry["task"]] = entry["score"]
                self.truncated[entry["prompt"], entry["task"]] = entry["truncated"]
        if self.raw_path.exists():
            for line in self.raw_path.read_text().splitlines():
                entry = json.loads(line)
                if entry["kind"] == "task":
                    self.responses[entry["prompt"], entry["task"]] = entry["response"]
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else None

    def record_cells(self, entries):
        with self.cells_path.open("a") as cells, self.raw_path.open("a") as raw:
            for prompt_key, task, (response, finish_reason), score in entries:
                self.cells[prompt_key, task["id"]] = score
                self.responses[prompt_key, task["id"]] = response
                self.truncated[prompt_key, task["id"]] = finish_reason == "length"
                cells.write(json.dumps({"prompt": prompt_key, "task": task["id"], "score": score,
                                        "truncated": finish_reason == "length"}) + "\n")
                raw.write(json.dumps({"kind": "task", "prompt": prompt_key, "task": task["id"],
                                      "response": response, "finish_reason": finish_reason}) + "\n")

    def record_proposals(self, round_number, entries):
        with self.raw_path.open("a") as raw:
            for entry in entries:
                raw.write(json.dumps({"kind": "proposal", "round": round_number, **entry}) + "\n")

    def save(self):
        temporary = self.state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.state, indent=1) + "\n")
        temporary.replace(self.state_path)


def evaluate(engine, store, prompts, tasks, config):
    pending = {(prompt_hash(prompt), task["id"]): (prompt, task) for prompt in prompts for task in tasks
               if (prompt_hash(prompt), task["id"]) not in store.cells}
    if pending:
        items = list(pending.values())
        conversations = [[{"role": "system", "content": prompt}, {"role": "user", "content": task["text"]}]
                         for prompt, task in items]
        params = engine.sampling_params(temperature=0.0, max_tokens=config["task_max_tokens"])
        responses = engine.chat(conversations, params)
        store.record_cells([(prompt_hash(prompt), task, response, score_response(task, *response))
                            for (prompt, task), response in zip(items, responses)])
    return {prompt_hash(prompt): [store.cells[prompt_hash(prompt), task["id"]] for task in tasks]
            for prompt in prompts}


def last_line(text):
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    return lines[-1] if lines else ""


def failure_summary(store, parent, dev_tasks, dev_scores, sampler=None):
    failures = [task for task, score in zip(dev_tasks, dev_scores) if not score]
    failures = sampler.sample(failures, min(FAILURE_EXAMPLES, len(failures))) if sampler else failures[:FAILURE_EXAMPLES]
    blocks = [f"Problem: {task['text'][:600]}\nExpected final answer: {gold_text(task)}\n"
              f"Assistant's last line: {last_line(store.responses[prompt_hash(parent), task['id']])[:240]}"
              for task in failures]
    return "\n\n".join(blocks) if blocks else "No failures on this development set."


def extract_prompt(text):
    enclosed = re.findall(r"<prompt>(.*?)</prompt>", text, flags=re.DOTALL)
    if enclosed and enclosed[-1].strip():
        return enclosed[-1].strip(), True
    if "<prompt>" in text:
        tail = text.split("<prompt>")[-1].strip()
        if tail:
            return tail, False
    return text.strip(), False


def proposer_request(store, parent, dev_tasks, dev_scores, config, chain_seed, round_number, slot):
    diverse = config["proposer"] == "diverse"
    sampler = random.Random(f"{chain_seed}-{round_number}-{slot}") if diverse else None
    direction = f"\nEdit direction for this revision: {EDIT_DIRECTIONS[slot % len(EDIT_DIRECTIONS)]}\n" if diverse else ""
    return PROPOSER_TEMPLATE.format(required_description=REQUIRED_DESCRIPTIONS[config["required"]], parent=parent,
                                    correct=sum(dev_scores), total=len(dev_scores), direction=direction,
                                    failures=failure_summary(store, parent, dev_tasks, dev_scores, sampler))


def propose(engine, store, parent, dev_tasks, dev_scores, chain_seed, round_number, config):
    requests = [proposer_request(store, parent, dev_tasks, dev_scores, config, chain_seed, round_number, slot)
                for slot in range(CANDIDATES)]
    proposals = [None] * CANDIDATES
    log = []
    for attempt in range(PROPOSER_ATTEMPTS):
        missing = [slot for slot in range(CANDIDATES) if proposals[slot] is None or not proposals[slot][1]]
        if not missing:
            break
        conversations = [[{"role": "user", "content": requests[slot]}] for slot in missing]
        params = [engine.sampling_params(temperature=0.8, top_p=0.95, max_tokens=PROPOSER_MAX_TOKENS,
                                         seed=chain_seed * 1000003 + round_number * 1009 + attempt * 97 + slot)
                  for slot in missing]
        texts = [text for text, _ in engine.chat(conversations, params)]
        for slot, text in zip(missing, texts):
            extracted, parsed = extract_prompt(text)
            log.append({"slot": slot, "attempt": attempt, "parsed": parsed, "response": text})
            if extracted and (proposals[slot] is None or parsed):
                proposals[slot] = (extracted, parsed)
    candidates = [proposal[0] if proposal else parent for proposal in proposals]
    return candidates, [bool(proposal and proposal[1]) for proposal in proposals], requests, log


def sigma_run(arguments):
    table, scores, alpha, seed, budget, version = arguments
    return {"order_seed": seed, **sigma_certificate(table, scores, alpha, seed, budget, **SIGMA_VERSIONS[version])}


def sigma_runs(pool, table, scores, alpha, budget):
    jobs = [(table, scores, alpha, seed, budget, version) for version in SIGMA_VERSIONS for seed in READING_ORDERS]
    runs = list(pool.map(sigma_run, jobs))
    return {version: [run for job, run in zip(jobs, runs) if job[-1] == version] for version in SIGMA_VERSIONS}


def bits(values):
    return "".join(str(value) for value in values)


def accuracy(values):
    return sum(values) / len(values)


def run_round(engine, store, split, parent, chain_seed, round_number, config, pool):
    started = time.time()
    dev_scores = evaluate(engine, store, [parent], split["dev"], config)[prompt_hash(parent)]
    candidates, parsed, requests, log = propose(engine, store, parent, split["dev"], dev_scores, chain_seed,
                                                round_number, config)
    store.record_proposals(round_number, log)
    identifiers = [f"c{slot}" for slot in range(CANDIDATES)]
    programs = {"parent": parent, **dict(zip(identifiers, candidates))}
    rows = {target: evaluate(engine, store, list(programs.values()), split[target], config)
            for target in ("required", "control")}
    table = {"round": round_number, "parent_id": "parent", "candidate_ids": identifiers,
             "task_ids": {target: [task["id"] for task in split[target]] for target in ("required", "control")},
             "thresholds": {"required": GAIN, "control": -GAIN},
             "scores": {program: {target: rows[target][prompt_hash(text)] for target in ("required", "control")}
                        for program, text in programs.items()}}
    scores = {None if program == "parent" else program: values for program, values in table["scores"].items()}
    needed = requirements(table)
    qualifying = sorted(candidate for candidate in identifiers
                        if all(sum(scores[candidate][target]) - sum(scores[None][target]) >= needed[target]
                               for target in ("required", "control")))
    budget = (CANDIDATES + 1) * sum(len(tasks) for tasks in table["task_ids"].values())
    alpha = spending_alpha(round_number)
    versions = sigma_runs(pool, table, scores, alpha, budget)
    sigma = versions["full"]
    exact = parent_first_exact(table, scores, budget)
    accepted = sigma[0]["accepted"] if sigma[0]["terminal"] == "accept" else None
    next_parent = programs[accepted] if accepted else parent
    heldout = {target: evaluate(engine, store, [parent, next_parent], split[f"heldout_{target}"], config)
               for target in ("required", "control")}
    record = {
        "round": round_number, "alpha": alpha, "budget_cells": budget, "requirements": needed,
        "parent_hash": prompt_hash(parent),
        "candidate_hashes": {program: prompt_hash(text) for program, text in programs.items() if program != "parent"},
        "candidate_parsed": dict(zip(identifiers, parsed)),
        "proposer_request_hashes": [prompt_hash(request) for request in requests],
        "dev_parent_accuracy": accuracy(dev_scores),
        "table": {program: {target: bits(values) for target, values in rows_.items()}
                  for program, rows_ in table["scores"].items()},
        "accuracy": {program: {target: accuracy(values) for target, values in rows_.items()}
                     for program, rows_ in table["scores"].items()},
        "truncation": {program: {target: accuracy([int(store.truncated[prompt_hash(text), task["id"]])
                                                        for task in split[target]])
                                 for target in ("required", "control")} for program, text in programs.items()},
        "qualifying": qualifying,
        "sigma": sigma,
        "sigma_first_version": versions["first"],
        "wrong_acceptances_first_version": sum(run["terminal"] == "accept" and run["accepted"] not in qualifying
                                               for run in versions["first"]),
        "parent_first_exact": exact,
        "accepted": accepted,
        "next_parent_hash": prompt_hash(next_parent),
        "wrong_acceptance": bool(accepted and accepted not in qualifying),
        "wrong_acceptances_across_orders": sum(run["terminal"] == "accept" and run["accepted"] not in qualifying
                                               for run in sigma),
        "exact_agrees_with_sigma": (exact["terminal"] == sigma[0]["terminal"]
                                    and (exact["terminal"] != "accept" or exact["accepted"] in qualifying)),
        "heldout": {"parent": {target: accuracy(heldout[target][prompt_hash(parent)]) for target in heldout},
                    "next_parent": {target: accuracy(heldout[target][prompt_hash(next_parent)]) for target in heldout}},
        "seconds": round(time.time() - started, 1),
    }
    return record, programs, next_parent


def summarize(state):
    rounds = state["rounds"]
    state["summary"] = {
        "rounds": len(rounds),
        "accepted_rounds": [entry["round"] for entry in rounds if entry["accepted"]],
        "wrong_acceptances": sum(entry["wrong_acceptance"] for entry in rounds),
        "wrong_acceptances_across_orders": sum(entry["wrong_acceptances_across_orders"] for entry in rounds),
        "orders_per_round": len(READING_ORDERS),
        "alpha_spent": sum(entry["alpha"] for entry in rounds),
        "sigma_cells_order0": sum(entry["sigma"][0]["cells"] for entry in rounds),
        "sigma_first_version_cells_order0": sum(entry.get("sigma_first_version", entry["sigma"])[0]["cells"]
                                                for entry in rounds),
        "exact_cells": sum(entry["parent_first_exact"]["cells"] for entry in rounds),
        "complete_cells": sum(entry["budget_cells"] for entry in rounds),
        "initial_heldout": rounds[0]["heldout"]["parent"] if rounds else None,
        "final_heldout": rounds[-1]["heldout"]["next_parent"] if rounds else None,
    }


def run_chain(engine, tasks, root, chain_seed, target_rounds, sizes, model_label, execution, config, pool):
    name = f"{sizes['label']}s{chain_seed:02d}"
    store = ChainStore(root / name)
    split = split_tasks(*tasks, chain_seed, sizes["evaluation"], sizes["dev"], sizes["heldout"], config["required"])
    initial_prompt = INITIAL_PROMPTS[config["initial_prompt"]]
    if store.state is None:
        store.state = {"schema": "branchcert-sigma-chain-v1", "chain": name, "chain_seed": chain_seed,
                       "model": model_label, "initial_prompt": initial_prompt, "config": config,
                       "gain": GAIN, "family_alpha": FAMILY_ALPHA, "candidates": CANDIDATES,
                       "reading_orders": list(READING_ORDERS),
                       "task_ids": {part: [task["id"] for task in values] for part, values in split.items()},
                       "prompts": {prompt_hash(initial_prompt): initial_prompt}, "rounds": []}
    state = store.state
    state.setdefault("executions", []).append({**execution, "target_rounds": target_rounds,
                                               "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    parent = state["prompts"][state["rounds"][-1]["next_parent_hash"]] if state["rounds"] else initial_prompt
    (store.directory / "FAILED").unlink(missing_ok=True)
    try:
        while len(state["rounds"]) < target_rounds:
            record, programs, parent = run_round(engine, store, split, parent, chain_seed, len(state["rounds"]) + 1,
                                                 config, pool)
            state["prompts"].update({prompt_hash(text): text for text in programs.values()})
            state["rounds"].append(record)
            summarize(state)
            store.save()
            print(json.dumps({"chain": name, "round": record["round"], "accepted": record["accepted"],
                              "qualifying": record["qualifying"], "sigma0": record["sigma"][0],
                              "exact": record["parent_first_exact"], "seconds": record["seconds"]}), flush=True)
    except Exception:
        (store.directory / "FAILED").write_text(traceback.format_exc())
        raise
    (store.directory / "DONE").write_text(json.dumps({"rounds": len(state["rounds"]),
                                                      "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-label", default="Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schedule", nargs="+", required=True)
    parser.add_argument("--evaluation", type=int, default=300)
    parser.add_argument("--dev", type=int, default=100)
    parser.add_argument("--heldout", type=int, default=300)
    parser.add_argument("--label", default="")
    parser.add_argument("--source-revision", default="")
    parser.add_argument("--execution-id", default="")
    parser.add_argument("--required", choices=sorted(REQUIRED_DESCRIPTIONS), default="gsm8k")
    parser.add_argument("--task-max-tokens", type=int, default=4096)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--proposer", choices=("fixed", "diverse"), default="fixed")
    parser.add_argument("--initial-prompt", choices=sorted(INITIAL_PROMPTS), default="plain")
    parser.add_argument("--math-levels", nargs="+", default=["Level 1", "Level 2", "Level 3", "Level 4", "Level 5"])
    args = parser.parse_args()
    sizes = {"evaluation": args.evaluation, "dev": args.dev, "heldout": args.heldout, "label": args.label}
    config = {"required": args.required, "task_max_tokens": args.task_max_tokens, "proposer": args.proposer,
              "max_model_len": args.max_model_len, "initial_prompt": args.initial_prompt}
    if args.required == "math":
        config["math_levels"] = args.math_levels
    tasks = load_tasks(args.data_root, args.required, args.math_levels)
    engine = Engine(args.model, args.max_model_len)
    import vllm
    execution = {"execution_id": args.execution_id, "source_revision": args.source_revision, "host": "gpu-node",
                 "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "vllm": vllm.__version__}
    pool = concurrent.futures.ProcessPoolExecutor(2 * len(READING_ORDERS),
                                                  mp_context=multiprocessing.get_context("spawn"))
    for entry in args.schedule:
        chain_seed, target_rounds = map(int, entry.split(":"))
        run_chain(engine, tasks, args.output, chain_seed, target_rounds, sizes, args.model_label, execution, config, pool)


if __name__ == "__main__":
    main()
