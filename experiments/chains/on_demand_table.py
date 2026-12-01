import json
import random
import time

from experiments.chains.run_sigma_chain import GAIN, prompt_hash, score_response

TARGETS = ("required", "control")
ORDER_TRAJECTORY = 0


def order_seed(name, round_number):
    return 1_000_003 * ORDER_TRAJECTORY + 7919 * round_number + len(name)


def reading_orders(seed, sizes):
    rng = random.Random(seed)
    return {target: rng.sample(range(sizes[target]), sizes[target]) for target in TARGETS}


def generate_cells(engine, store, items, config):
    pending = {}
    for prompt, task in items:
        pending.setdefault((prompt_hash(prompt), task["id"]), (prompt, task))
    pending = {key: value for key, value in pending.items() if key not in store.cells}
    if not pending:
        return 0
    chosen = list(pending.values())
    conversations = [[{"role": "system", "content": prompt}, {"role": "user", "content": task["text"]}]
                     for prompt, task in chosen]
    params = engine.sampling_params(temperature=0.0, max_tokens=config["task_max_tokens"])
    responses = engine.chat(conversations, params)
    store.record_cells([(prompt_hash(prompt), task, response, score_response(task, *response))
                        for (prompt, task), response in zip(chosen, responses, strict=True)])
    return len(chosen)


class OnDemandTable:
    def __init__(self, engine, store, config, programs, tasks, orders, window_start, window_max, first_window=0):
        self.engine, self.store, self.config = engine, store, config
        self.first_window = first_window
        self.programs, self.tasks, self.orders = programs, tasks, orders
        self.candidates = [owner for owner in programs if owner is not None]
        self.position = {target: {index: position for position, index in enumerate(order)}
                         for target, order in orders.items()}
        self.next_position = {(owner, target): 0 for owner in self.candidates for target in TARGETS}
        self.window = {}
        self.window_start, self.window_max = window_start, window_max
        self.recent = None
        self.generated = set()
        self.batches = []

    def rows(self):
        return {owner: {target: OnDemandRow(self, owner, target) for target in TARGETS} for owner in self.programs}

    def key(self, owner, target, index):
        return prompt_hash(self.programs[owner]), self.tasks[target][index]["id"]

    def value(self, owner, target, index):
        if self.key(owner, target, index) not in self.store.cells:
            self.fetch(owner, target, index)
        if owner is not None:
            self.next_position[owner, target] = self.position[target][index] + 1
            self.recent = owner
        return self.store.cells[self.key(owner, target, index)]

    def reader_at(self, target, position):
        ranked = [self.recent, *self.candidates] if self.recent is not None else self.candidates
        return next((owner for owner in ranked if self.next_position[owner, target] == position), None)

    def window_for(self, reader, target):
        size = min(self.window.get((reader, target), self.window_start // 2) * 2, self.window_max)
        self.window[reader, target] = size
        return size

    def fetch(self, owner, target, index):
        if self.first_window:
            # One speculative batch: the first cells of every row on every target, so the bulk of the reads share
            # one large generation call instead of many dependent windows.
            first, self.first_window = self.first_window, 0
            missing = [(program, name, other) for name, order in self.orders.items() for other in order[:first]
                       for program in self.programs if self.key(program, name, other) not in self.store.cells]
            started = time.time()
            count = generate_cells(self.engine, self.store, [(self.programs[program], self.tasks[name][other])
                                                             for program, name, other in missing], self.config)
            self.generated |= {(prompt_hash(self.programs[program]), name, other) for program, name, other in missing}
            self.batches.append({"kind": "first_window", "target": None, "reader": None, "position": 0,
                                 "requests": count, "seconds": round(time.time() - started, 1)})
            if self.key(owner, target, index) in self.store.cells:
                return
        position = self.position[target][index]
        reader = owner if owner is not None else self.reader_at(target, position)
        if reader is None:
            wanted = [(None, other) for other in range(len(self.tasks[target]))]
            kind = "parent_completion"
        else:
            span = self.orders[target][position:position + self.window_for(reader, target)]
            wanted = [(program, other) for other in span for program in (None, reader)]
            kind = "prefix"
        missing = [(program, other) for program, other in wanted
                   if self.key(program, target, other) not in self.store.cells]
        started = time.time()
        count = generate_cells(self.engine, self.store, [(self.programs[program], self.tasks[target][other])
                                                         for program, other in missing], self.config)
        self.generated |= {(prompt_hash(self.programs[program]), target, other) for program, other in missing}
        self.batches.append({"kind": kind, "target": target, "reader": reader, "position": position,
                             "requests": count, "seconds": round(time.time() - started, 1)})


class OnDemandRow:
    def __init__(self, table, owner, target):
        self.table, self.owner, self.target = table, owner, target

    def __getitem__(self, index):
        return self.table.value(self.owner, self.target, index)

    def __len__(self):
        return len(self.table.tasks[self.target])


def table_bits(store, program, tasks):
    return "".join(str(store.cells.get((prompt_hash(program), task["id"]), 0)) for task in tasks)


def history_view(state, store, split, current):
    views = []
    for entry in [*state["rounds"], current]:
        names = {"parent": entry["parent_hash"], **entry["candidate_hashes"]}
        views.append({"parent_hash": entry["parent_hash"], "candidate_hashes": entry["candidate_hashes"],
                      "requirements": entry["requirements"],
                      "table": {name: {target: table_bits(store, state["prompts"][program_hash], split[target])
                                       for target in TARGETS} for name, program_hash in names.items()}})
    return {"rounds": views}


class PurchaseLedger:
    def __init__(self, path):
        self.path = path
        entries = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        self.rounds = {entry["round"]: {tuple(key) for key in entry["purchased"]} for entry in entries}

    def before(self, round_number):
        return frozenset().union(*(keys for number, keys in self.rounds.items() if number < round_number))

    def record(self, round_number, purchased):
        with self.path.open("a") as ledger:
            ledger.write(json.dumps({"round": round_number, "purchased": sorted(purchased)}) + "\n")
        self.rounds[round_number] = set(purchased)


def round_table(round_number, identifiers, split):
    return {"round": round_number, "candidate_ids": identifiers,
            "task_ids": {target: [task["id"] for task in split[target]] for target in TARGETS},
            "thresholds": {"required": GAIN, "control": -GAIN}}
