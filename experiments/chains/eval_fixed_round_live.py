import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from branchcert import chain_predictions, full_table_budget, sigma_certificate, sigma_history_certificate
from experiments.chains.on_demand_table import OnDemandTable, generate_cells, order_seed, reading_orders
from experiments.chains.run_sigma_chain import ChainStore, Engine, load_tasks, prompt_hash
from experiments.replays.sigma_history import chain_round


def prepare(record):
    table, scores, programs = chain_round(record, 0)
    previous = record['rounds'][0]
    paid_result = sigma_certificate(table, scores, previous['alpha'], order_seed(record['chain'], 1),
                                    full_table_budget(table), programs=programs, trace=True)
    paid = paid_result['purchased']
    historical = {}
    for program, target, index in paid:
        owner = next(owner for owner, identity in programs.items() if identity == program)
        historical[program, target, index] = scores[owner][target][index]
    current_table, _, current_programs = chain_round(record, 1)
    current = record['rounds'][1]
    prediction = chain_predictions(record, 1, paid=paid)
    return {
        'schema': 'branchcert-fixed-round-live-input-v1',
        'chain': record['chain'], 'round': 2, 'model': record['model'], 'config': record['config'],
        'table': current_table, 'alpha': current['alpha'], 'order_seed': order_seed(record['chain'], 2),
        'programs': {'parent' if owner is None else owner: record['prompts'][identity]
                     for owner, identity in current_programs.items()},
        'program_hashes': {'parent' if owner is None else owner: identity
                           for owner, identity in current_programs.items()},
        'history': [{'program': program, 'target': target, 'index': index, 'score': score}
                    for (program, target, index), score in sorted(historical.items())],
        'predictions': {owner: {target: [values.tolist() for values in pred]
                               for target, pred in targets.items()} for owner, targets in prediction.items()},
        'history_physical_acquisition_cells': full_table_budget(table),
        'history_certificate': {'terminal': paid_result['terminal'], 'accepted': paid_result['accepted'],
                                'cells': paid_result['cells']},
        'prefetch': {'window_start': 64, 'window_max': 256},
    }


def evaluate(engine, frozen, tasks, output, method, window=None, first_window=0):
    from branchcert import TaskPrediction
    output.mkdir(parents=True, exist_ok=True)
    store = ChainStore(output)
    programs = {None if owner == 'parent' else owner: text for owner, text in frozen['programs'].items()}
    identities = {None if owner == 'parent' else owner: value for owner, value in frozen['program_hashes'].items()}
    table = frozen['table']
    split = {target: [tasks[identifier] for identifier in ids] for target, ids in table['task_ids'].items()}
    paid = frozenset((row['program'], row['target'], row['index']) for row in frozen['history'])
    history_keys = set()
    for row in frozen['history']:
        key = row['program'], split[row['target']][row['index']]['id']
        store.cells[key] = row['score']
        history_keys.add(key)
    predictions = {owner: {target: TaskPrediction(*value) for target, value in targets.items()}
                   for owner, targets in frozen['predictions'].items()}
    orders = reading_orders(frozen['order_seed'], {target: len(values) for target, values in split.items()})
    window = window or (frozen['prefetch']['window_start'], frozen['prefetch']['window_max'])
    demand = OnDemandTable(engine, store, frozen['config'], programs, split, orders, *window, first_window)
    report = {'schema': 'branchcert-fixed-round-live-result-v1', 'chain': frozen['chain'], 'round': 2,
              'method': method, 'status': 'running', 'started_utc': datetime.now(UTC).isoformat(),
              'history_cells_paid': len(paid),
              'history_physical_acquisition_cells': frozen['history_physical_acquisition_cells'], 'history_cost_source': 'Round 1 Sigma order 0 certificate trace',
              'budget_cells': full_table_budget(table), 'order_seed': frozen['order_seed'],
              'prefetch': {'window_start': window[0], 'window_max': window[1], 'first_window': first_window}}
    path = output / 'result.json'
    path.write_text(json.dumps(report, indent=2) + '\n')
    started = time.monotonic()
    try:
        common = dict(paid=paid, programs=identities, orders=orders)
        if method == 'complete':
            # The score-and-keep baseline: every cell of the round in one generation call, history cells cached.
            generate_cells(engine, store, [(text, task) for text in programs.values()
                                           for rows in split.values() for task in rows], frozen['config'])
            report.update(status='complete', fresh_table={
                owner or 'parent': {target: ''.join(str(store.cells[prompt_hash(text), task['id']]) for task in rows)
                                    for target, rows in split.items()} for owner, text in programs.items()})
        elif method == 'sigma':
            result = sigma_certificate(table, demand.rows(), frozen['alpha'], frozen['order_seed'],
                                       report['budget_cells'], trace=True, **common)
        else:
            result = sigma_history_certificate(table, demand.rows(), predictions, frozen['alpha'],
                                               frozen['order_seed'], report['budget_cells'], **common)
        if method != 'complete':
            report.update(status='complete', terminal=result['terminal'], accepted=result['accepted'],
                          certificate_cells=result['cells'], purchased=sorted(result['purchased']),
                          rows_read={f'{owner or "parent"}:{target}': sorted(indices)
                                     for (owner, target), indices in result['read'].items()})
    except BaseException as error:
        report.update(status='failed', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report.update(finished_utc=datetime.now(UTC).isoformat(), seconds=time.monotonic() - started,
                      incremental_physical_cells=len(set(store.cells) - history_keys),
                      generation_usage=engine.usage, batch_log=demand.batches)
        path.write_text(json.dumps(report, indent=2) + '\n')
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', type=Path)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--method', choices=('sigma', 'sigma_h', 'complete'))
    parser.add_argument('--window', type=int, nargs=2, metavar=('START', 'MAX'))
    parser.add_argument('--first-window', type=int, default=0)
    parser.add_argument('--gpu-memory-utilization', type=float, default=0.85)
    parser.add_argument('--max-num-seqs', type=int)
    parser.add_argument('--model')
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--tasks-json', type=Path)
    args = parser.parse_args()
    if args.prepare:
        args.output.write_text(json.dumps(prepare(json.loads(args.prepare.read_text()))) + '\n')
        return
    frozen = json.loads(args.input.read_text())
    if args.tasks_json:
        tasks = {row['id']: row for row in json.loads(args.tasks_json.read_text())}
    else:
        required, control = load_tasks(args.data_root, 'math', ['Level 3', 'Level 4', 'Level 5'])
        tasks = {row['id']: row for row in required + control}
    engine = Engine(args.model, frozen['config']['max_model_len'], args.gpu_memory_utilization, args.max_num_seqs)
    print(json.dumps(evaluate(engine, frozen, tasks, args.output, args.method, args.window, args.first_window)))


if __name__ == '__main__':
    main()
