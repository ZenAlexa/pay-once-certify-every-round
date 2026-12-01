import argparse
import json
from pathlib import Path

from branchcert import qualifying
from experiments.chains.run_sigma_chain import score_response
from experiments.replays.sigma_history import chain_round


def analyze(directory, frozen, original, tasks):
    result = json.loads((directory / 'result.json').read_text())
    if result['status'] != 'complete':
        raise ValueError('Fixed-round execution is incomplete')
    table, scores, programs = chain_round(original, 1)
    source = {(programs[owner], task): values[index] for owner, targets in scores.items()
              for target, values in targets.items() for index, task in enumerate(table['task_ids'][target])}
    cells = {}
    for line in (directory / 'cells.jsonl').read_text().splitlines():
        row = json.loads(line)
        key = row['prompt'], row['task']
        if key in cells:
            raise ValueError('Repeated physical cell')
        cells[key] = row
    rescored = set()
    for line in (directory / 'raw_outputs.jsonl').read_text().splitlines():
        row = json.loads(line)
        key = row['prompt'], row['task']
        if key not in cells or key in rescored:
            raise ValueError('Raw output and physical cell identities differ')
        value = score_response(tasks[row['task']], row['response'], row['finish_reason'])
        if value != cells[key]['score']:
            raise ValueError('Raw-response score differs')
        rescored.add(key)
    if rescored != set(cells) or len(cells) != result['incremental_physical_cells']:
        raise ValueError('Physical generation denominator differs')
    history = frozenset((row['program'], row['target'], row['index']) for row in frozen['history'])
    purchased = {tuple(row) for row in result['purchased']}
    new = purchased - history
    for program, target, index in new:
        if (program, table['task_ids'][target][index]) not in cells:
            raise ValueError('Certificate read lacks a generated response')
    if len(new) != result['certificate_cells']:
        raise ValueError('Certificate billing differs')
    truth = qualifying(table, scores)
    valid = result['accepted'] in truth if result['terminal'] == 'accept' else result['terminal'] == 'none_better' and not truth
    differences = [{'prompt': key[0], 'task': key[1], 'observed': row['score'], 'original': source[key]}
                   for key, row in cells.items() if row['score'] != source[key]]
    return {'method': result['method'], 'status': 'complete', 'terminal': result['terminal'],
            'accepted': result['accepted'], 'original_complete_table_qualifying': sorted(truth),
            'original_complete_table_verdict_agreement': valid,
            'regenerated_score_differences': differences, 'raw_rescored_cells': len(rescored),
            'certificate_cells': result['certificate_cells'], 'physical_cells': len(cells),
            'unread_prefetch_cells': len(cells) - len(new),
            'permitted_history_cells': len(history),
            'historical_physical_acquisition_cells': result['history_physical_acquisition_cells'],
            'execution_seconds': result['seconds'],
            'input_tokens': sum(row.get('input_tokens', 0) for row in result['generation_usage']),
            'output_tokens': sum(row.get('output_tokens', 0) for row in result['generation_usage'])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--chain', type=Path, required=True)
    parser.add_argument('--tasks', type=Path, required=True)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    frozen, original = json.loads(args.input.read_text()), json.loads(args.chain.read_text())
    tasks = {row['id']: row for row in json.loads(args.tasks.read_text())}
    results = [analyze(path, frozen, original, tasks) for path in args.runs]
    args.output.write_text(json.dumps({'schema': 'branchcert-fixed-round-live-verification-v1',
                                      'chain': frozen['chain'], 'round': 2, 'methods': results}, indent=2) + '\n')
    print(json.dumps(results))


if __name__ == '__main__':
    main()
