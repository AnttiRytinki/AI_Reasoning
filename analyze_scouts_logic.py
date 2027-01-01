"""Audit formal deductions and compare them with the historical logic benchmark."""

import argparse
import csv
from itertools import permutations, product
import json
from operator import eq, ge, gt, le, lt, ne
from pathlib import Path
from statistics import mean


OPS = {'=': eq, '!=': ne, '<': lt, '<=': le, '>': gt, '>=': ge}
METHOD = 'scouts_d_3_logic'


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def true_assignments(metadata):
    """Use the original generated clues alone, enumerating all permutations."""
    people = [person.casefold() for person in metadata['people']]
    results = set()
    for order in permutations(range(1, len(people) + 1)):
        positions = dict(zip(people, order))
        valid = True
        for kind, first, second, gap in metadata['clues']:
            a = positions[first.casefold()]
            if kind == 'position':
                valid &= a == gap
            elif kind == 'before':
                valid &= a < positions[second.casefold()]
            elif kind == 'gap':
                valid &= positions[second.casefold()] - a == gap
            else:
                raise ValueError(f'Unrecognized original clue: {kind}')
        if valid:
            results.add(order)
    return results


def compare_model(formulation, metadata, originals):
    """Enumerate the translated model independently of the deduction search."""
    people = [person.casefold() for person in metadata['people']]
    names = [name.casefold() for name in formulation['variables']]
    if set(names) != set(people) or formulation['target'].casefold() != metadata['target'].casefold():
        return 'mismatch'
    values = range(formulation['lower'], formulation['upper'] + 1)
    if len(values) ** len(names) > 200_000:
        return 'audit_budget'
    relations = [(r['left'].casefold(), OPS[r['op']], r['right'].casefold(), r['offset'])
                 for r in formulation['constraints']]
    solutions = set()
    for candidate in product(values, repeat=len(names)):
        if formulation['all_different'] and len(set(candidate)) != len(candidate):
            continue
        positions = dict(zip(names, candidate))
        if all(op(positions[left], (positions[right] if right else 0) + offset)
               for left, op, right, offset in relations):
            solutions.add(tuple(positions[person] for person in people))
    return 'equivalent' if solutions == originals else 'mismatch'


def audit_run(problem, final, events):
    metadata = json.loads(problem['metadata'])
    originals = true_assignments(metadata)
    target_index = [name.casefold() for name in metadata['people']].index(metadata['target'].casefold())
    assert {order[target_index] for order in originals} == {int(problem['expected'])}
    active = None
    outcome = 'no_formal_result'
    fidelity = ''
    witness_valid = ''
    statuses = []
    efforts = []
    for event in events:
        action = event['action']
        if action == 'logic_formulate':
            active = json.loads(event['formulation'])
        if action == 'logic_solve':
            statuses.append(json.loads(event['detail'])['status'])
        if action.startswith('logic_'):
            efforts.append(int(event['point_evaluations'] or 0))
        if action == 'logic_result':
            outcome = 'unique'
            fidelity = compare_model(active, metadata, originals)
            witness = {name.casefold(): value for name, value in json.loads(event['position']).items()}
            witness_valid = tuple(witness.get(name.casefold()) for name in metadata['people']) in originals
        if action == 'logic_fallback':
            outcome = 'fallback'
    return dict(problem_id=problem['id'], correct=final['correct'] == 'True', outcome=outcome,
                formal_model_fidelity=fidelity, witness_valid=witness_valid, search_statuses=' '.join(statuses),
                search_nodes=max(efforts, default=0), calls=int(final['calls']),
                output_tokens=int(final['output_tokens']), seconds=float(final['seconds']))


def analyze(new_root, historical_root):
    diagnostics, comparison = [], []
    for tier in ('small', 'large'):
        rows = []
        for seed in (101, 102):
            cohort = f'{tier}-challenge_logic-{seed}'
            new, old = new_root / cohort, historical_root / cohort
            new_config = json.loads((new / 'config.json').read_text())
            old_config = json.loads((old / 'config.json').read_text())
            assert 'completed_utc' in new_config and 'completed_utc' in old_config
            for key in ('model_digest', 'model', 'seed', 'max_calls', 'max_output_tokens', 'generations',
                        'population', 'num_predict', 'num_ctx', 'temperature', 'grading_mode', 'reuse_model'):
                if new_config[key] != old_config[key]:
                    raise ValueError(f'Mismatched benchmark setting: {cohort} {key}')
            problems, old_problems = read_csv(new / 'problems.csv'), read_csv(old / 'problems.csv')
            identity = ('id', 'question', 'expected', 'metadata', 'llm_seed')
            assert [[p[k] for k in identity] for p in problems] == [[p[k] for k in identity] for p in old_problems]
            finals = [r for r in read_csv(new / 'checkpoints.csv') if r['final'] == 'True']
            assert len(finals) == len(problems)
            event_rows = read_csv(new / 'scout_trace.csv')
            for problem, final in zip(problems, finals):
                assert problem['id'] == final['problem_id']
                events = [r for r in event_rows if r['problem_id'] == problem['id']]
                diagnostics.append({'tier': tier, 'seed': seed, **audit_run(problem, final, events)})
            rows.extend(finals)
            rows.extend(r for r in read_csv(old / 'checkpoints.csv') if r['final'] == 'True')
        baseline = {r['problem_id']: r['correct'] == 'True' for r in rows if r['algorithm'] == 'direct'}
        for algorithm in sorted({r['algorithm'] for r in rows}):
            group = [r for r in rows if r['algorithm'] == algorithm]
            assert len(group) == len(baseline) and {r['problem_id'] for r in group} == baseline.keys()
            correct = sum(r['correct'] == 'True' for r in group)
            regressions = sum(baseline[r['problem_id']] and r['correct'] != 'True' for r in group)
            comparison.append(dict(tier=tier, algorithm=algorithm, problems=len(group), correct=correct,
                                   accuracy=correct / len(group), improvement_pp=100 * (correct - sum(baseline.values())) / len(group),
                                   regression_rate=regressions / sum(baseline.values()) if any(baseline.values()) else '',
                                   mean_calls=mean(int(r['calls']) for r in group),
                                   mean_output_tokens=mean(int(r['output_tokens']) for r in group),
                                   mean_input_tokens=mean(int(r['input_tokens']) for r in group),
                                   mean_seconds=mean(float(r['seconds']) for r in group)))
    write_csv(new_root / 'logic_comparison.csv', comparison)
    write_csv(new_root / 'formal_diagnostics.csv', diagnostics)
    for tier in ('small', 'large'):
        for row in comparison:
            if row['tier'] == tier:
                print(f"{tier:5} {row['algorithm']:20} {row['correct']:2}/{row['problems']} "
                      f"{row['mean_output_tokens']:7.1f} tokens {row['mean_seconds']:5.2f}s")
        audits = [r for r in diagnostics if r['tier'] == tier]
        print('Formal results:', sum(r['outcome'] == 'unique' for r in audits),
              'Equivalent models:', sum(r['formal_model_fidelity'] == 'equivalent' for r in audits),
              'Valid witnesses:', sum(r['witness_valid'] is True for r in audits))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('new_root', type=Path)
    parser.add_argument('historical_root', type=Path)
    args = parser.parse_args()
    analyze(args.new_root, args.historical_root)
