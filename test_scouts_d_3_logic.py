import json
import unittest
from unittest.mock import patch

from reasoning import Budget, Completion, run_algorithm
from scouts_d_3_logic import ConstraintModel, UnsupportedLogic, solve_constraints


def relation(left, op, right='', offset=0):
    return dict(left=left, op=op, right=right, offset=offset)


def definition(*constraints, target='B', variables=('A', 'B', 'C'), all_different=True):
    return dict(kind='finite_domain', variables=list(variables), lower=1, upper=3,
                all_different=all_different, constraints=list(constraints), target=target)


def model(*constraints, **options):
    return ConstraintModel.from_json(json.dumps(definition(*constraints, **options)))


VALID = '{"valid": true, "reason": "Matches the clues."}'
UNIQUE = json.dumps(definition(relation('A', '=', offset=1), relation('B', '=', 'A', 1)))
AMBIGUOUS = json.dumps(definition(relation('A', '=', offset=1)))
QUESTION = 'A, B and C occupy distinct positions 1 to 3. A is first. B is immediately after A. Which position does B occupy?'


class ScriptedClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def generate(self, prompt, **options):
        self.requests.append((prompt, options))
        return Completion(next(self.responses), 10, 1)


class ConstraintTests(unittest.TestCase):
    def test_order_and_offset(self):
        result = solve_constraints(model(relation('A', '<', 'B'), relation('B', '=', 'C', -1)))
        self.assertEqual(result.status, 'unique')
        self.assertEqual(result.target_values, (2,))
        self.assertEqual(result.witness, {'A': 1, 'B': 2, 'C': 3})
        self.assertTrue(result.complete)

    def test_unique_target_multiple_assignments(self):
        result = solve_constraints(model(relation('B', '=', offset=2)))
        self.assertEqual(result.status, 'unique')
        self.assertEqual(result.solutions, 2)
        self.assertEqual(result.target_values, (2,))

    def test_ambiguity_infeasibility_and_cutoff(self):
        self.assertEqual(solve_constraints(model()).status, 'ambiguous')
        self.assertEqual(solve_constraints(model(relation('A', '=', 'B'))).status, 'infeasible')
        result = solve_constraints(model(relation('B', '=', offset=2)), max_nodes=2)
        self.assertEqual(result.status, 'budget')
        self.assertFalse(result.complete)
        self.assertLessEqual(result.nodes, 2)

    def test_other_relations_and_non_distinct_variables(self):
        result = solve_constraints(model(relation('A', '>=', offset=2), relation('a', '<=', offset=2),
                                         relation('B', '!=', 'C'), relation('B', '>', 'A'), all_different=False))
        self.assertEqual(result.target_values, (3,))
        self.assertEqual(result.status, 'unique')

    def test_compiles_subject_order_and_exact_gaps(self):
        clues = [dict(subject='A', relation='immediately_before', other='B', number=1),
                 dict(subject='C', relation='exactly_after', other='A', number=2)]
        parsed = model(*clues)
        self.assertEqual(parsed.constraints[0].offset, -1)
        self.assertEqual(parsed.constraints[1].offset, 2)
        self.assertEqual(solve_constraints(parsed).target_values, (2,))

    def test_invalid_definition(self):
        for invalid in [definition(relation('D', '=', offset=1)), definition(target='D'),
                        {**definition(), 'upper': 100}, definition(variables=('A', 'a', 'B'))]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ConstraintModel.from_json(json.dumps(invalid))
        with self.assertRaises(UnsupportedLogic):
            ConstraintModel.from_json('{"kind":"unsupported"}')


class AlgorithmTests(unittest.TestCase):
    def run_scripted(self, responses, max_calls=4):
        trace = []
        client = ScriptedClient(responses)
        result = run_algorithm('scouts_d_3_logic', client, QUESTION, budget=Budget(max_calls, 1024, 512),
                               generations=3, population=3, trace=trace, seed=3)
        return result[-1], trace, client

    def test_verified_unique_target(self):
        result, trace, client = self.run_scripted([UNIQUE, VALID])
        self.assertTrue(result.answer.endswith('FINAL: 2'))
        self.assertEqual(result.usage.calls, 2)
        self.assertEqual(len(client.requests), 2)
        self.assertIn('logic_result', [event['action'] for event in trace])

    def test_repair_ambiguity(self):
        result, trace, client = self.run_scripted([AMBIGUOUS, VALID, UNIQUE, VALID])
        self.assertTrue(result.answer.endswith('FINAL: 2'))
        self.assertIn('ambiguous', client.requests[2][0])
        self.assertEqual(result.usage.calls, 4)

    def test_rejected_then_repaired(self):
        result, _, _ = self.run_scripted([AMBIGUOUS, '{"valid":false,"reason":"Missing clue"}', UNIQUE, VALID])
        self.assertTrue(result.answer.endswith('FINAL: 2'))

    def test_unsupported_uses_original_algorithm(self):
        with patch('reasoning.scouts_d_3', side_effect=lambda ctx, *args, **kwargs: [ctx.checkpoint(1, 'fallback')]):
            result, _, _ = self.run_scripted(['{"kind":"unsupported"}'])
        self.assertEqual(result.answer, 'fallback')

    def test_ambiguous_uses_semantic_fallback(self):
        with patch('reasoning.scouts_d_2', side_effect=lambda ctx, *args, **kwargs: [ctx.checkpoint(1, 'fallback')]):
            result, _, _ = self.run_scripted([AMBIGUOUS, VALID, AMBIGUOUS, VALID], max_calls=5)
        self.assertEqual(result.answer, 'fallback')

    def test_no_proof_when_validation_budget_exhausted(self):
        result, _, _ = self.run_scripted([UNIQUE], max_calls=1)
        self.assertFalse(result.complete)
        self.assertNotIn('FINAL:', result.answer)


if __name__ == '__main__':
    unittest.main()
