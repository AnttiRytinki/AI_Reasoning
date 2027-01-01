import json
from collections import Counter
import unittest
from unittest.mock import patch

from benchmark_workshop import PROBLEM
from challenge_problems import ChallengeMixed
from reasoning import ANSWER_FORMAT, Budget, run_algorithm
from test_scouts_d_3 import WORKSHOP, VALID, EXPLANATION, ScriptedClient
from test_scouts_d_3_logic import QUESTION, UNIQUE


class AutomaticScoutsTests(unittest.TestCase):
    def run_auto(self, problem, responses, budget=Budget(16, 1024, 512)):
        trace = []
        client = ScriptedClient(responses)
        result = run_algorithm('scouts_d_3_auto', client, problem, budget=budget, generations=20,
                               population=3, seed=42, trace=trace, answer_format=ANSWER_FORMAT)
        return result[-1], trace, client

    def test_routes_to_existing_optimization_solver(self):
        result, trace, client = self.run_auto(PROBLEM, ['{"method":"linear_integer"}',
                                                       json.dumps(WORKSHOP), VALID, EXPLANATION])
        self.assertIn('chairs = 6, tables = 2', result.answer)
        self.assertTrue(result.answer.endswith('FINAL: 290'))
        self.assertEqual(result.usage.calls, 4)
        self.assertEqual(result.usage.output_tokens, 4)
        self.assertEqual(trace[0]['direction'], 'linear_integer')
        self.assertIn('result', [event['action'] for event in trace])
        self.assertEqual(client.requests[0][1]['temperature'], 0.0)
        self.assertEqual(client.requests[0][1]['num_predict'], 48)

    def test_routes_to_existing_logic_solver(self):
        result, trace, _ = self.run_auto(QUESTION, ['{"method":"finite_domain"}', UNIQUE, VALID])
        self.assertTrue(result.answer.endswith('FINAL: 2'))
        self.assertEqual(result.usage.calls, 3)
        self.assertEqual(result.usage.output_tokens, 3)
        self.assertEqual(trace[0]['direction'], 'finite_domain')
        self.assertIn('logic_result', [event['action'] for event in trace])

    def test_semantic_route_and_invalid_router_response(self):
        for response, detail in [('{"method":"semantic"}', 'LLM-selected method'),
                                 ('{"method":[]}', 'Invalid routing response; use semantic search')]:
            with self.subTest(response=response), patch('reasoning.scouts_d_2',
                    side_effect=lambda ctx, *args, **kw: [ctx.checkpoint(1, ctx.ask('Semantic answer'))]) as fallback:
                result, trace, _ = self.run_auto('Calculate 4 + 5.', [response, 'FINAL: 9'])
                self.assertEqual(result.answer, 'FINAL: 9')
                self.assertEqual(result.usage.calls, 2)
                self.assertEqual(trace[0]['direction'], 'semantic')
                self.assertEqual(trace[0]['detail'], detail)
                fallback.assert_called_once()

    def test_unsupported_optimization_preserves_semantic_fallback(self):
        with patch('reasoning.scouts_d_2', side_effect=lambda ctx, *args, **kw: [ctx.checkpoint(1, 'fallback')]):
            result, trace, _ = self.run_auto(PROBLEM, ['{"method":"linear_integer"}', '{"kind":"unsupported"}'])
        self.assertEqual(result.answer, 'fallback')
        self.assertEqual(result.usage.calls, 2)
        self.assertIn('formal_fallback', [event['action'] for event in trace])

    def test_unsupported_logic_can_use_optimization_without_rerouting(self):
        result, trace, _ = self.run_auto(PROBLEM, ['{"method":"finite_domain"}', '{"kind":"unsupported"}',
                                                 json.dumps(WORKSHOP), VALID, EXPLANATION])
        self.assertTrue(result.answer.endswith('FINAL: 290'))
        self.assertEqual(result.usage.calls, 5)
        self.assertEqual(sum(event['action'] == 'route' for event in trace), 1)

    def test_single_call_budget_goes_directly_to_answer(self):
        result, trace, client = self.run_auto('Calculate 4 + 5.', ['FINAL: 9'], Budget(max_calls=1))
        self.assertEqual(result.answer, 'FINAL: 9')
        self.assertEqual(result.usage.calls, 1)
        self.assertEqual(trace[0]['direction'], 'direct')
        self.assertIn('Propose a solution', client.requests[0][0])

    def test_routing_leaves_one_call_for_answer(self):
        result, trace, _ = self.run_auto(QUESTION, ['{"method":"finite_domain"}', 'FINAL: 2'], Budget(max_calls=2))
        self.assertEqual(result.answer, 'FINAL: 2')
        self.assertEqual(result.usage.calls, 2)
        self.assertEqual([event['direction'] for event in trace], ['finite_domain', 'direct'])

    def test_tiny_token_budget_goes_directly_to_answer(self):
        result, trace, client = self.run_auto('Calculate 4 + 5.', ['FINAL: 9'], Budget(max_output_tokens=32))
        self.assertEqual(result.answer, 'FINAL: 9')
        self.assertEqual(trace[0]['direction'], 'direct')
        self.assertEqual(client.requests[0][1]['num_predict'], 32)

    def test_mixed_generator_balances_and_shuffles_deterministically(self):
        problems = ChallengeMixed.generate(12, 303)
        self.assertEqual(problems, ChallengeMixed.generate(12, 303))
        self.assertEqual(Counter(p.family for p in problems), {'arithmetic': 4, 'logic': 4, 'optimization': 4})
        self.assertEqual(len({p.id for p in problems}), 12)
        self.assertEqual(len(ChallengeMixed.generate(10, 303)), 10)
        self.assertGreater(sum(a.family != b.family for a, b in zip(problems, problems[1:])), 2)


if __name__ == '__main__':
    unittest.main()
