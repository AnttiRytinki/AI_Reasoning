import itertools
import json
import unittest
from unittest.mock import patch

import requests

from benchmark_comprehensive import METHODS, protocol
from challenge_problems import ChallengeArithmetic, ChallengeLogic, ChallengeOptimization
from reasoning import ANSWER_FORMAT, Budget, Completion, OllamaClient, RunContext, generate, judge, run_algorithm
from recover_comprehensive import RecoveryClient
from scouts_d_2 import ScoutsD_2


class ScriptedClient:
    def __init__(self, answers):
        self.answers = iter(answers)
        self.requests = []

    def generate(self, prompt, **options):
        self.requests.append((prompt, options))
        return Completion(next(self.answers), 10, 1)


def judgment(score):
    return json.dumps({"check": "test", "score": score})


class ComprehensiveAlgorithmTests(unittest.TestCase):
    def run_method(self, name, client, budget, generations=8, population=3):
        return run_algorithm(name, client, "Calculate 2 + 3 exactly.", budget=budget,
                             generations=generations, population=population, seed=101, answer_format=ANSWER_FORMAT)

    def test_native_thinking_allocates_whole_output_budget(self):
        client = ScriptedClient(["FINAL: 5"])
        history = self.run_method("native_thinking", client, Budget(16, 1024, 512))
        self.assertEqual(len(client.requests), 1)
        self.assertTrue(client.requests[0][1]["think"])
        self.assertEqual(client.requests[0][1]["num_predict"], 1024)
        self.assertEqual(history[-1].answer, "FINAL: 5")

    def test_self_consistency_votes_on_integer_claims(self):
        client = ScriptedClient(["FINAL: 4", "FINAL: 5", "**FINAL: 5**", "Unclear answer"])
        history = self.run_method("self_consistency", client, Budget(max_calls=4))
        self.assertEqual([row.answer for row in history], ["FINAL: 4", "FINAL: 4", "FINAL: 5", "FINAL: 5"])
        self.assertEqual(len({request[0] for request in client.requests}), 1)
        self.assertEqual(history[-1].usage.calls, 4)

    def test_beam_search_expands_multiple_candidates_and_preserves_partial_best(self):
        client = ScriptedClient(["A", judgment(40), "B", judgment(60), "C", judgment(50), "D", judgment(90)])
        history = self.run_method("beam_search", client, Budget(max_calls=8), population=2)
        self.assertEqual([row.answer for row in history], ["A", "B", "D"])
        self.assertEqual(history[-1].usage.calls, 8)
        self.assertFalse(history[-1].complete)
        self.assertIn("Parent solution (may contain errors):\nB", client.requests[6][0])

    def test_scouts_d_2_fallback_respects_remaining_calls(self):
        client = ScriptedClient(["Previous call", "FINAL: 5"])
        context = RunContext(client, Budget(max_calls=2), seed=101, answer_format=ANSWER_FORMAT)
        context.ask("Prior formal attempt")
        history = ScoutsD_2(context, "Calculate 2 + 3 exactly.", judge=judge, generate=generate).run(3)
        self.assertEqual(history[-1].answer, "FINAL: 5")
        self.assertEqual(history[-1].usage.calls, 2)
        self.assertTrue(client.requests[1][0].startswith("Propose a solution"))

    def test_repeat_limit_abort_is_charged_and_recorded_during_recovery(self):
        response = requests.Response()
        response.status_code = 500
        response._content = b'{"error":"prediction aborted, token repeat limit reached"}'
        error = requests.HTTPError("500", response=response)
        client = RecoveryClient()
        with patch.object(OllamaClient, "generate", side_effect=error):
            with self.assertRaises(requests.HTTPError):
                client.generate("prompt", temperature=0, num_predict=128, seed=5)
            client.repeat_aborts = []
            with patch("builtins.print"):
                result = client.generate("prompt", temperature=0, num_predict=128, seed=5)
        self.assertEqual(result.text, "")
        self.assertEqual(result.output_tokens, 128)
        self.assertIsNone(client.repeat_aborts[0]["input_tokens_reported"])
        self.assertEqual(client.repeat_aborts[0]["output_tokens_charged"], 128)


class ComprehensiveProblemTests(unittest.TestCase):
    def test_protocol_has_nine_algorithms_and_1080_paired_runs(self):
        plan = protocol()
        self.assertEqual(len(METHODS), 9)
        self.assertEqual(len(plan["methods"]) * len(plan["families"]) * len(plan["seeds"]) *
                         plan["problems_per_family_seed"] * len(plan["budgets"]), 1080)

    def test_arithmetic_answers_and_deterministic_generation(self):
        problems = ChallengeArithmetic.generate(10, 101)
        self.assertEqual(problems, ChallengeArithmetic.generate(10, 101))
        self.assertEqual(len({problem.question for problem in problems}), 10)
        for problem in problems:
            expression = json.loads(problem.metadata)["expression"]
            self.assertEqual(problem.expected, eval(expression, {"__builtins__": {}}))

    def test_logic_has_independently_verified_unique_solutions(self):
        for problem in ChallengeLogic.generate(10, 101):
            metadata = json.loads(problem.metadata)
            valid = []
            for order in itertools.permutations(metadata["people"]):
                consistent = True
                for kind, a, b, gap in metadata["clues"]:
                    if kind == "before":
                        consistent &= order.index(a) < order.index(b)
                    elif kind == "gap":
                        consistent &= order.index(b) - order.index(a) == gap
                    else:
                        consistent &= order.index(a) + 1 == gap
                if consistent:
                    valid.append(order)
            self.assertEqual(len(valid), 1)
            self.assertEqual(problem.expected, valid[0].index(metadata["target"]) + 1)

    def test_optimization_independent_feasibility_and_objective(self):
        problems = ChallengeOptimization.generate(10, 101)
        senses = set()
        for problem in problems:
            meta = json.loads(problem.metadata)
            senses.add(meta["sense"])
            objectives = []
            for values in itertools.product(*(range(bound + 1) for bound in meta["bounds"])):
                consistent = True
                for row in meta["constraints"]:
                    total = sum(a * b for a, b in zip(row["coefficients"], values))
                    consistent &= total <= row["rhs"] if row["relation"] == "<=" else total >= row["rhs"]
                if consistent:
                    objectives.append(sum(a * b for a, b in zip(meta["objective"], values)))
            expected = max(objectives) if meta["sense"] == "maximize" else min(objectives)
            self.assertEqual(problem.expected, expected)
            self.assertIn("maximum" if meta["sense"] == "maximize" else "minimum", problem.question)
        self.assertEqual(senses, {"maximize", "minimize"})


if __name__ == "__main__":
    unittest.main()
