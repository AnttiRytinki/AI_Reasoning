import json
import contextlib
import csv
import io
from fractions import Fraction
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmark_workshop import PROBLEM, analyze, independent_optimum
from benchmark import parse_args, run_benchmark
from reasoning import Budget, Completion, run_algorithm
from scouts_d_3 import LinearIntegerModel, UnsupportedFormulation


WORKSHOP = {
    "kind": "linear_integer", "variables": ["chairs", "tables"],
    "constraints": [
        {"name": "cutting", "coefficients": [2, 3], "relation": "<=", "rhs": 18},
        {"name": "assembly", "coefficients": [1, 3], "relation": "<=", "rhs": 12},
    ],
    "objective": {"name": "profit (€)", "sense": "maximize", "coefficients": [30, 55]},
}
VALID = '{"valid": true, "reason": "Matches the problem."}'
EXPLANATION = '{"values":[6,2],"objective":"290","explanation":"Both resource limits are satisfied."}'


class ScriptedClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def generate(self, prompt, **options):
        self.requests.append((prompt, options))
        return Completion(next(self.responses), 10, 1)


class FormalModelTests(unittest.TestCase):
    def test_derives_workshop_bounds_and_evaluates_exactly(self):
        model = LinearIntegerModel.from_json(json.dumps(WORKSHOP))
        self.assertEqual(model.upper_bounds, (9, 4))
        optimal = model.evaluate((6, 2))
        self.assertEqual(optimal.objective, 290)
        self.assertEqual(optimal.lhs, (18, 12))
        self.assertTrue(optimal.feasible)
        self.assertFalse(model.evaluate((4, 4)).feasible)
        self.assertEqual(model.evaluate((1, 0)).objective, 30)
        with self.assertRaises(ValueError):
            model.evaluate((10, 0))

    def test_exact_decimal_coefficients_and_minimization(self):
        spec = {"kind": "linear_integer", "variables": ["units"],
                "constraints": [{"name": "capacity", "coefficients": [0.5], "relation": "<=", "rhs": 2.5},
                                {"name": "minimum", "coefficients": [1], "relation": ">=", "rhs": 2}],
                "objective": {"name": "cost", "sense": "minimize", "coefficients": [1.25]}}
        model = LinearIntegerModel.from_json(json.dumps(spec))
        self.assertEqual(model.upper_bounds, (5,))
        self.assertFalse(model.evaluate((1,)).feasible)
        evaluation = model.evaluate((2,))
        self.assertTrue(evaluation.feasible)
        self.assertEqual(evaluation.objective, Fraction(5, 2))
        self.assertEqual(evaluation.fitness, Fraction(-5, 2))

    def test_rejects_unsupported_or_malformed_models(self):
        invalid = dict(WORKSHOP, objective={"name": "profit", "sense": "maximize", "coefficients": [30]})
        with self.assertRaises(ValueError):
            LinearIntegerModel.from_json(json.dumps(invalid))
        unbounded = dict(WORKSHOP, constraints=[{"name": "minimum", "coefficients": [1, 1], "relation": ">=", "rhs": 1}])
        with self.assertRaises(UnsupportedFormulation):
            LinearIntegerModel.from_json(json.dumps(unbounded))
        with self.assertRaises(UnsupportedFormulation):
            LinearIntegerModel.from_json('{"kind":"unsupported"}')


class FormalSearchTests(unittest.TestCase):
    def run_search(self, client, trace, *, budget=Budget(), generations=20):
        return run_algorithm("scouts_d_3", client, PROBLEM, budget=budget, generations=generations,
                             population=4, seed=42, trace=trace)

    def test_ridge_crossing_finds_optimum_using_deterministic_scores(self):
        client = ScriptedClient([json.dumps(WORKSHOP), VALID, EXPLANATION])
        trace = []
        history = self.run_search(client, trace)
        report = analyze(trace, independent_optimum())
        self.assertTrue(report["selection"]["correct"])
        self.assertEqual(history[-1].usage.calls, 3)
        value_schema = client.requests[-1][1]["response_format"]["properties"]["values"]
        self.assertEqual((value_schema["minItems"], value_schema["maxItems"]), (2, 2))
        self.assertIn("chairs = 6, tables = 2", history[-1].answer)
        self.assertIn("290", history[-1].answer)
        crossings = [event for event in trace if event["action"] in ("cross_crest", "cross_exit")]
        self.assertEqual([event["objective_value"] for event in crossings[:2]], ["265", "290"])
        self.assertEqual(json.loads(crossings[0]["origin_position"]), {"chairs": 9, "tables": 0})
        self.assertTrue(all(event["feasible"] for event in crossings))
        self.assertEqual(report["point_evaluations"], 50)
        self.assertLess(report["first_optimal_evaluation"], report["point_evaluations"])
        self.assertTrue(all(event["feasible"] for event in trace if event["action"] in ("move", "restart", "result")))

    def test_formal_search_survives_exhausted_llm_budget(self):
        client = ScriptedClient([json.dumps(WORKSHOP), VALID])
        trace = []
        history = self.run_search(client, trace, budget=Budget(max_calls=2))
        self.assertEqual(history[-1].usage.calls, 2)
        self.assertTrue(analyze(trace, independent_optimum())["selection"]["correct"])
        self.assertFalse(any(event["action"] == "explanation" for event in trace))

    def test_retries_rejected_formulation_and_rejects_wrong_explanation(self):
        client = ScriptedClient([json.dumps(WORKSHOP), '{"valid": false, "reason": "Review coefficients."}',
                                 json.dumps(WORKSHOP), VALID,
                                 '{"values":[2,2],"objective":"120","explanation":"Incorrect answer."}'])
        trace = []
        history = self.run_search(client, trace)
        self.assertEqual(history[-1].usage.calls, 5)
        self.assertTrue(analyze(trace, independent_optimum())["selection"]["correct"])
        self.assertNotIn("Incorrect answer", history[-1].answer)
        self.assertEqual(sum(event["action"] == "formulate_attempt" for event in trace), 2)

    def test_unsupported_uses_existing_semantic_algorithm(self):
        client = ScriptedClient(['{"kind":"unsupported"}'])
        trace = []
        with patch("reasoning.scouts_d_2", side_effect=lambda context, problem, **kw: [context.checkpoint(1, "fallback answer")]) as fallback:
            history = self.run_search(client, trace)
        self.assertEqual(history[-1].answer, "fallback answer")
        self.assertEqual(history[-1].usage.calls, 1)
        fallback.assert_called_once()
        self.assertTrue(any(event["action"] == "formal_fallback" for event in trace))

    def test_explicit_arithmetic_benchmark_records_formal_fallback_with_shared_trace(self):
        class ArithmeticClient:
            def reset_and_warm_up(self):
                pass

            def server_info(self):
                return {"ollama_version": "test", "model_digest": "test-model"}

            def loaded_model_info(self):
                return {"size": 1, "size_vram": 1}

            def generate(self, prompt, **options):
                if prompt.startswith("Translate"):
                    answer = '{"kind":"unsupported"}'
                elif prompt.startswith("Identify the controllable"):
                    answer = json.dumps({"dimensions": [{"name": "method", "meaning": "Calculation approach",
                                         "kind": "categorical", "values": ["direct", "split"],
                                         "initial": "direct", "weight": 1}]})
                elif prompt.startswith("Evaluate"):
                    answer = '{"check":"test verification","score":100}'
                else:
                    answer = "FINAL: 0"
                return Completion(answer, 10, 1)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            args = parse_args(["--problems", "1", "--generations", "2", "--algorithms", "direct", "scouts_d_3",
                               "--no-plot", "--output", str(output)])
            with contextlib.redirect_stdout(io.StringIO()):
                run_benchmark(args, ArithmeticClient())
            with (output / "scout_trace.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertTrue(any(row["action"] == "formal_fallback" for row in rows))
            self.assertTrue(any(row["action"] == "evaluate" and row["scope"] == "coordinate" for row in rows))
            self.assertTrue(all("formulation" in row and "point_evaluations" in row for row in rows))


if __name__ == "__main__":
    unittest.main()
