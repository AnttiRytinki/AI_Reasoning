import contextlib
import csv
import io
import json
from pathlib import Path
import re
import tempfile
import unittest

from benchmark import ArithmeticGenerator, parse_args, run_benchmark, summarize
from analyze_scouts import diagnose, parse_for_format_audit, summarize_coordinate_spaces
from reasoning import ANSWER_FORMAT, Budget, Completion, read_problem, run_algorithm
from scouts_d_2 import Landscape


def judgment(score):
    return json.dumps({"check": "test verification", "score": score})


def dimension_spec(name, kind, values, initial, weight=1):
    return {"name": name, "meaning": f"Choose the {name} setting for the solution", "kind": kind,
            "values": values, "initial": initial, "weight": weight}


def space(*dimensions):
    return json.dumps({"dimensions": dimensions})


class ScriptedClient:
    def __init__(self, answers, tokens=1):
        self.answers = iter(answers)
        self.tokens = tokens
        self.requests = []

    def generate(self, prompt, **options):
        self.requests.append((prompt, options))
        return Completion(next(self.answers), 10, min(self.tokens, options["num_predict"]), 2)


class ArithmeticClient:
    def __init__(self):
        self.resets = 0

    def server_info(self):
        return {"ollama_version": "test", "model_digest": "test-model"}

    def loaded_model_info(self):
        return {"size": 1, "size_vram": 1}

    def reset_and_warm_up(self):
        self.resets += 1

    def generate(self, prompt, **options):
        if prompt.startswith("Evaluate"):
            return Completion(judgment(100), 20, 1)
        if prompt.startswith("Identify the controllable reasoning dimensions"):
            return Completion(space(dimension_spec("method", "categorical", ["direct", "decompose"], "direct"),
                                    dimension_spec("checks", "ordinal", ["one", "two"], "one")), 10, 5)
        expression = re.search(r"Calculate ([0-9+*() -]+) exactly\.", prompt).group(1)
        # Only locally generated arithmetic is evaluated in this test fixture.
        expected = eval(expression, {"__builtins__": {}})
        return Completion(f"FINAL: {expected}", 10, 2)


class GeneratorTests(unittest.TestCase):
    def test_seed_and_ground_truth(self):
        problems = ArithmeticGenerator.generate(100, 42)
        self.assertEqual(problems, ArithmeticGenerator.generate(100, 42))
        self.assertNotEqual(problems, ArithmeticGenerator.generate(100, 43))
        self.assertEqual(len({problem.question for problem in problems}), 100)
        for problem in problems:
            expression = problem.question.removeprefix("Calculate ").removesuffix(" exactly.")
            self.assertEqual(problem.expected, eval(expression, {"__builtins__": {}}))

    def test_parse_answer(self):
        for answer, expected in (("Working...\nFinal: -123", -123), ("+5", 5), ("FINAL: 0", 0),
                                 ("Calculation 10\n12", None), ("FINAL: 8 + 4", None),
                                 ("FINAL: 42 or 43", None), ("", None)):
            with self.subTest(answer=answer):
                self.assertEqual(ArithmeticGenerator.parse_answer(answer), expected)

    def test_format_audit_accepts_only_explicit_unambiguous_final_claims(self):
        cases = (("Calculation\n**FINAL: -4208**", -4208), ("**Final:** 8970", 8970),
                 ("Final: 83 - 16 * 5 = 83 - 80 = 3", 3), (r"FINAL: \boxed{1,234}", 1234),
                 ("FINAL: 2**3", None), ("FINAL: 3 or 4", None),
                 ("Working...\nWe got 123", None), ("FINAL: 5.2", None))
        for answer, expected in cases:
            with self.subTest(answer=answer):
                self.assertEqual(parse_for_format_audit(answer), expected)


class InteractiveInputTests(unittest.TestCase):
    def test_pasted_problem_preserves_blank_lines(self):
        problem = "A workshop produces chairs and tables.\n\nEach chair needs two hours.\nOnly whole units."
        self.assertEqual(read_problem(io.StringIO(problem + "\n/done\n")), problem)

    def test_heredoc_and_piped_input_consume_all_lines_until_eof(self):
        problem = "First line\n\nSecond line"
        self.assertEqual(read_problem(io.StringIO(problem + "\n")), problem)
        self.assertEqual(read_problem(io.StringIO("What is 2 + 3?\n")), "What is 2 + 3?")

    def test_done_marker_is_a_complete_line(self):
        self.assertEqual(read_problem(io.StringIO("Explain /done\n/done\nignored\n")), "Explain /done")


class AlgorithmTests(unittest.TestCase):
    def run_method(self, name, client, budget=Budget(), generations=2, population=3, trace=None):
        return run_algorithm(name, client, "Calculate 2 + 3 exactly.", budget=budget,
                             generations=generations, population=population,
                             seed=42, answer_format=ANSWER_FORMAT, trace=trace)

    def test_direct_and_sequential_start_identically(self):
        direct = ScriptedClient(["FINAL: 4"])
        sequential = ScriptedClient(["FINAL: 4", "FINAL: 5"])
        first = self.run_method("direct", direct)
        history = self.run_method("sequential", sequential)
        self.assertEqual(direct.requests[0], sequential.requests[0])
        self.assertEqual(first[0].answer, history[0].answer)
        self.assertEqual(history[-1].answer, "FINAL: 5")
        self.assertIn("FINAL: 4", sequential.requests[1][0])
        self.assertEqual(history[-1].usage.calls, 2)
        self.assertEqual(history[-1].usage.input_tokens, 20)
        self.assertEqual(history[-1].usage.output_tokens, 2)
        self.assertEqual(history[-1].usage.cached_input_tokens, 4)
        self.assertGreaterEqual(history[-1].usage.seconds, history[0].usage.seconds)

    def test_evolution_keeps_and_refines_the_model_scored_elite(self):
        client = ScriptedClient(["A", "B", "C", judgment(10), judgment(90), judgment(20),
                                 "D", "E", judgment(70), judgment(100), judgment(80)])
        history = self.run_method("evolutionary", client)
        self.assertEqual([item.answer for item in history], ["B", "D"])
        self.assertEqual([item.usage.calls for item in history], [6, 11])
        self.assertIn("Previous solution:\nB", client.requests[6][0])
        self.assertTrue(client.requests[7][0].startswith("Propose"))
        self.assertEqual(client.requests[3][1]["temperature"], 0.0)
        self.assertEqual(history[-1].usage.input_tokens, 110)

    def test_partial_generation_respects_call_budget(self):
        client = ScriptedClient(["A", "B", "C", judgment(10), judgment(90)])
        history = self.run_method("evolutionary", client, Budget(max_calls=5))
        self.assertEqual(history[-1].answer, "B")
        self.assertEqual(history[-1].usage.calls, 5)
        self.assertFalse(history[-1].complete)
        self.assertEqual(len(client.requests), 5)
        single = self.run_method("evolutionary", ScriptedClient(["A"]), Budget(max_calls=1))
        self.assertEqual(single[0].answer, "A")
        self.assertFalse(single[0].complete)

    def test_output_budget_caps_request_and_stops(self):
        client = ScriptedClient(["A", "B"], tokens=3)
        history = self.run_method("sequential", client, Budget(max_output_tokens=4), generations=5)
        self.assertEqual([options["num_predict"] for _, options in client.requests], [4, 1])
        self.assertEqual(history[-1].usage.output_tokens, 4)
        self.assertEqual(history[-1].usage.calls, 2)

    def test_scout_prioritizes_previous_successful_direction(self):
        client = ScriptedClient(["A", judgment(40), "B", judgment(30), "C", judgment(70),
                                 "D", judgment(80)])
        trace = []
        history = self.run_method("scouts_local", client, generations=3, trace=trace)
        self.assertEqual([item.answer for item in history], ["A", "C", "D"])
        self.assertEqual([item.usage.calls for item in history], [2, 6, 8])
        directions = [row["direction"] for row in trace if row["action"] == "evaluate"]
        self.assertEqual(directions, ["", "continue", "reverse", "reverse"])
        self.assertIn("response_format", client.requests[1][1])

    def test_scout_halves_scope_and_local_stops_on_plateau(self):
        client = ScriptedClient(["A", judgment(60)] + ["A", judgment(60)] * 16)
        trace = []
        history = self.run_method("scouts_local", client, generations=9, trace=trace)
        self.assertEqual([item.usage.calls for item in history], [2, 18, 34])
        self.assertEqual(history[-1].answer, "A")
        self.assertEqual(sum(event["action"] == "shrink" for event in trace), 1)
        self.assertFalse(any(event["phase"] == "escape" for event in trace))

    def test_scout_crosses_lowest_ridge_and_retains_global_best(self):
        client = ScriptedClient(["A", judgment(60)] + ["A", judgment(60)] * 16 +
                                ["B", judgment(40), "C", judgment(75), "D", judgment(50),
                                 "E", judgment(65), "F", judgment(65)])
        trace = []
        history = self.run_method("scouts_d", client, generations=3, trace=trace)
        self.assertEqual(history[-1].answer, "C")
        self.assertEqual(history[-1].usage.calls, 44)
        crossing = [(event["action"], event["answer"], event["score"])
                    for event in trace if event["action"].startswith("cross_")]
        self.assertEqual(crossing, [("cross_crest", "D", 50), ("cross_exit", "E", 65)])

    def test_scout_restarts_and_does_not_repeat_known_valley_scan(self):
        client = ScriptedClient(["A", judgment(60)] + ["A", judgment(60)] * 16 +
                                ["A", judgment(60)] * 3 + ["A", judgment(60)] +
                                ["A", judgment(60)] * 16 + ["B", judgment(80)])
        trace = []
        history = self.run_method("scouts_d", client, generations=5, trace=trace)
        self.assertEqual(history[-1].answer, "B")
        self.assertEqual(sum(event["action"] == "restart" for event in trace), 2)
        self.assertEqual(sum(event["phase"] == "ridge" for event in trace), 3)

    def test_scout_preserves_best_when_budget_interrupts_probe_group(self):
        client = ScriptedClient(["A", judgment(60), "B", judgment(70), "C"])
        trace = []
        history = self.run_method("scouts_d", client, budget=Budget(max_calls=5), generations=10, trace=trace)
        self.assertEqual(history[-1].answer, "B")
        self.assertEqual(history[-1].usage.calls, 5)
        self.assertFalse(history[-1].complete)

    def test_scout_handles_malformed_judge_and_an_unscored_initial_answer(self):
        client = ScriptedClient(["A", '{"score": 100'])
        trace = []
        history = self.run_method("scouts_d", client, budget=Budget(max_calls=2), trace=trace)
        self.assertEqual(history[-1].answer, "A")
        self.assertEqual(trace[0]["score"], 0)
        self.assertFalse(trace[0]["judge_valid"])
        single = self.run_method("scouts_d", ScriptedClient(["A"]), budget=Budget(max_calls=1))
        self.assertEqual(single[0].answer, "A")
        self.assertFalse(single[0].complete)

    def test_scouts2_uses_actual_coordinates_and_reuses_evaluation(self):
        schema = space(dimension_spec("method", "categorical", ["direct", "split", "reverse"], "direct"))
        client = ScriptedClient([schema, "A", judgment(40), "B", judgment(70), "C", judgment(90)])
        trace = []
        history = self.run_method("scouts_d_2", client, generations=3, trace=trace)
        self.assertEqual([item.answer for item in history], ["A", "B", "C"])
        self.assertEqual([item.usage.calls for item in history], [3, 5, 7])
        self.assertEqual(sum(event["action"] == "cache_hit" for event in trace), 1)
        self.assertEqual([json.loads(event["position"])["method"] for event in trace if event["action"] == "move"],
                         ["split", "reverse"])
        self.assertIn("- method: split", client.requests[3][0])
        self.assertNotIn("\nA\n", client.requests[3][0])
        self.assertIn("response_format", client.requests[0][1])

    def test_scouts2_shrinks_coordinate_steps_and_crosses_ridge(self):
        schema = space(dimension_spec("focus", "continuous", ["0", "1"], "0.5"))
        client = ScriptedClient([schema, "A", judgment(60), "B", judgment(50), "C", judgment(55),
                                 "D", judgment(50), "E", judgment(55), "F", judgment(50), "G", judgment(55),
                                 "H", judgment(90), "I", judgment(56)])
        trace = []
        history = self.run_method("scouts_d_2", client, generations=4, trace=trace)
        self.assertEqual([item.usage.calls for item in history], [3, 7, 11, 19])
        self.assertEqual(history[-1].answer, "H")
        self.assertEqual([json.loads(event["step_sizes"])["focus"] for event in trace if event["action"] == "shrink"],
                         [0.125, 0.0625])
        crossing = [(event["action"], event["answer"], json.loads(event["position"])["focus"])
                    for event in trace if event["action"].startswith("cross_")]
        self.assertEqual(crossing, [("cross_crest", "C", 0.25), ("cross_exit", "I", 0.0)])

    def test_scouts2_reduces_only_one_axis_after_a_plateau(self):
        schema = space(dimension_spec("x", "discrete", ["0", "8"], "4", 2),
                       dimension_spec("y", "discrete", ["0", "8"], "4", 1))
        client = ScriptedClient([schema, "A", judgment(60), "B", judgment(50), "C", judgment(45),
                                 "D", judgment(55), "E", judgment(45), "F", judgment(50), "G", judgment(50)])
        trace = []
        history = self.run_method("scouts_d_2", client, generations=2, trace=trace)
        self.assertEqual(history[-1].usage.calls, 15)
        shrink = next(event for event in trace if event["action"] == "shrink")
        self.assertEqual(shrink["detail"], "y")
        self.assertEqual(json.loads(shrink["step_sizes"]), {"x": .25, "y": .125})

    def test_scouts2_restarts_outside_coordinate_valley(self):
        schema = space(dimension_spec("focus", "continuous", ["0", "1"], "0.5"))
        client = ScriptedClient([schema, "A", judgment(60)] + ["A", judgment(60)] * 6 + ["B", judgment(80)])
        trace = []
        history = self.run_method("scouts_d_2", client, generations=4, trace=trace)
        self.assertEqual(history[-1].answer, "B")
        self.assertEqual(history[-1].usage.calls, 17)
        restart = next(event for event in trace if event["action"] == "restart")
        self.assertEqual(json.loads(restart["position"]), {"focus": 0.0})
        self.assertEqual(restart["distance"], .5)

    def test_scouts2_explores_diagonal_and_stops_when_space_exhausted(self):
        schema = space(dimension_spec("method", "categorical", ["direct", "split"], "direct"),
                       dimension_spec("check", "ordinal", ["light", "deep"], "light"))
        client = ScriptedClient([schema, "A", judgment(60), "B", judgment(50), "C", judgment(55),
                                 "D", judgment(80)])
        trace = []
        history = self.run_method("scouts_d_2", client, generations=20, trace=trace)
        self.assertEqual(history[-1].answer, "D")
        self.assertEqual(history[-1].usage.calls, 9)
        move = next(event for event in trace if event["action"] == "move")
        self.assertEqual(json.loads(move["position"]), {"method": "split", "check": "deep"})
        self.assertEqual(move["distance"], 1)
        self.assertTrue(any(event["action"] == "stop" for event in trace))

    def test_scouts2_budget_and_invalid_discovery(self):
        trace = []
        client = ScriptedClient(["invalid", "FINAL: 5"])
        history = self.run_method("scouts_d_2", client, budget=Budget(max_calls=2), trace=trace)
        self.assertEqual(history[-1].answer, "FINAL: 5")
        self.assertEqual(history[-1].usage.calls, 2)
        self.assertEqual([event["action"] for event in trace], ["discovery_failed", "fallback"])
        schema = space(dimension_spec("method", "categorical", ["direct", "split"], "direct"))
        one = self.run_method("scouts_d_2", ScriptedClient(["A"]), budget=Budget(max_calls=1))
        self.assertEqual(one[-1].answer, "A")
        two = self.run_method("scouts_d_2", ScriptedClient([schema, "B"]), budget=Budget(max_calls=2))
        self.assertEqual(two[-1].answer, "B")
        self.assertFalse(two[-1].complete)


class LandscapeTests(unittest.TestCase):
    def test_mixed_distance_and_axis_neighbors(self):
        landscape = Landscape.from_json(space(
            dimension_spec("weight", "continuous", ["0", "1"], "0.5", 2),
            dimension_spec("method", "categorical", ["one", "two", "three"], "one"),
            dimension_spec("checks", "discrete", ["1", "5"], "3"),
            dimension_spec("detail", "ordinal", ["short", "medium", "long"], "medium")))
        self.assertEqual(landscape.initial, (8, 0, 2, 1))
        self.assertEqual(landscape.initial_steps, (4, 1, 1, 1))
        target = (12, 2, 2, 1)
        self.assertAlmostEqual(landscape.distance(landscape.initial, target), 0.3)
        self.assertEqual(landscape.describe(target), {"weight": 0.75, "method": "three", "checks": 3, "detail": "medium"})
        moves = landscape.axial_moves(landscape.initial, landscape.initial_steps)
        self.assertEqual(len(moves), 8)
        self.assertEqual(moves[0].position, (12, 0, 2, 1))
        self.assertEqual(landscape.dimensions[1].distance(0, 2), 1)

    def test_invalid_space_specifications(self):
        axis = dimension_spec("method", "categorical", ["a", "b"], "a")
        for definition in (space(axis, axis), space(dimension_spec("bad", "discrete", ["1", "6"], "7")),
                           space(dimension_spec("bad", "continuous", ["nan", "1"], "0.5")),
                           space(dimension_spec("continuous", "continuous", ["1", "10"], "5"))):
            with self.subTest(definition=definition), self.assertRaises(ValueError):
                Landscape.from_json(definition)

    def test_discovery_can_retain_individually_valid_axes(self):
        valid = dimension_spec("method", "categorical", ["a", "b"], "a")
        invalid = dimension_spec("broken", "continuous", ["a", "b"], "a")
        rejected = []
        landscape = Landscape.from_json(space(valid, invalid), rejected)
        self.assertEqual(len(landscape.dimensions), 1)
        self.assertEqual(len(rejected), 1)
        self.assertIn("broken", rejected[0])


class BenchmarkTests(unittest.TestCase):
    def test_scout_diagnostics_detect_wrong_selection_and_score_ties(self):
        trace = [{"algorithm": "scouts_d", "problem_id": "p1", "action": "evaluate",
                  "score": str(score), "correct": str(correct), "parsed": "5" if correct else "4",
                  "answer": "FINAL: 5" if correct else "FINAL: 4", "expected": "5",
                  "judge_valid": "True"}
                 for score, correct in ((100, True), (100, False), (10, False))]
        checkpoints = [{"algorithm": "scouts_d", "problem_id": "p1", "final": "True",
                        "correct": "False", "parsed": "4", "answer": "FINAL: 4", "expected": "5"}]
        row = diagnose("test-model", trace, checkpoints)[0]
        self.assertEqual(row["paired_score_rank_accuracy"], .75)
        self.assertEqual(row["correct_candidate_problems"], 1)
        self.assertEqual(row["missed_correct_problems"], 1)
        self.assertEqual(row["incorrect_scored_70_or_higher"], 1)

    def test_mock_benchmark_csv_and_paired_summary(self):
        client = ArithmeticClient()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            args = parse_args(["--problems", "3", "--generations", "2", "--population", "2",
                               "--no-plot", "--output", str(output)])
            displayed = io.StringIO()
            with contextlib.redirect_stdout(displayed):
                summary = run_benchmark(args, client)
            self.assertEqual(client.resets, 18)
            self.assertNotIn("FINAL:", displayed.getvalue())
            with (output / "checkpoints.csv").open() as file:
                rows = list(csv.DictReader(file))
            finals = [row for row in rows if row["final"] == "True"]
            self.assertEqual(len(finals), 18)
            self.assertEqual({row["problem_id"] for row in finals if row["algorithm"] == "direct"},
                             {row["problem_id"] for row in finals if row["algorithm"] == "evolutionary"})
            self.assertTrue(all(row["correct"] == "True" for row in rows))
            self.assertTrue(all(row["accuracy"] == 1 for row in summary))
            self.assertTrue(all(row["improvement_pp"] == 0 for row in summary))
            self.assertTrue(all(row["regression_rate"] == 0 for row in summary))
            self.assertTrue((output / "summary.csv").exists())
            self.assertTrue((output / "problems.csv").exists())
            self.assertTrue((output / "config.json").exists())
            self.assertTrue((output / "scout_trace.csv").exists())
            with (output / "scout_trace.csv").open() as file:
                trace = list(csv.DictReader(file))
            self.assertEqual(sum(event["action"] == "discover" for event in trace), 3)
            self.assertTrue(all(event["position"] for event in trace if event["algorithm"] == "scouts_d_2" and event["action"] == "evaluate"))
            spaces, axes = summarize_coordinate_spaces("test-model", trace, rows)
            self.assertEqual(len(spaces), 3)
            self.assertEqual(len(axes), 6)
            self.assertTrue(all(row["space_size"] == 4 for row in spaces))
            self.assertTrue(all(0 <= row["coverage"] <= 1 for row in spaces))

    def test_summary_carries_exhausted_run_and_reports_regression(self):
        from benchmark import Result

        def result(problem, algorithm, generation, correct, complete=True):
            return Result(problem, algorithm, generation, complete, True, 1, 42, 5,
                          5 if correct else 4, correct, "answer", generation, 10, 2, 0, 0.1)

        runs = {("direct", "p1"): [result("p1", "direct", 1, True)],
                ("direct", "p2"): [result("p2", "direct", 1, False)],
                ("sequential", "p1"): [result("p1", "sequential", 1, True),
                                          result("p1", "sequential", 2, False)],
                ("sequential", "p2"): [result("p2", "sequential", 1, True, False)]}
        rows = summarize(runs, ["direct", "sequential"])
        generation_two = next(row for row in rows if row["algorithm"] == "sequential"
                              and row["generation"] == 2)
        self.assertEqual(generation_two["problems"], 2)
        self.assertEqual(generation_two["completed_generation"], 1)
        self.assertEqual(generation_two["accuracy"], .5)
        self.assertEqual(generation_two["improvement_pp"], 0)
        self.assertEqual(generation_two["regression_rate"], 1)
        self.assertEqual(generation_two["mean_calls"], 1.5)


if __name__ == "__main__":
    unittest.main()
