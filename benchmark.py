"""Reproducible, independently graded reasoning benchmarks."""

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import sys

import requests

from answer_parsing import strict_integer
from challenge_problems import CHALLENGE_GENERATORS

from reasoning import (ALGORITHMS, ANSWER_FORMAT, JUDGE_FORMAT, JUDGE_NUM_PREDICT, MODEL, URL,
                       Budget, OllamaClient, run_algorithm)


@dataclass(frozen=True)
class Problem:
    id: str
    question: str
    expected: int


class ArithmeticGenerator:
    answer_format = ANSWER_FORMAT

    @staticmethod
    def generate(count, seed):
        rng = random.Random(seed)
        problems = []
        seen = set()
        while len(problems) < count:
            a, b, c = (rng.randint(2, 99) for _ in range(3))
            operation = rng.randrange(4)
            if operation == 0:
                expression, expected = f"({a} + {b}) * {c}", (a + b) * c
            elif operation == 1:
                expression, expected = f"{a} * {b} - {c}", a * b - c
            elif operation == 2:
                expression, expected = f"{a} - {b} * {c}", a - b * c
            else:
                expression, expected = f"({a} - {b}) * {c}", (a - b) * c
            if expression in seen:
                continue
            seen.add(expression)
            problems.append(Problem(f"p{len(problems) + 1:04d}",
                                    f"Calculate {expression} exactly.", expected))
        return problems

    parse_answer = staticmethod(strict_integer)

GENERATORS = {"arithmetic": ArithmeticGenerator(), **CHALLENGE_GENERATORS}
DEFAULT_ALGORITHMS = ["direct", "sequential", "evolutionary", "scouts_local", "scouts_d", "scouts_d_2"]


@dataclass(frozen=True)
class Result:
    problem_id: str
    algorithm: str
    generation: int
    generation_complete: bool
    final: bool
    execution_order: int
    llm_seed: int
    expected: int
    parsed: int | None
    correct: bool
    answer: str
    calls: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    seconds: float


def summarize(runs, algorithm_names):
    """Use a run's last checkpoint for later generations if its budget expired."""
    baseline = {problem_id: history[-1].correct
                for (name, problem_id), history in runs.items() if name == "direct"}
    rows = []
    for name in algorithm_names:
        histories = [history for (algorithm, _), history in runs.items() if algorithm == name]
        if not histories:
            continue
        last_generation = max(history[-1].generation for history in histories)
        groups = [("generation", generation, [history[min(generation, len(history)) - 1]
                                               for history in histories])
                  for generation in range(1, last_generation + 1)]
        groups.append(("final", None, [history[-1] for history in histories]))
        for kind, generation, results in groups:
            count = len(results)
            correct = sum(row.correct for row in results)
            paired = [row for row in results if row.problem_id in baseline]
            baseline_correct = sum(baseline[row.problem_id] for row in paired)
            regressions = sum(baseline[row.problem_id] and not row.correct for row in paired)
            row = {"algorithm": name, "kind": kind, "generation": generation,
                   "problems": count, "correct": correct, "accuracy": correct / count,
                   "unparseable": sum(result.parsed is None for result in results),
                   "completed_generation": (sum(result.generation == generation and result.generation_complete
                                                for result in results) if generation is not None else None),
                   "paired_problems": len(paired), "baseline_correct": baseline_correct,
                   "improvement_pp": (100 * (sum(result.correct for result in paired) - baseline_correct)
                                      / len(paired) if paired else None),
                   "regressions": regressions,
                   "regression_rate": regressions / baseline_correct if baseline_correct else None}
            for field in ("calls", "input_tokens", "output_tokens", "cached_input_tokens", "seconds"):
                total = sum(getattr(result, field) for result in results)
                row[f"total_{field}"] = total
                row[f"mean_{field}"] = total / count
            rows.append(row)
    return rows


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(rows[0])
    # Replace snapshots atomically so an interrupted update cannot truncate a CSV.
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


class LivePlot:
    def __init__(self, total_problems, headless=False, show_final=True):
        import matplotlib
        if headless:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator
        self.plt = plt
        self.generation_locator = MaxNLocator(integer=True)
        self.total_problems = total_problems
        self.show_final = show_final
        self.fig, self.axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
        self.interactive = matplotlib.get_backend().lower() not in {"agg", "pdf", "svg", "ps", "cairo", "template"}
        if self.interactive:
            plt.ion()
            plt.show(block=False)

    def update(self, summary, algorithm_names):
        fields = ("mean_output_tokens", "mean_seconds", "generation")
        labels = ("Mean generated tokens per problem", "Mean wall-clock seconds per problem", "Generation")
        styles = {
            "direct": {"marker": "o", "markerfacecolor": "none", "markersize": 11, "zorder": 4},
            "sequential": {"marker": "s", "markerfacecolor": "none", "markersize": 8,
                           "linestyle": "--", "zorder": 3},
            "evolutionary": {"marker": "^", "markersize": 5, "zorder": 2},
            "scouts_local": {"marker": "D", "markersize": 6, "linestyle": ":"},
            "scouts_d": {"marker": "P", "markersize": 8, "linestyle": "-."},
            "scouts_d_2": {"marker": "X", "markersize": 8, "linestyle": "--"},
            "scouts_d_3": {"marker": "v", "markersize": 8, "linestyle": "-."},
            "scouts_d_3_logic": {"marker": "+", "markersize": 9, "linestyle": "--"},
            "scouts_d_3_auto": {"marker": "p", "markersize": 8, "linestyle": "-"},
            "native_thinking": {"marker": "h", "markersize": 7},
            "self_consistency": {"marker": "*", "markersize": 7, "linestyle": ":"},
            "beam_search": {"marker": "<", "markersize": 6, "linestyle": "--"},
        }
        for axis, field, label in zip(self.axes, fields, labels):
            axis.clear()
            axis.set(xlabel=label, ylabel="Accuracy (%)", ylim=(-5, 105))
            axis.grid(alpha=0.25)
            for color_index, name in enumerate(algorithm_names):
                rows = [row for row in summary if row["algorithm"] == name and row["kind"] == "generation"]
                if rows:
                    axis.plot([row[field] for row in rows], [100 * row["accuracy"] for row in rows],
                              color=f"C{color_index % 10}", **styles.get(name, {"marker": "o"}),
                              label=f"{name} ({rows[0]['problems']}/{self.total_problems})")
            if axis.lines:
                axis.legend(loc="best", fontsize="small")
        self.axes[-1].xaxis.set_major_locator(self.generation_locator)
        if self.interactive and self.plt.fignum_exists(self.fig.number):
            self.fig.canvas.draw_idle()
            self.plt.pause(0.01)

    def finish(self, path):
        self.fig.savefig(path, dpi=150)
        if self.show_final and self.interactive and self.plt.fignum_exists(self.fig.number):
            self.plt.ioff()
            self.plt.show()
        self.plt.close(self.fig)


def run_benchmark(args, client, plot=None):
    generator = GENERATORS[args.generator]
    problems = generator.generate(args.problems, args.seed)
    # Keep workload generation and execution randomization independent.
    seed_rng = random.Random(args.seed ^ 0xA8A17)
    order_rng = random.Random(args.seed ^ 0xB1E5)
    algorithm_names = list(dict.fromkeys(args.algorithms))
    problem_seeds = {problem.id: seed_rng.randrange(2**31) for problem in problems}
    orders = {}
    for problem in problems:
        order = algorithm_names.copy()
        order_rng.shuffle(order)
        orders[problem.id] = order

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "problems.csv", [dict(asdict(problem), llm_seed=problem_seeds[problem.id],
                                           algorithm_order=" ".join(orders[problem.id])) for problem in problems])
    config = vars(args).copy()
    config.update(client.server_info(), python_version=sys.version.split()[0],
                  started_utc=datetime.now(timezone.utc).isoformat(), think=False,
                  thinking_modes={name: name == "native_thinking" for name in algorithm_names},
                  grading_mode="tolerant_integer" if args.generator in CHALLENGE_GENERATORS else "strict_integer",
                  algorithm_names=algorithm_names, answer_format=generator.answer_format,
                  judge_format=JUDGE_FORMAT, judge_num_predict=JUDGE_NUM_PREDICT,
                  source_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                 for name in ("reasoning.py", "benchmark.py", "scouts_d_2.py", "scouts_d_3.py",
                                              "scouts_d_3_logic.py", "scouts_d_3_auto.py", "answer_parsing.py", "challenge_problems.py")})
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Model {args.model} | {len(problems)} problems | seed {args.seed}", flush=True)
    if args.reuse_model:
        client.warm_up()
    budget = Budget(args.max_calls, args.max_output_tokens, args.num_predict)
    runs = {}
    scout_events = []
    for index, problem in enumerate(problems, 1):
        for order, name in enumerate(orders[problem.id], 1):
            if not args.reuse_model:
                client.reset_and_warm_up()
            if not runs:
                config["loaded_model"] = client.loaded_model_info()
                (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            trace = []
            history = run_algorithm(name, client, problem.question, budget=budget,
                                    generations=args.generations, population=args.population,
                                    seed=problem_seeds[problem.id], temperature=args.temperature,
                                    answer_format=generator.answer_format, verbose=args.verbose, trace=trace)
            results = []
            for checkpoint in history:
                parsed = generator.parse_answer(checkpoint.answer)
                results.append(Result(problem.id, name, checkpoint.generation, checkpoint.complete,
                                      checkpoint is history[-1], order, problem_seeds[problem.id],
                                      problem.expected, parsed, parsed == problem.expected,
                                      checkpoint.answer, **asdict(checkpoint.usage)))
            runs[name, problem.id] = results
            for event in trace:
                parsed = generator.parse_answer(event["answer"])
                # The two Scout versions share a trace schema. Coordinate
                # fields are blank for the original version's semantic moves.
                coordinates = {field: event.get(field, "") for field in
                               ("position", "origin_position", "step_sizes", "distance", "dimensions", "dimensions_raw", "detail",
                                "formulation", "validation", "feasible", "objective_value", "constraint_values", "point_evaluations")}
                scout_events.append({"problem_id": problem.id, "algorithm": name, **event, **coordinates,
                                     "expected": problem.expected, "parsed": parsed,
                                     "correct": parsed == problem.expected})
            final = results[-1]
            print(f"[{index}/{len(problems)}] {name:<12} {'correct' if final.correct else 'wrong':<7} "
                  f"calls={final.calls:<3} tokens={final.output_tokens:<5} time={final.seconds:.2f}s", flush=True)
            summary = summarize(runs, algorithm_names)
            write_csv(output / "checkpoints.csv", [asdict(row) for checkpoints in runs.values() for row in checkpoints])
            write_csv(output / "summary.csv", summary)
            if scout_events:
                write_csv(output / "scout_trace.csv", scout_events)
            if plot is not None:
                plot.update(summary, algorithm_names)

    print("\nFinal results")
    print(f"{'Algorithm':<15} {'Accuracy':>9} {'Mean calls':>11} {'Mean output':>12} {'Mean sec':>9} {'Change (pp)':>12} {'Regression':>11}")
    for row in summary:
        if row["kind"] == "final":
            rate = "n/a" if row["regression_rate"] is None else f"{row['regression_rate']:.1%}"
            change = "n/a" if row["improvement_pp"] is None else f"{row['improvement_pp']:+.1f}"
            print(f"{row['algorithm']:<15} {row['accuracy']:>9.1%} {row['mean_calls']:>11.1f} "
                  f"{row['mean_output_tokens']:>12.1f} {row['mean_seconds']:>9.2f} "
                  f"{change:>12} {rate:>11}")
    print(f"\nResults saved in {output.resolve()}", flush=True)
    config["completed_utc"] = datetime.now(timezone.utc).isoformat()
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    if plot is not None:
        plot.finish(output / "accuracy.png")
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problems", type=int, default=10)
    parser.add_argument("--generator", choices=GENERATORS, default="arithmetic")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--population", type=int, default=3)
    parser.add_argument("--max-calls", type=int, default=16)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--num-predict", type=int, default=256)
    parser.add_argument("--num-ctx", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--url", default=URL)
    model_group = parser.add_mutually_exclusive_group()
    model_group.add_argument("--model", default=MODEL)
    model_group.add_argument("--models", nargs="+", help="Run the same experiment for multiple models")
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS,
                        default=DEFAULT_ALGORITHMS,
                        help="Select algorithms to benchmark; include direct for paired comparisons")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--output", default=str(Path("benchmark_results") /
                        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")))
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--reuse-model", action="store_true",
                        help="Keep the model loaded across runs (permits cross-run prompt caching)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--headless", action="store_true", help="Save the plot without opening a window")
    mode.add_argument("--no-plot", action="store_true", help="Skip visualization (matplotlib is not required)")
    args = parser.parse_args(argv)
    if (min(args.problems, args.generations, args.max_calls, args.max_output_tokens,
            args.num_predict, args.num_ctx) < 1 or args.population < 2 or args.timeout <= 0
            or not 0 <= args.temperature <= 2):
        parser.error("Budget/size limits and timeout must be positive, population >= 2, temperature in [0, 2]")
    if args.generator == "arithmetic" and args.problems > 4 * 98**3:
        parser.error("Requested problem count exceeds the number of unique arithmetic expressions")
    return args


def run_model_comparison(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    comparison = []
    for index, model in enumerate(dict.fromkeys(args.models), 1):
        folder = output / f"{index:02d}-{re.sub(r'[^A-Za-z0-9._-]+', '-', model)}"
        model_args = argparse.Namespace(**vars(args))
        model_args.model = model
        model_args.output = str(folder)
        client = OllamaClient(args.url, model, args.timeout, args.num_ctx)
        plot = None if args.no_plot else LivePlot(args.problems, headless=args.headless, show_final=False)
        summary = run_benchmark(model_args, client, plot)
        client.unload()
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        for row in summary:
            if row["kind"] == "final":
                comparison.append({"model": model, "model_digest": config["model_digest"], **row})
        write_csv(output / "comparison.csv", comparison)
    print(f"\nModel comparison saved in {output.resolve()}", flush=True)
    return comparison


def main():
    args = parse_args()
    try:
        if args.models:
            run_model_comparison(args)
        else:
            plot = None if args.no_plot else LivePlot(args.problems, headless=args.headless)
            run_benchmark(args, OllamaClient(args.url, args.model, args.timeout, args.num_ctx), plot)
    except (requests.RequestException, RuntimeError, ValueError, OSError, ImportError) as error:
        print(f"Benchmark failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
