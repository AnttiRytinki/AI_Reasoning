"""Validate and analyze the nine-method paired reasoning experiment."""

import argparse
import ast
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import re
from collections import defaultdict
from fractions import Fraction
from statistics import mean

from answer_parsing import strict_integer, tolerant_integer
from benchmark import write_csv
from benchmark_comprehensive import METHODS, read_csv


def as_bool(value):
    return value is True or value == "True"


def average(items):
    return mean(items) if items else None


def independent_expression(expression):
    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.BinOp):
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -evaluate(node.operand)
        raise ValueError("Unsupported generated arithmetic expression")
    return evaluate(ast.parse(expression, mode="eval").body)


def objective(values, coefficients):
    return sum(value * coefficient for value, coefficient in zip(values, coefficients))


def true_feasible(values, constraints):
    if any(type(value) is not int or value < 0 for value in values):
        return False
    for constraint in constraints:
        lhs = objective(values, constraint["coefficients"])
        rhs = constraint["rhs"]
        if constraint["relation"] == "<=" and lhs > rhs:
            return False
        if constraint["relation"] == ">=" and lhs < rhs:
            return False
    return True


def independent_expected(problem):
    data = json.loads(problem["metadata"])
    family = problem["family"]
    if family == "arithmetic":
        return independent_expression(data["expression"])
    if family == "logic":
        solutions = []
        for order in itertools.permutations(data["people"]):
            locations = dict(zip(order, range(1, len(order) + 1)))
            valid = True
            for kind, a, b, gap in data["clues"]:
                if kind == "before":
                    valid &= locations[a] < locations[b]
                elif kind == "gap":
                    valid &= locations[b] - locations[a] == gap
                else:
                    valid &= locations[a] == gap
            if valid:
                solutions.append(locations[data["target"]])
        if len(solutions) != 1:
            raise ValueError("Logic problem does not have a unique solution")
        return solutions[0]
    # Derive coordinate bounds independently from the true resource rows.
    constraints = data["constraints"]
    bounds = [min(row["rhs"] // row["coefficients"][axis] for row in constraints
                  if row["relation"] == "<=" and row["coefficients"][axis] > 0)
              for axis in range(len(data["variables"]))]
    values = [objective(point, data["objective"]) for point in itertools.product(*(range(b + 1) for b in bounds))
              if true_feasible(point, constraints)]
    return (max if data["sense"] == "maximize" else min)(values)


def verify_formal_point(event, problem):
    if problem["family"] != "optimization" or not event.get("position"):
        return None, None, None
    specification = json.loads(problem["metadata"])
    variables = specification["variables"]
    try:
        position = json.loads(event["position"])
        values = {}
        for name, value in position.items():
            tokens = set(re.findall(r"[a-z0-9]+", name.casefold()))
            matches = tokens.intersection(variables)
            if len(matches) != 1 or type(value) is not int:
                return None, None, None
            variable = matches.pop()
            if variable in values:
                return None, None, None
            values[variable] = value
        if set(values) != set(variables):
            return None, None, None
        point = tuple(values[name] for name in variables)
        feasible = true_feasible(point, specification["constraints"])
        claimed = Fraction(event["objective_value"])
        actual = objective(point, specification["objective"])
        matches_objective = claimed == actual
        return feasible, matches_objective, feasible and matches_objective and actual == int(problem["expected"])
    except (ValueError, KeyError, TypeError, AttributeError, ZeroDivisionError):
        return None, None, None


def scout_diagnostics(final, events, problem):
    semantic = [row for row in events if row["action"] == "evaluate" and row.get("scope") != "formal"]
    valid = [row for row in semantic if as_bool(row.get("judge_valid"))]
    scores_correct = [int(row["score"]) for row in valid if tolerant_integer(row["answer"]) == int(problem["expected"])]
    scores_wrong = [int(row["score"]) for row in valid if tolerant_integer(row["answer"]) != int(problem["expected"])]
    numeric = [row for row in events if row["action"] == "evaluate" and row.get("scope") == "formal"]
    formal_verification = [verify_formal_point(row, problem) for row in numeric]
    result = next((row for row in reversed(events) if row["action"] == "result" and row.get("scope") == "formal"), None)
    result_feasible, objective_matches, result_correct = verify_formal_point(result, problem) if result else (None, None, None)
    discovery = next((row for row in events if row["action"] == "discover"), None)
    dimensions = len(json.loads(discovery["dimensions"])) if discovery and discovery.get("dimensions") else 0
    candidate_correct = (as_bool(final["correct"]) or any(tolerant_integer(row["answer"]) == int(problem["expected"])
                                                         for row in semantic)
                         or any(correct is True for _, _, correct in formal_verification))
    return {
        "formal_mode": any(row["action"] == "formulate" for row in events),
        "formal_fallback": any(row["action"] == "formal_fallback" for row in events),
        "formulation_attempts": sum(row["action"] == "formulate_attempt" for row in events),
        "dimension_discovery": discovery is not None, "dimensions": dimensions,
        "semantic_evaluations": len(semantic), "valid_judgments": len(valid),
        "correct_judgments": len(scores_correct), "incorrect_judgments": len(scores_wrong),
        "correct_score_total": sum(scores_correct), "incorrect_score_total": sum(scores_wrong),
        "judge_rank_accuracy": (mean(1 if a > b else .5 if a == b else 0 for a in scores_correct for b in scores_wrong)
                                if scores_correct and scores_wrong else None),
        "numeric_point_evaluations": len(numeric),
        "numeric_model_feasible": sum(as_bool(row.get("feasible")) for row in numeric),
        "numeric_true_optimal_found": any(correct is True for _, _, correct in formal_verification),
        "formal_result_true_feasible": result_feasible, "formal_result_objective_matches": objective_matches,
        "formal_result_true_optimal": result_correct,
        "cache_hits": sum(row["action"] == "cache_hit" for row in events),
        "local_moves": sum(row["action"] == "move" for row in events),
        "scope_reductions": sum(row["action"] == "shrink" for row in events),
        "valleys_recorded": sum(row["action"] == "remember_valley" for row in events),
        "ridge_crossings": sum(row["action"] == "cross_exit" for row in events),
        "restarts": sum(row["action"] == "restart" for row in events),
        "correct_candidate_found": candidate_correct,
        "missed_correct_candidate": candidate_correct and not as_bool(final["correct"]),
    }


def load_completed(root, partial=False):
    plan = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    finals, checkpoints, diagnostics = [], [], []
    reference = {}
    complete_count = 0
    for tier, budget in plan["budgets"].items():
        for family in plan["families"]:
            for seed in plan["seeds"]:
                folder = root / f"{tier}-{family}-{seed}"
                path = folder / "config.json"
                if not path.exists():
                    if partial:
                        continue
                    raise ValueError(f"Missing cohort {folder.name}")
                config = json.loads(path.read_text(encoding="utf-8"))
                if "completed_utc" not in config:
                    if partial:
                        continue
                    raise ValueError(f"Incomplete cohort {folder.name}")
                expected_config = {"model": plan["model"], "model_digest": plan["model_digest"], "generator": family,
                                   "seed": seed, "max_calls": budget["max_calls"],
                                   "max_output_tokens": budget["max_output_tokens"], "num_predict": plan["num_predict"],
                                   "num_ctx": plan["num_ctx"], "generations": plan["generations"],
                                   "population": plan["population"], "temperature": plan["temperature"],
                                   "algorithm_names": plan["methods"], "grading_mode": plan["primary_grader"]}
                for key, value in expected_config.items():
                    if config.get(key) != value:
                        raise ValueError(f"Protocol mismatch in {folder.name}: {key}")
                for name, digest in config["source_sha256"].items():
                    if plan["source_sha256"].get(name) != digest:
                        raise ValueError(f"Source mismatch in {folder.name}: {name}")
                problem_file = folder / "problems.csv"
                contents = problem_file.read_bytes()
                if reference.setdefault((family, seed), contents) != contents:
                    raise ValueError("The two budgets received different problem sets or execution orders")
                problems = {row["id"]: row for row in read_csv(problem_file)}
                if len(problems) != plan["problems_per_family_seed"]:
                    raise ValueError("Unexpected problem count")
                for problem in problems.values():
                    if independent_expected(problem) != int(problem["expected"]):
                        raise ValueError(f"Independent ground truth mismatch: {problem['id']}")
                trace = defaultdict(list)
                trace_path = folder / "scout_trace.csv"
                if trace_path.exists():
                    for row in read_csv(trace_path):
                        trace[row["algorithm"], row["problem_id"]].append(row)
                groups = defaultdict(list)
                for row in read_csv(folder / "checkpoints.csv"):
                    groups[row["algorithm"], row["problem_id"]].append(row)
                if set(groups) != {(name, key) for name in plan["methods"] for key in problems}:
                    raise ValueError(f"Missing or extra problem/algorithm runs in {folder.name}")
                for (algorithm, problem_id), history in groups.items():
                    problem = problems[problem_id]
                    expected = int(problem["expected"])
                    if [int(row["generation"]) for row in history] != list(range(1, len(history) + 1)):
                        raise ValueError("Checkpoint numbering is not contiguous")
                    if [as_bool(row["final"]) for row in history] != [False] * (len(history) - 1) + [True]:
                        raise ValueError("Final checkpoint flags are inconsistent")
                    for field in ("calls", "output_tokens", "input_tokens", "seconds"):
                        values = [float(row[field]) for row in history]
                        if any(a > b for a, b in zip(values, values[1:])):
                            raise ValueError(f"Nonmonotonic resource count: {field}")
                    for row in history:
                        parsed = tolerant_integer(row["answer"])
                        if (int(row["expected"]) != expected or parsed != (int(row["parsed"]) if row["parsed"] else None)
                                or (parsed == expected) != as_bool(row["correct"])):
                            raise ValueError("Checkpoint grading mismatch")
                        if int(row["calls"]) > budget["max_calls"] or int(row["output_tokens"]) > budget["max_output_tokens"]:
                            raise ValueError("Run exceeded its LLM budget")
                        checkpoints.append({"tier": tier, "family": problem["family"], "difficulty": problem["difficulty"],
                                            "seed": seed, **row, "strict_correct": strict_integer(row["answer"]) == expected})
                    final = checkpoints[-1]
                    data = {"numeric_point_evaluations": 0}
                    if algorithm in ("scouts_d", "scouts_d_2", "scouts_d_3"):
                        data = scout_diagnostics(final, trace[algorithm, problem_id], problem)
                        if data["numeric_point_evaluations"] > plan["formal_point_cap"]:
                            raise ValueError("Formal point-evaluation cap exceeded")
                        diagnostics.append({"tier": tier, "family": problem["family"], "difficulty": problem["difficulty"],
                                            "seed": seed, "problem_id": problem_id, "algorithm": algorithm, **data})
                    finals.append({**final, "numeric_point_evaluations": data["numeric_point_evaluations"]})
                complete_count += 1
    if not finals:
        raise ValueError("No completed cohorts found")
    return plan, finals, checkpoints, diagnostics, complete_count


def wilson(successes, n):
    p = successes / n
    z = 1.959963984540054
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0, center - half), min(1, center + half)


def paired_comparison(rows, comparator, plan):
    other = {row["problem_id"]: as_bool(row["correct"]) for row in comparator}
    strata = defaultdict(list)
    improved = regressed = 0
    for row in rows:
        first = as_bool(row["correct"])
        second = other[row["problem_id"]]
        improved += first and not second
        regressed += second and not first
        strata[row["family"]].append(int(first) - int(second))
    n = len(rows)
    rng = random.Random(plan["bootstrap_seed"])
    samples = sorted(100 * sum(sum(rng.choices(values, k=len(values))) for values in strata.values()) / n
                     for _ in range(plan["bootstrap_resamples"]))
    discordant = improved + regressed
    pvalue = min(1., 2 * sum(math.comb(discordant, k) for k in range(min(improved, regressed) + 1))
                 / (2 ** discordant)) if discordant else 1.
    baseline_correct = sum(other.values())
    return {"improvement_pp": 100 * (improved - regressed) / n,
            "paired_ci_low_pp": samples[int(.025 * (len(samples) - 1))],
            "paired_ci_high_pp": samples[int(.975 * (len(samples) - 1))],
            "improvements": improved, "regressions": regressed,
            "regression_rate": regressed / baseline_correct if baseline_correct else None,
            "mcnemar_exact_p": pvalue}


def summarize(plan, finals, diagnostics):
    summary, pairwise, scout = [], [], []
    for tier in plan["budgets"]:
        tier_rows = [row for row in finals if row["tier"] == tier]
        if not tier_rows:
            continue
        for family in ("all", "arithmetic", "logic", "optimization"):
            cohort = [row for row in tier_rows if family == "all" or row["family"] == family]
            if not cohort:
                continue
            for difficulty in ("all", "standard", "hard") if family != "all" else ("all",):
                selected = [row for row in cohort if difficulty == "all" or row["difficulty"] == difficulty]
                if not selected:
                    continue
                by_algorithm = {name: [row for row in selected if row["algorithm"] == name] for name in plan["methods"]}
                for name, rows in by_algorithm.items():
                    n = len(rows)
                    correct = sum(as_bool(row["correct"]) for row in rows)
                    low, high = wilson(correct, n)
                    summary.append({"tier": tier, "family": family, "difficulty": difficulty, "algorithm": name,
                                    "problems": n, "correct": correct, "accuracy": correct / n,
                                    "accuracy_ci_low": low, "accuracy_ci_high": high,
                                    "strict_accuracy": mean(as_bool(row["strict_correct"]) for row in rows),
                                    **paired_comparison(rows, by_algorithm["direct"], plan),
                                    **{f"mean_{field}": mean(float(row[field]) for row in rows)
                                       for field in ("calls", "input_tokens", "output_tokens", "seconds", "numeric_point_evaluations")}})
                if difficulty == "all":
                    for first, second in itertools.combinations(plan["methods"], 2):
                        pairwise.append({"tier": tier, "family": family, "first": first, "second": second,
                                         "problems": len(by_algorithm[first]),
                                         **paired_comparison(by_algorithm[first], by_algorithm[second], plan)})
                    for name in ("scouts_d", "scouts_d_2", "scouts_d_3"):
                        ds = [row for row in diagnostics if row["tier"] == tier and row["algorithm"] == name
                              and (family == "all" or row["family"] == family)]
                        correct_count = sum(row["correct_judgments"] for row in ds)
                        incorrect_count = sum(row["incorrect_judgments"] for row in ds)
                        scout.append({"tier": tier, "family": family, "algorithm": name, "problems": len(ds),
                                      "formal_modes": sum(row["formal_mode"] for row in ds),
                                      "formal_fallbacks": sum(row["formal_fallback"] for row in ds),
                                      "formal_true_optimal_results": sum(row["formal_result_true_optimal"] is True for row in ds),
                                      "formal_result_mapped": sum(row["formal_result_true_feasible"] is not None for row in ds),
                                      "mean_numeric_point_evaluations": mean(row["numeric_point_evaluations"] for row in ds),
                                      "spaces_discovered": sum(row["dimension_discovery"] for row in ds),
                                      "mean_discovered_dimensions": average([row["dimensions"] for row in ds if row["dimension_discovery"]]),
                                      "valid_judgments": sum(row["valid_judgments"] for row in ds),
                                      "semantic_evaluations": sum(row["semantic_evaluations"] for row in ds),
                                      "mean_judge_score_correct": sum(row["correct_score_total"] for row in ds) / correct_count if correct_count else None,
                                      "mean_judge_score_wrong": sum(row["incorrect_score_total"] for row in ds) / incorrect_count if incorrect_count else None,
                                      "judge_rank_accuracy": average([row["judge_rank_accuracy"] for row in ds if row["judge_rank_accuracy"] is not None]),
                                      **{f"total_{key}": sum(row[key] for row in ds) for key in
                                         ("cache_hits", "local_moves", "scope_reductions", "valleys_recorded", "ridge_crossings", "restarts",
                                          "correct_candidate_found", "missed_correct_candidate")}})
    return summary, pairwise, scout


def progress_rows(plan, checkpoints):
    rows = []
    for tier in plan["budgets"]:
        for method in plan["methods"]:
            histories = defaultdict(list)
            for row in checkpoints:
                if row["tier"] == tier and row["algorithm"] == method:
                    histories[row["problem_id"]].append(row)
            if not histories:
                continue
            for generation in range(1, max(len(history) for history in histories.values()) + 1):
                values = [history[min(generation, len(history)) - 1] for history in histories.values()]
                rows.append({"tier": tier, "algorithm": method, "generation": generation, "problems": len(values),
                             "accuracy": mean(as_bool(row["correct"]) for row in values),
                             "mean_output_tokens": mean(float(row["output_tokens"]) for row in values),
                             "mean_seconds": mean(float(row["seconds"]) for row in values)})
    return rows


def plots(root, plan, summary, progress):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Patch

    display = {"direct": "Direct", "native_thinking": "Native CoT", "sequential": "Sequential",
               "self_consistency": "Self-consistency", "beam_search": "Beam search", "evolutionary": "Evolutionary",
               "scouts_d": "ScoutsD", "scouts_d_2": "ScoutsD_2", "scouts_d_3": "ScoutsD_3"}
    methods = plan["methods"]
    tiers = [tier for tier in plan["budgets"] if any(row["tier"] == tier for row in summary)]
    colors = {method: f"C{i}" for i, method in enumerate(methods)}
    overall = {(row["tier"], row["algorithm"]): row for row in summary if row["family"] == "all"}
    fig, axes = plt.subplots(1, len(tiers), figsize=(6.8 * len(tiers), 5), squeeze=False)
    for axis, tier in zip(axes[0], tiers):
        for i, method in enumerate(methods):
            row = overall[tier, method]
            strict, numeric = 100 * row["strict_accuracy"], 100 * row["accuracy"]
            axis.bar(i, strict, color=colors[method])
            axis.bar(i, numeric - strict, bottom=strict, color=colors[method], alpha=.45, hatch="///")
            axis.text(i, min(numeric + 2, 102), f"{numeric:.0f}", ha="center", fontsize=8)
        axis.set(title=f"{tier.title()} budget ({overall[tier, 'direct']['problems']} problems)", ylabel="Accuracy (%)", ylim=(0, 108))
        axis.set_xticks(range(len(methods)), [display[name] for name in methods], rotation=45, ha="right")
        axis.grid(axis="y", alpha=.22)
    fig.legend([Patch(facecolor="gray"), Patch(facecolor="white", edgecolor="gray", hatch="///")],
               ["Strict format", "Additional correct numeric answers"], loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, 0, 1, .91))
    fig.savefig(root / "accuracy_comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(len(tiers), 3, figsize=(15, 4.1 * len(tiers)), squeeze=False, layout="constrained")
    for row_axes, tier in zip(axes, tiers):
        for axis, field, label in zip(row_axes, ("mean_output_tokens", "mean_seconds", "generation"),
                                      ("Mean generated tokens", "Mean wall-clock seconds", "Generation")):
            for method in methods:
                series = [row for row in progress if row["tier"] == tier and row["algorithm"] == method]
                axis.plot([row[field] for row in series], [100 * row["accuracy"] for row in series],
                          marker="o", markersize=3, linewidth=1.3, label=display[method], color=colors[method])
            axis.set(title=f"{tier.title()} budget", xlabel=label, ylabel="Numeric accuracy (%)", ylim=(-2, 104))
            axis.grid(alpha=.22)
        row_axes[0].legend(fontsize="x-small", loc="best")
    fig.savefig(root / "accuracy_progress.png", dpi=160)
    plt.close(fig)

    combinations = [(tier, family) for tier in tiers for family in ("arithmetic", "logic", "optimization")
                    if any(row["tier"] == tier and row["family"] == family for row in summary)]
    by_family = {(row["tier"], row["family"], row["algorithm"]): row["accuracy"] for row in summary if row["difficulty"] == "all"}
    matrix = np.array([[100 * by_family[tier, family, method] for method in methods] for tier, family in combinations])
    fig, axis = plt.subplots(figsize=(12, 4.7), layout="constrained")
    heatmap = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            axis.text(j, i, f"{value:.0f}%", ha="center", va="center", color="white" if value > 60 else "black")
    axis.set_xticks(range(len(methods)), [display[name] for name in methods], rotation=35, ha="right")
    axis.set_yticks(range(len(combinations)), [f"{tier.title()} / {family}" for tier, family in combinations])
    fig.colorbar(heatmap, ax=axis, label="Numeric accuracy (%)")
    fig.savefig(root / "family_accuracy.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--partial", action="store_true", help="Analyze completed cohorts while the suite runs")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    plan, finals, checkpoints, diagnostics, complete = load_completed(args.directory, args.partial)
    summary, pairwise, scout = summarize(plan, finals, diagnostics)
    progress = progress_rows(plan, checkpoints)
    for filename, rows in (("run_results.csv", finals), ("all_checkpoints.csv", checkpoints),
                           ("comparison_summary.csv", summary), ("pairwise_comparison.csv", pairwise),
                           ("scout_run_diagnostics.csv", diagnostics), ("scout_diagnostics.csv", scout),
                           ("accuracy_progress.csv", progress)):
        write_csv(args.directory / filename, rows)
    if not args.no_plot:
        plots(args.directory, plan, summary, progress)
    print(f"Validated {complete} cohorts ({len(finals)} final runs); files saved in {args.directory.resolve()}")
    for row in summary:
        if row["family"] == "all":
            print(f"{row['tier']:<5} {row['algorithm']:<18} {row['accuracy']:>6.1%} "
                  f"strict={row['strict_accuracy']:>6.1%}  tokens={row['mean_output_tokens']:>7.1f}  "
                  f"seconds={row['mean_seconds']:>6.2f}")


if __name__ == "__main__":
    main()
