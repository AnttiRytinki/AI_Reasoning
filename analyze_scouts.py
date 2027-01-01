"""Measure Scout judge reliability and search behavior from completed benchmark CSVs."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean

from answer_parsing import tolerant_integer as parse_for_format_audit
from benchmark import write_csv


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def is_true(row, field):
    return row[field] == "True"


def mean_or_blank(values):
    return mean(values) if values else None


def audit_format(model, checkpoints):
    final = [row for row in checkpoints if is_true(row, "final")]
    judged = [(row, parse_for_format_audit(row["answer"])) for row in final]
    baseline = {row["problem_id"]: parsed == int(row["expected"])
                for row, parsed in judged if row["algorithm"] == "direct"}
    summary = []
    for algorithm in dict.fromkeys(row["algorithm"] for row in final):
        rows = [(row, parsed) for row, parsed in judged if row["algorithm"] == algorithm]
        strict_correct = sum(is_true(row, "correct") for row, _ in rows)
        audit_correct = sum(parsed == int(row["expected"]) for row, parsed in rows)
        paired = [(row, parsed) for row, parsed in rows if row["problem_id"] in baseline]
        baseline_correct = sum(baseline[row["problem_id"]] for row, _ in paired)
        regressions = sum(baseline[row["problem_id"]] and parsed != int(row["expected"]) for row, parsed in paired)
        summary.append({
            "model": model, "algorithm": algorithm, "problems": len(rows),
            "strict_correct": strict_correct, "strict_accuracy": strict_correct / len(rows),
            "audit_correct": audit_correct, "audit_accuracy": audit_correct / len(rows),
            "recovered_correct": audit_correct - strict_correct,
            "strict_unparseable": sum(not row["parsed"] for row, _ in rows),
            "audit_unparseable": sum(parsed is None for _, parsed in rows),
            "audit_improvement_pp": (100 * (sum(parsed == int(row["expected"]) for row, parsed in paired)
                                           - baseline_correct) / len(paired) if paired else None),
            "audit_regression_rate": regressions / baseline_correct if baseline_correct else None,
        })
    return summary


def diagnose(model, trace, checkpoints):
    results = []
    for algorithm in ("scouts_local", "scouts_d", "scouts_d_2"):
        events = [row for row in trace if row["algorithm"] == algorithm]
        final = [row for row in checkpoints if row["algorithm"] == algorithm and is_true(row, "final")]
        if not final:
            continue
        evaluated = [dict(row, audit_correct=parse_for_format_audit(row["answer"]) == int(row["expected"]))
                     for row in events if row["action"] == "evaluate"]
        valid = [row for row in evaluated if is_true(row, "judge_valid")]
        correct_scores = [int(row["score"]) for row in valid if is_true(row, "correct")]
        incorrect_scores = [int(row["score"]) for row in valid if not is_true(row, "correct")]
        parseable_wrong = [int(row["score"]) for row in valid if row["parsed"] and not is_true(row, "correct")]
        unparseable_scores = [int(row["score"]) for row in valid if not row["parsed"]]
        audit_correct_scores = [int(row["score"]) for row in valid if row["audit_correct"]]
        audit_wrong_scores = [int(row["score"]) for row in valid if not row["audit_correct"]]

        ranks = []
        audit_ranks = []
        oracle_correct = set()
        audit_oracle_correct = set()
        for row in final:
            problem_id = row["problem_id"]
            candidates = [candidate for candidate in evaluated if candidate["problem_id"] == problem_id]
            if is_true(row, "correct") or any(is_true(candidate, "correct") for candidate in candidates):
                oracle_correct.add(problem_id)
            if (parse_for_format_audit(row["answer"]) == int(row["expected"])
                    or any(candidate["audit_correct"] for candidate in candidates)):
                audit_oracle_correct.add(problem_id)
            positive = [int(candidate["score"]) for candidate in candidates
                        if is_true(candidate, "judge_valid") and is_true(candidate, "correct")]
            negative = [int(candidate["score"]) for candidate in candidates
                        if is_true(candidate, "judge_valid") and not is_true(candidate, "correct")]
            if positive and negative:
                # Give ties half credit and weight each problem equally.
                ranks.append(mean(1 if good > bad else .5 if good == bad else 0
                                  for good in positive for bad in negative))
            audit_positive = [int(candidate["score"]) for candidate in candidates
                              if is_true(candidate, "judge_valid") and candidate["audit_correct"]]
            audit_negative = [int(candidate["score"]) for candidate in candidates
                              if is_true(candidate, "judge_valid") and not candidate["audit_correct"]]
            if audit_positive and audit_negative:
                audit_ranks.append(mean(1 if good > bad else .5 if good == bad else 0
                                        for good in audit_positive for bad in audit_negative))

        results.append({
            "model": model, "algorithm": algorithm, "problems": len(final),
            "evaluations": len(evaluated), "valid_judgments": len(valid),
            "candidate_accuracy": mean_or_blank([is_true(row, "correct") for row in evaluated]),
            "valid_correct_candidates": len(correct_scores), "valid_incorrect_candidates": len(incorrect_scores),
            "unparseable_candidates": sum(not row["parsed"] for row in evaluated),
            "valid_parseable_wrong_candidates": len(parseable_wrong),
            "mean_score_correct": mean_or_blank(correct_scores),
            "mean_score_incorrect": mean_or_blank(incorrect_scores),
            "mean_score_parseable_wrong": mean_or_blank(parseable_wrong),
            "mean_score_unparseable": mean_or_blank(unparseable_scores),
            "incorrect_scored_70_or_higher": sum(score >= 70 for score in incorrect_scores),
            "parseable_wrong_scored_70_or_higher": sum(score >= 70 for score in parseable_wrong),
            "ranking_problems": len(ranks), "paired_score_rank_accuracy": mean_or_blank(ranks),
            "audit_valid_correct_candidates": len(audit_correct_scores),
            "audit_valid_incorrect_candidates": len(audit_wrong_scores),
            "audit_mean_score_correct": mean_or_blank(audit_correct_scores),
            "audit_mean_score_incorrect": mean_or_blank(audit_wrong_scores),
            "audit_ranking_problems": len(audit_ranks), "audit_paired_score_rank_accuracy": mean_or_blank(audit_ranks),
            "final_accuracy": mean([is_true(row, "correct") for row in final]),
            "final_unparseable": sum(not row["parsed"] for row in final),
            "correct_candidate_problems": len(oracle_correct),
            "missed_correct_problems": sum(row["problem_id"] in oracle_correct and not is_true(row, "correct")
                                          for row in final),
            "audit_correct_candidate_problems": len(audit_oracle_correct),
            "audit_missed_correct_problems": sum(row["problem_id"] in audit_oracle_correct
                                                 and parse_for_format_audit(row["answer"]) != int(row["expected"])
                                                 for row in final),
            "local_moves": sum(row["action"] == "move" for row in events),
            "scope_reductions": sum(row["action"] == "shrink" for row in events),
            "valleys_recorded": sum(row["action"] == "remember_valley" for row in events),
            "ridge_crossings": sum(row["action"] == "cross_exit" for row in events),
            "restarts": sum(row["action"] == "restart" for row in events),
            "spaces_discovered": sum(row["action"] == "discover" for row in events),
            "discovery_failures": sum(row["action"] == "discovery_failed" for row in events),
            "cache_hits": sum(row["action"] == "cache_hit" for row in events),
        })
    return results


def summarize_coordinate_spaces(model, trace, checkpoints):
    summaries, dimensions = [], []
    for final in checkpoints:
        if final["algorithm"] != "scouts_d_2" or not is_true(final, "final"):
            continue
        problem_id = final["problem_id"]
        events = [row for row in trace if row["algorithm"] == "scouts_d_2" and row["problem_id"] == problem_id]
        discovery = next((row for row in events if row["action"] in ("discover", "discovery_failed")), None)
        accepted = json.loads(discovery["dimensions"]) if discovery and discovery["action"] == "discover" else []
        proposed = None
        if discovery:
            try:
                proposed = len(json.loads(discovery["dimensions_raw"])["dimensions"])
            except (ValueError, KeyError, TypeError):
                pass
        for index, dimension in enumerate(accepted, 1):
            dimensions.append({"model": model, "problem_id": problem_id, "axis": index, **dimension,
                               "values": json.dumps(dimension["values"]),
                               "domain_size": dimension["grid_intervals"] + 1})
        size = math.prod(dimension["grid_intervals"] + 1 for dimension in accepted) if accepted else None
        evaluated = sum(row["action"] == "evaluate" for row in events)
        summaries.append({
            "model": model, "problem_id": problem_id,
            "discovery_status": discovery["action"] if discovery else "not_attempted",
            "proposed_dimensions": proposed, "accepted_dimensions": len(accepted),
            "space_size": size, "evaluated_positions": evaluated,
            "coverage": evaluated / size if size else None,
            "cache_hits": sum(row["action"] == "cache_hit" for row in events),
            "moves": sum(row["action"] == "move" for row in events),
            "step_reductions": sum(row["action"] == "shrink" for row in events),
            "ridge_crossings": sum(row["action"] == "cross_exit" for row in events),
            "restarts": sum(row["action"] == "restart" for row in events),
            "discovery_detail": discovery["detail"] if discovery else "",
            "strict_correct": is_true(final, "correct"),
            "audit_correct": parse_for_format_audit(final["answer"]) == int(final["expected"]),
            "calls": final["calls"], "output_tokens": final["output_tokens"], "seconds": final["seconds"],
        })
    return summaries, dimensions


def plot_comparison(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    rows = read_csv(root / "comparison.csv")
    models = list(dict.fromkeys(row["model"] for row in rows))
    algorithms = list(dict.fromkeys(row["algorithm"] for row in rows))
    lookup = {(row["model"], row["algorithm"]): row for row in rows}
    audit = {(row["model"], row["algorithm"]): float(row["audit_accuracy"])
             for row in read_csv(root / "format_audit.csv")}

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    width = .8 / len(algorithms)
    fields = (("accuracy", "Accuracy (%)", 100), ("mean_output_tokens", "Mean output tokens", 1),
              ("mean_seconds", "Mean wall-clock seconds", 1))
    for axis, (field, label, factor) in zip(axes, fields):
        for index, algorithm in enumerate(algorithms):
            positions = [position + (index - (len(algorithms) - 1) / 2) * width for position in range(len(models))]
            values = [float(lookup[model, algorithm][field]) * factor for model in models]
            color = f"C{index % 10}"
            axis.bar(positions, values, width=width, color=color, label=algorithm, zorder=3)
            if field == "accuracy":
                additions = [100 * audit[model, algorithm] - value for model, value in zip(models, values)]
                axis.bar(positions, additions, width=width, bottom=values, color=color,
                         edgecolor=color, alpha=.45, hatch="///", zorder=3)
        axis.set_xticks(range(len(models)), models)
        axis.set_ylabel(label)
        axis.grid(axis="y", alpha=.25, zorder=0)
        axis.set_ylim(bottom=0)
    axes[0].set_ylim(0, 100)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Patch(facecolor="white", edgecolor="gray", hatch="///"))
    labels.append("Format audit additions")
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), fontsize="small")
    fig.tight_layout(rect=(0, 0, 1, .9))
    fig.savefig(root / "model_comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="A completed single run or multi-model comparison directory")
    parser.add_argument("--plot", action="store_true", help="Save an accuracy and cost chart of a comparison")
    args = parser.parse_args()
    root = args.directory
    directories = [root] if (root / "config.json").exists() else sorted(root.iterdir())
    results = []
    format_results = []
    space_results = []
    dimension_results = []
    for directory in directories:
        config_path = directory / "config.json"
        trace_path = directory / "scout_trace.csv"
        if not config_path.exists() or not trace_path.exists():
            continue
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if "completed_utc" in config:
            checkpoints = read_csv(directory / "checkpoints.csv")
            trace = read_csv(trace_path)
            results.extend(diagnose(config["model"], trace, checkpoints))
            format_results.extend(audit_format(config["model"], checkpoints))
            spaces, dimensions = summarize_coordinate_spaces(config["model"], trace, checkpoints)
            space_results.extend(spaces)
            dimension_results.extend(dimensions)
    if not results:
        parser.error("No completed results with Scout traces found")
    output = root / "scout_diagnostics.csv"
    write_csv(output, results)
    print(f"Saved {len(results)} model/algorithm diagnostic rows in {output}")
    write_csv(root / "format_audit.csv", format_results)
    if space_results:
        write_csv(root / "scout_spaces.csv", space_results)
    if dimension_results:
        write_csv(root / "scout_dimensions.csv", dimension_results)
    if args.plot:
        if not (root / "comparison.csv").exists():
            parser.error("--plot requires a multi-model comparison directory with comparison.csv")
        plot_comparison(root)


if __name__ == "__main__":
    main()
