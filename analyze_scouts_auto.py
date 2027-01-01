"""Independently audit automatic ScoutsD_3 routing and results on a mixed benchmark."""

import argparse
import json
from pathlib import Path
from statistics import mean

from analyze_comprehensive import independent_expected, read_csv, verify_formal_point
from analyze_scouts_logic import audit_run
from benchmark import write_csv


EXPECTED_ROUTES = {"arithmetic": "semantic", "logic": "finite_domain", "optimization": "linear_integer"}
AUTO = "scouts_d_3_auto"


def analyze(folder):
    config = json.loads((folder / "config.json").read_text())
    if "completed_utc" not in config:
        raise ValueError("Benchmark has not completed")
    problems = read_csv(folder / "problems.csv")
    finals = {(row["problem_id"], row["algorithm"]): row for row in read_csv(folder / "checkpoints.csv")
              if row["final"] == "True"}
    events = read_csv(folder / "scout_trace.csv")
    audits = []
    for problem in problems:
        problem_id, family = problem["id"], problem["family"]
        expected = independent_expected(problem)
        if expected != int(problem["expected"]):
            raise ValueError(f"Independent ground truth mismatch for {problem_id}")
        result = finals[problem_id, AUTO]
        trace = [event for event in events if event["problem_id"] == problem_id and event["algorithm"] == AUTO]
        routes = [event for event in trace if event["action"] == "route"]
        selected = routes[0]["direction"]
        logic_result = next((event for event in trace if event["action"] == "logic_result"), None)
        optimization_result = next((event for event in reversed(trace)
                                    if event["scope"] == "formal" and event["action"] == "result"), None)
        formal_verified = None
        fidelity = ""
        if logic_result:
            actual_method = "finite_domain"
            if family == "logic":
                audit = audit_run(problem, result, trace)
                fidelity = audit["formal_model_fidelity"]
                formal_verified = fidelity == "equivalent" and audit["witness_valid"] is True
        elif optimization_result:
            actual_method = "linear_integer"
            if family == "optimization":
                _, _, formal_verified = verify_formal_point(optimization_result, problem)
        elif any(event["action"] in ("formal_fallback", "logic_fallback") for event in trace):
            actual_method = "fallback"
        else:
            actual_method = routes[-1]["direction"]
        audits.append(dict(problem_id=problem_id, family=family, expected=expected,
                           selected_route=selected, expected_route=EXPECTED_ROUTES[family],
                           routing_correct=selected == EXPECTED_ROUTES[family], actual_method=actual_method,
                           formal_verified=formal_verified, logic_model_fidelity=fidelity,
                           correct=result["correct"] == "True", calls=int(result["calls"]),
                           output_tokens=int(result["output_tokens"]),
                           routing_output_tokens=int(routes[0]["output_tokens"]), seconds=float(result["seconds"])))
    write_csv(folder / "routing_audit.csv", audits)

    summary = []
    for family in (*EXPECTED_ROUTES, "all"):
        cohort = [p for p in problems if family == "all" or p["family"] == family]
        if not cohort:
            continue
        for algorithm in config["algorithm_names"]:
            group = [finals[p["id"], algorithm] for p in cohort]
            correct = sum(row["correct"] == "True" for row in group)
            summary.append(dict(family=family, algorithm=algorithm, problems=len(group), correct=correct,
                                accuracy=correct / len(group), mean_calls=mean(int(row["calls"]) for row in group),
                                mean_output_tokens=mean(int(row["output_tokens"]) for row in group),
                                mean_seconds=mean(float(row["seconds"]) for row in group)))
    write_csv(folder / "family_summary.csv", summary)
    for row in summary:
        print(f"{row['family']:13} {row['algorithm']:17} {row['correct']}/{row['problems']} correct "
              f"{row['mean_output_tokens']:.1f} tokens, {row['mean_seconds']:.2f}s")
    print(f"Correct routes: {sum(row['routing_correct'] for row in audits)}/{len(audits)}")
    print(f"Independently verified formal results: {sum(row['formal_verified'] is True for row in audits)}/"
          f"{sum(row['family'] != 'arithmetic' for row in audits)} formal problems")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    analyze(parser.parse_args().folder)
