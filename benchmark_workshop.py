"""Reproducible ScoutsD_3 workshop test with an independent exhaustive answer."""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path

from reasoning import MODEL, URL, Budget, OllamaClient, run_algorithm


PROBLEM = """A workshop produces chairs and tables.

Each chair requires 2 hours of cutting and 1 hour of assembly.
Each table requires 3 hours of cutting and 3 hours of assembly.

The workshop has 18 cutting hours and 12 assembly hours available.

Each chair generates €30 profit and each table generates €55 profit.

How many chairs and tables should be produced to maximize profit?
Only whole units can be produced."""


def independent_optimum():
    feasible = [(30 * chairs + 55 * tables, chairs, tables)
                for chairs in range(10) for tables in range(5)
                if 2 * chairs + 3 * tables <= 18 and chairs + 3 * tables <= 12]
    profit, chairs, tables = max(feasible)
    return {"chairs": chairs, "tables": tables, "profit": profit, "feasible_positions": len(feasible)}


def workshop_assignment(position):
    values = json.loads(position)
    chairs = [value for name, value in values.items() if "chair" in name.casefold()]
    tables = [value for name, value in values.items() if "table" in name.casefold()]
    if len(values) != 2 or len(chairs) != 1 or len(tables) != 1:
        return None
    if type(chairs[0]) is not int or type(tables[0]) is not int:
        return None
    return chairs[0], tables[0]


def verify_selection(event, expected):
    if not event or not event.get("position"):
        return {"correct": False, "reason": "No formal result returned"}
    assignment = workshop_assignment(event["position"])
    if assignment is None:
        return {"correct": False, "reason": "Could not map both decisions to chairs and tables"}
    chairs, tables = assignment
    cutting, assembly = 2 * chairs + 3 * tables, chairs + 3 * tables
    profit = 30 * chairs + 55 * tables
    feasible = min(chairs, tables) >= 0 and cutting <= 18 and assembly <= 12
    objective_matches = Fraction(event["objective_value"]) == profit
    return {"chairs": chairs, "tables": tables, "profit": profit, "cutting_hours": cutting,
            "assembly_hours": assembly, "feasible": feasible, "objective_matches": objective_matches,
            "correct": feasible and objective_matches and profit == expected["profit"]}


def analyze(trace, expected):
    result = next((event for event in reversed(trace) if event["action"] == "result"), None)
    selection = verify_selection(result, expected)
    evaluations = [event for event in trace if event["action"] == "evaluate" and event["scope"] == "formal"]
    first_optimum = next((event for event in evaluations if verify_selection(event, expected)["correct"]), None)
    return {"expected": expected, "selection": selection,
            "point_evaluations": len(evaluations),
            "feasible_evaluations": sum(event["feasible"] is True for event in evaluations),
            "first_optimal_evaluation": first_optimum["point_evaluations"] if first_optimum else None,
            "first_optimal_generation": first_optimum["generation"] if first_optimum else None,
            "cache_hits": sum(event["action"] == "cache_hit" and event["scope"] == "formal" for event in trace),
            "ridge_crossings": sum(event["action"] == "cross_exit" and event["scope"] == "formal" for event in trace),
            "restarts": sum(event["action"] == "restart" and event["scope"] == "formal" for event in trace)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--url", default=URL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--max-calls", type=int, default=48)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--num-predict", type=int, default=512)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results") /
                        datetime.now(timezone.utc).strftime("scouts_d_3_workshop_%Y%m%dT%H%M%SZ"))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    budget = Budget(args.max_calls, args.max_output_tokens, args.num_predict)
    if args.generations < 1:
        parser.error("Generations must be positive")
    client = OllamaClient(args.url, args.model)
    config = {**vars(args), "output": str(args.output), **client.server_info(), "think": False,
              "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                for name in ("reasoning.py", "scouts_d_2.py", "scouts_d_3.py", "benchmark_workshop.py")}}
    args.output.mkdir(parents=True, exist_ok=False)
    client.reset_and_warm_up()
    config["loaded_model"] = client.loaded_model_info()
    trace = []
    expected = independent_optimum()
    print(f"Independent optimum: {expected}", flush=True)
    history = run_algorithm("scouts_d_3", client, PROBLEM, budget=budget, generations=args.generations,
                            population=4, seed=args.seed, verbose=args.verbose, trace=trace)
    report = analyze(trace, expected)
    report["usage"] = asdict(history[-1].usage)
    result = {"config": config, "problem": PROBLEM, "report": report,
              "history": [asdict(checkpoint) for checkpoint in history], "trace": trace}
    (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if trace:
        fields = list(dict.fromkeys(key for event in trace for key in event))
        with (args.output / "trace.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(trace)
    print("\n===== FINAL ANSWER =====")
    print(history[-1].answer)
    print("\nIndependent verification")
    print(json.dumps(report, indent=2))
    print(f"\nSaved results in {args.output.resolve()}")
    return 0 if report["selection"]["correct"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
