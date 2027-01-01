"""Run the predeclared nine-system, two-budget Qwen3:1.7B comparison."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from benchmark import LivePlot, parse_args, run_benchmark, write_csv
from reasoning import MODEL, URL, OllamaClient


METHODS = ("direct", "native_thinking", "sequential", "self_consistency", "beam_search",
           "evolutionary", "scouts_d", "scouts_d_2", "scouts_d_3")
FAMILIES = ("challenge_arithmetic", "challenge_logic", "challenge_optimization")
SEEDS = (101, 102)
BUDGETS = {"small": (16, 1024), "large": (48, 4096)}
SOURCE_FILES = ("benchmark_comprehensive.py", "benchmark.py", "reasoning.py", "scouts_d_2.py", "scouts_d_3.py", "scouts_d_3_logic.py",
                "scouts_d_3_auto.py", "challenge_problems.py", "answer_parsing.py", "analyze_comprehensive.py")


def protocol(smoke=False):
    return {
        "methods": list(METHODS), "families": list(FAMILIES),
        "seeds": [999] if smoke else list(SEEDS), "problems_per_family_seed": 1 if smoke else 10,
        "budgets": {name: {"max_calls": calls, "max_output_tokens": tokens}
                    for name, (calls, tokens) in BUDGETS.items() if not smoke or name == "small"},
        "generations": 48, "population": 3, "num_predict": 512, "num_ctx": 8192, "temperature": .7,
        "primary_grader": "tolerant_integer", "secondary_grader": "strict_integer",
        "native_thinking_whole_budget": True, "formal_point_cap": 512,
        "bootstrap_resamples": 5000, "bootstrap_seed": 20261229,
        "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in SOURCE_FILES},
    }


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def cohort_complete(folder, expected_count):
    config = folder / "config.json"
    checkpoints = folder / "checkpoints.csv"
    if not config.exists() or not checkpoints.exists():
        return False
    metadata = json.loads(config.read_text(encoding="utf-8"))
    if "completed_utc" not in metadata:
        return False
    finals = [row for row in read_csv(checkpoints) if row["final"] == "True"]
    return len(finals) == expected_count and len({(row["problem_id"], row["algorithm"]) for row in finals}) == expected_count


def run_suite(output, client, *, smoke=False, resume=False, plots=True):
    plan = protocol(smoke)
    plan.update(model=client.model, url=client.url, **client.server_info())
    manifest_path = output / "protocol.json"
    if output.exists():
        if not resume or json.loads(manifest_path.read_text(encoding="utf-8")) != plan:
            raise ValueError("Output exists. Resume requires the original matching experiment protocol.")
    else:
        output.mkdir(parents=True)
        manifest_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    comparison = []
    count = plan["problems_per_family_seed"]
    for tier, budget in plan["budgets"].items():
        for family in plan["families"]:
            for seed in plan["seeds"]:
                folder = output / f"{tier}-{family}-{seed}"
                if cohort_complete(folder, count * len(METHODS)):
                    print(f"Using completed cohort {folder.name}", flush=True)
                    summary = read_csv(folder / "summary.csv")
                else:
                    if folder.exists():
                        archive = output / "interrupted"
                        archive.mkdir(exist_ok=True)
                        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
                        folder.rename(archive / f"{folder.name}-{stamp}")
                    args = parse_args(["--model", client.model, "--url", client.url, "--generator", family,
                                       "--seed", str(seed), "--problems", str(count), "--algorithms", *METHODS,
                                       "--max-calls", str(budget["max_calls"]),
                                       "--max-output-tokens", str(budget["max_output_tokens"]),
                                       "--generations", str(plan["generations"]), "--population", str(plan["population"]),
                                       "--num-predict", str(plan["num_predict"]), "--num-ctx", str(plan["num_ctx"]),
                                       "--temperature", str(plan["temperature"]), "--headless", "--output", str(folder)])
                    print(f"\n=== {tier} | {family} | seed {seed} ===", flush=True)
                    plot = LivePlot(count, headless=True, show_final=False) if plots else None
                    summary = run_benchmark(args, client, plot)
                comparison.extend({"tier": tier, "family": family, "seed": seed, **row}
                                  for row in summary if row["kind"] == "final")
                write_csv(output / "cohort_comparison.csv", comparison)
                print(f"Completed {len(comparison) // len(METHODS)} of "
                      f"{len(plan['budgets']) * len(plan['families']) * len(plan['seeds'])} cohorts", flush=True)
    client.unload()
    print(f"All cohorts completed. Results: {output.resolve()}", flush=True)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("benchmark_results") /
                        datetime.now(timezone.utc).strftime("comprehensive_%Y%m%dT%H%M%SZ"))
    parser.add_argument("--url", default=URL)
    parser.add_argument("--smoke", action="store_true", help="Separate seed, one problem per family and small budget")
    parser.add_argument("--resume", action="store_true", help="Skip completed matching cohorts; archive partial cohorts")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    plan = protocol(args.smoke)
    client = OllamaClient(args.url, MODEL, timeout=120, num_ctx=plan["num_ctx"])
    run_suite(args.output, client, smoke=args.smoke, resume=args.resume, plots=not args.no_plot)


if __name__ == "__main__":
    main()
