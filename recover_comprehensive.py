"""Resume incomplete comprehensive cohorts at the individual completed-run boundary."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import requests

from benchmark import GENERATORS, LivePlot, Result, summarize, write_csv
from benchmark_comprehensive import cohort_complete, protocol, read_csv, run_suite
from reasoning import Budget, Completion, OllamaClient, run_algorithm


TRACE_FIELDS = ("position", "origin_position", "step_sizes", "distance", "dimensions", "dimensions_raw",
                "detail", "formulation", "validation", "feasible", "objective_value", "constraint_values",
                "point_evaluations")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_result(row):
    return Result(row["problem_id"], row["algorithm"], int(row["generation"]), row["generation_complete"] == "True",
                  row["final"] == "True", int(row["execution_order"]), int(row["llm_seed"]), int(row["expected"]),
                  int(row["parsed"]) if row["parsed"] else None, row["correct"] == "True", row["answer"],
                  int(row["calls"]), int(row["input_tokens"]), int(row["output_tokens"]),
                  int(row["cached_input_tokens"]), float(row["seconds"]))


def retryable(error):
    if isinstance(error, requests.HTTPError) and error.response is not None:
        return error.response.status_code >= 500 or error.response.status_code in (408, 429)
    return isinstance(error, (requests.ConnectionError, requests.Timeout))


class RecoveryClient(OllamaClient):
    """Record deterministic inference aborts as invalid responses on recovered runs."""

    repeat_aborts = None

    def generate(self, prompt, **options):
        try:
            return super().generate(prompt, **options)
        except requests.HTTPError as error:
            response = error.response
            if self.repeat_aborts is None or response is None or response.status_code != 500:
                raise
            try:
                message = response.json().get("error", "")
            except ValueError:
                raise error
            if message != "prediction aborted, token repeat limit reached":
                raise
            # Ollama did not report token counts for the failed request. Count
            # the request and conservatively reserve its entire output quota.
            # The empty reply follows the ordinary invalid-judgment behavior.
            limit = options["num_predict"]
            self.repeat_aborts.append({"at": utc_now(), "error": message, "seed": options.get("seed"),
                                       "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                       "input_tokens_reported": None, "output_tokens_reported": None,
                                       "output_tokens_charged": limit})
            print(f"Ollama repeat-limit abort; recording an invalid response and reserving {limit} output tokens", flush=True)
            return Completion("", 0, limit)


def execute_run(client, config, problem, algorithm, seed, budget, recovery):
    for attempt in range(3):
        trace = []
        client.repeat_aborts = []
        completed = False
        try:
            client.reset_and_warm_up()
            history = run_algorithm(algorithm, client, problem["question"], budget=budget,
                                    generations=config["generations"], population=config["population"],
                                    seed=seed, temperature=config["temperature"],
                                    answer_format=config["answer_format"], trace=trace)
            completed = True
            return history, trace
        except requests.RequestException as error:
            recovery["failed_attempts"].append({"at": utc_now(), "problem_id": problem["id"],
                                                "algorithm": algorithm, "error": str(error)})
            if not retryable(error) or attempt == 2:
                raise
            print(f"Transient Ollama error on {problem['id']}/{algorithm}; retrying the complete run", flush=True)
            time.sleep(2 ** (attempt + 1))
        finally:
            recovery.setdefault("repeat_limit_aborts", []).extend(
                {"problem_id": problem["id"], "algorithm": algorithm, "attempt_completed": completed, **event}
                for event in client.repeat_aborts)
            client.repeat_aborts = None


def recover_cohort(folder, client, plan, *, plots=True):
    config_path = folder / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    for name, digest in config["source_sha256"].items():
        if plan["source_sha256"].get(name) != digest:
            raise ValueError(f"Source mismatch in {folder.name}: {name}")
    generator = GENERATORS[config["generator"]]
    problems = read_csv(folder / "problems.csv")
    expected_problems = generator.generate(config["problems"], config["seed"])
    if [tuple(row[k] for k in ("id", "question", "expected")) for row in problems] != [
            (p.id, p.question, str(p.expected)) for p in expected_problems]:
        raise ValueError(f"Problem mismatch in {folder.name}")
    algorithms = config["algorithm_names"]
    budget = Budget(config["max_calls"], config["max_output_tokens"], config["num_predict"])
    runs = {}
    for row in read_csv(folder / "checkpoints.csv"):
        result = read_result(row)
        runs.setdefault((result.algorithm, result.problem_id), []).append(result)
    for history in runs.values():
        if [row.generation for row in history] != list(range(1, len(history) + 1)):
            raise ValueError("Stored checkpoint sequence is inconsistent")
        if [row.final for row in history] != [False] * (len(history) - 1) + [True]:
            raise ValueError("Checkpoint rows do not end at a completed algorithm run")
    trace_path = folder / "scout_trace.csv"
    stored_trace = read_csv(trace_path) if trace_path.exists() else []
    # The trace precedes the checkpoint commit. Discard only orphan events
    # belonging to an attempt that did not have a final checkpoint saved.
    events = [row for row in stored_trace if (row["algorithm"], row["problem_id"]) in runs]
    recovery = config.setdefault("recovery", {"first_resumed_utc": utc_now(), "preserved_runs": len(runs),
                                            "failed_attempts": [], "completed_runs": 0,
                                            "helper_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    versions = recovery.setdefault("helper_sha256_versions", [recovery["helper_sha256"]])
    current_version = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if current_version not in versions:
        versions.append(current_version)
    print(f"Recovering {folder.name}: preserving {len(runs)} of {len(problems) * len(algorithms)} runs", flush=True)
    plot = LivePlot(len(problems), headless=True, show_final=False) if plots else None
    for index, problem in enumerate(problems, 1):
        for order, algorithm in enumerate(problem["algorithm_order"].split(), 1):
            key = algorithm, problem["id"]
            if key in runs:
                continue
            seed = int(problem["llm_seed"])
            expected = int(problem["expected"])
            try:
                history, trace = execute_run(client, config, problem, algorithm, seed, budget, recovery)
            finally:
                config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            results = []
            for checkpoint in history:
                parsed = generator.parse_answer(checkpoint.answer)
                results.append(Result(problem["id"], algorithm, checkpoint.generation, checkpoint.complete,
                                      checkpoint is history[-1], order, seed, expected, parsed, parsed == expected,
                                      checkpoint.answer, **asdict(checkpoint.usage)))
            for event in trace:
                parsed = generator.parse_answer(event["answer"])
                coordinates = {field: event.get(field, "") for field in TRACE_FIELDS}
                events.append({"problem_id": problem["id"], "algorithm": algorithm, **event, **coordinates,
                               "expected": expected, "parsed": parsed, "correct": parsed == expected})
            runs[key] = results
            # Commit the trace ahead of the checkpoint; the latter marks the run complete.
            if events:
                write_csv(trace_path, events)
            write_csv(folder / "checkpoints.csv", [asdict(row) for checkpoints in runs.values() for row in checkpoints])
            summary = summarize(runs, algorithms)
            write_csv(folder / "summary.csv", summary)
            if plot is not None:
                plot.update(summary, algorithms)
            recovery["completed_runs"] += 1
            config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            final = results[-1]
            print(f"[{index}/{len(problems)}] {algorithm:<18} {'correct' if final.correct else 'wrong':<7} "
                  f"calls={final.calls:<3} tokens={final.output_tokens:<5} time={final.seconds:.2f}s", flush=True)
    if not cohort_complete(folder, len(problems) * len(algorithms)):
        if len(runs) != len(problems) * len(algorithms):
            raise ValueError("Recovered cohort is still incomplete")
        if plot is not None:
            plot.update(summarize(runs, algorithms), algorithms)
            plot.finish(folder / "accuracy.png")
        config["completed_utc"] = utc_now()
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(f"Finished recovering {folder.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()
    root = args.directory
    saved = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    client = RecoveryClient(saved["url"], saved["model"], timeout=120, num_ctx=saved["num_ctx"])
    smoke = saved["seeds"] == [999]
    plan = protocol(smoke)
    plan.update(model=client.model, url=client.url, **client.server_info())
    if saved != plan:
        raise ValueError("Experiment source or model changed since the original run")
    for attempt in range(3):
        try:
            for tier in plan["budgets"]:
                for family in plan["families"]:
                    for seed in plan["seeds"]:
                        folder = root / f"{tier}-{family}-{seed}"
                        if (folder / "checkpoints.csv").exists() and not cohort_complete(
                                folder, plan["problems_per_family_seed"] * len(plan["methods"])):
                            recover_cohort(folder, client, plan, plots=not args.no_plot)
            run_suite(root, client, smoke=smoke, resume=True, plots=not args.no_plot)
            return
        except requests.RequestException as error:
            if not retryable(error) or attempt == 2:
                raise
            print(f"Server interrupted the suite: {error}. Resuming committed runs after a short pause.", flush=True)
            time.sleep(5)


if __name__ == "__main__":
    main()
