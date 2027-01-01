"""Reasoning algorithms and instrumented Ollama client."""

import argparse
from dataclasses import dataclass
import json
import random
import re
import sys
import time

import requests

from answer_parsing import tolerant_integer

MODEL = "qwen3:1.7b"
URL = "http://192.168.1.32:11434/api/generate"
ANSWER_FORMAT = "\nFor the final line, write FINAL: <signed integer> with no other text on that line."
JUDGE_FORMAT = {
    "type": "object",
    "properties": {"check": {"type": "string"}, "score": {"type": "integer", "minimum": 0, "maximum": 100}},
    "required": ["check", "score"],
    "additionalProperties": False,
}
JUDGE_NUM_PREDICT = 128


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0


class OllamaClient:
    def __init__(self, url=URL, model=MODEL, timeout=120, num_ctx=4096):
        self.url = url
        self.model = model
        self.timeout = timeout
        self.num_ctx = num_ctx
        self.session = requests.Session()

    def generate(self, prompt, *, temperature, num_predict, seed=None, response_format=None, think=False):
        options = {
            "temperature": temperature,
            "num_predict": num_predict,
            "num_ctx": self.num_ctx,
        }
        if seed is not None:
            options["seed"] = seed
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": think,
            "options": options,
        }
        if response_format is not None:
            payload["format"] = response_format
        response = self.session.post(self.url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        result = response.json()
        if not result.get("done") or "response" not in result:
            raise RuntimeError(f"Incomplete Ollama response: {result.get('error', 'unknown error')}")
        # Ollama reports prompt and output counts for each completed request.
        try:
            return Completion(result["response"].strip(), result["prompt_eval_count"],
                              result["eval_count"], result.get("prompt_eval_cached_count", 0))
        except KeyError as error:
            raise RuntimeError(f"Ollama response is missing token count {error}") from error

    def server_info(self):
        base_url = self.url.removesuffix("/api/generate").rstrip("/")
        version = self.session.get(f"{base_url}/api/version", timeout=self.timeout)
        version.raise_for_status()
        models = self.session.get(f"{base_url}/api/tags", timeout=self.timeout)
        models.raise_for_status()
        for model in models.json()["models"]:
            if self.model in (model.get("name"), model.get("model")):
                return {"ollama_version": version.json()["version"],
                        "model_digest": model["digest"], "model_size_bytes": model.get("size"),
                        "model_details": model.get("details", {})}
        raise ValueError(f"Model {self.model} is not present on the Ollama server")

    def warm_up(self):
        response = self.session.post(self.url, json={"model": self.model, "stream": False,
                                                     "options": {"num_ctx": self.num_ctx}},
                                     timeout=self.timeout)
        response.raise_for_status()
        if not response.json().get("done"):
            raise RuntimeError("Ollama model warm-up did not complete")

    def unload(self):
        # An empty generate request with keep_alive=0 unloads the model and
        # clears its runner's prompt cache. Loading is outside measured runs.
        response = self.session.post(self.url, json={"model": self.model, "stream": False,
                                                     "keep_alive": 0}, timeout=self.timeout)
        response.raise_for_status()
        if not response.json().get("done"):
            raise RuntimeError("Ollama model unload did not complete")

    def reset_and_warm_up(self):
        self.unload()
        self.warm_up()

    def loaded_model_info(self):
        base_url = self.url.removesuffix("/api/generate").rstrip("/")
        response = self.session.get(f"{base_url}/api/ps", timeout=self.timeout)
        response.raise_for_status()
        return next((model for model in response.json()["models"]
                     if self.model in (model.get("name"), model.get("model"))), None)


@dataclass(frozen=True)
class Budget:
    max_calls: int | None = None
    max_output_tokens: int | None = None
    num_predict: int = 512

    def __post_init__(self):
        for value in (self.max_calls, self.max_output_tokens, self.num_predict):
            if value is not None and value < 1:
                raise ValueError("All budget limits must be positive")


@dataclass(frozen=True)
class Usage:
    calls: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    seconds: float


@dataclass(frozen=True)
class Checkpoint:
    generation: int
    answer: str
    usage: Usage
    complete: bool = True


class BudgetExhausted(Exception):
    pass


class RunContext:
    """One independent problem/algorithm run, including scoring calls."""

    def __init__(self, client, budget, *, seed=None, temperature=0.7,
                 answer_format="", verbose=False, trace=None):
        self.client = client
        self.budget = budget
        self.rng = random.Random(seed) if seed is not None else None
        self.temperature = temperature
        self.answer_format = answer_format
        self.verbose = verbose
        self.trace = trace
        self.calls = self.input_tokens = self.output_tokens = self.cached_input_tokens = 0
        self.started = time.perf_counter()

    @property
    def exhausted(self):
        return ((self.budget.max_calls is not None and self.calls >= self.budget.max_calls)
                or (self.budget.max_output_tokens is not None
                    and self.output_tokens >= self.budget.max_output_tokens))

    def ask(self, prompt, *, temperature=None, num_predict=None, response_format=None,
            think=False, whole_budget=False):
        if self.exhausted:
            raise BudgetExhausted
        limit = self.budget.num_predict
        if whole_budget and self.budget.max_output_tokens is not None:
            limit = self.budget.max_output_tokens - self.output_tokens
        if num_predict is not None:
            limit = min(limit, num_predict)
        if self.budget.max_output_tokens is not None:
            limit = min(limit, self.budget.max_output_tokens - self.output_tokens)
        self.calls += 1
        options = {"temperature": self.temperature if temperature is None else temperature,
                   "num_predict": limit, "seed": self.rng.randrange(2**31) if self.rng else None}
        if response_format is not None:
            options["response_format"] = response_format
        if think:
            options["think"] = True
        completion = self.client.generate(prompt, **options)
        self.input_tokens += completion.input_tokens
        self.output_tokens += completion.output_tokens
        self.cached_input_tokens += completion.cached_input_tokens
        if completion.output_tokens > limit:
            raise RuntimeError("Ollama exceeded the requested output-token budget")
        if self.verbose:
            print(f"\nCall {self.calls} ({completion.output_tokens} output tokens)\n{completion.text}")
        return completion.text

    def checkpoint(self, generation, answer, complete=True):
        return Checkpoint(generation, answer, Usage(
            self.calls, self.input_tokens, self.output_tokens, self.cached_input_tokens,
            time.perf_counter() - self.started), complete)


def generate(context, problem):
    return context.ask(f"Propose a solution to this problem:\n{problem}{context.answer_format}")


@dataclass(frozen=True)
class Judgment:
    score: int
    check: str
    valid: bool


def judge(context, problem, solution):
    result = context.ask(f"""Evaluate the following solution for correctness. Solve or check the problem independently, then rate the proposed solution. A wrong final result must receive a low score even if the explanation sounds plausible.

Problem:
{problem}

Proposed solution:
{solution}

Return JSON with a very short independent check and an integer score from 0 to 100. Use 100 for a fully correct answer, 70 for a likely correct answer with uncertainty, up to 40 for partially correct reasoning with an incorrect result, and 0 for a wholly incorrect solution.""",
                         temperature=0.0, num_predict=JUDGE_NUM_PREDICT, response_format=JUDGE_FORMAT)
    try:
        parsed = json.loads(result)
        score, check = parsed["score"], parsed["check"]
        if type(score) is int and 0 <= score <= 100 and isinstance(check, str):
            return Judgment(score, check, True)
    except (ValueError, KeyError, TypeError):
        pass
    return Judgment(0, result, False)


def evaluate(context, problem, solution):
    return judge(context, problem, solution).score


def refine(context, problem, solution):
    return context.ask(f"""Improve the following solution.
Identify possible errors and correct them.

Problem:
{problem}

Previous solution:
{solution}

Return the improved solution.{context.answer_format}""")


def direct(context, problem, *, generations, population):
    return [context.checkpoint(1, generate(context, problem))]


def native_thinking(context, problem, *, generations, population):
    # Native thinking uses one request and may allocate its entire shared
    # output budget to that request. Ollama counts thinking and answer tokens.
    answer = context.ask(f"Propose a solution to this problem:\n{problem}{context.answer_format}",
                         think=True, whole_budget=True)
    return [context.checkpoint(1, answer)]


def sequential(context, problem, *, generations, population):
    answer = generate(context, problem)
    history = [context.checkpoint(1, answer)]
    for generation in range(2, generations + 1):
        if context.exhausted:
            break
        answer = refine(context, problem, answer)
        history.append(context.checkpoint(generation, answer))
    return history


def self_consistency(context, problem, *, generations, population):
    """Independent samples, voting on the extracted integer conclusion."""
    votes = {}
    representatives = {}
    history = []
    first = None
    for generation in range(1, generations + 1):
        if context.exhausted:
            break
        answer = generate(context, problem)
        if first is None:
            first = answer
        key = tolerant_integer(answer)
        if key is not None:
            votes[key] = votes.get(key, 0) + 1
            representatives.setdefault(key, answer)
        winner = representatives[max(votes, key=votes.get)] if votes else first
        history.append(context.checkpoint(generation, winner))
    return history


def beam_search(context, problem, *, generations, population):
    """Bounded solution-level tree search with a shared LLM evaluator."""
    first = generate(context, problem)
    try:
        beam = [(judge(context, problem, first).score, first)]
    except BudgetExhausted:
        return [context.checkpoint(1, first, complete=False)]
    history = [context.checkpoint(1, first)]
    branches = ("Independently verify the proposed solution and correct any errors.",
                "Explore a different solving approach and derive a complete answer.")
    for generation in range(2, generations + 1):
        if context.exhausted:
            break
        candidates = beam.copy()
        complete = True
        try:
            for _, parent in beam:
                for instruction in branches:
                    answer = context.ask(f"""{instruction}
Problem:
{problem}

Parent solution (may contain errors):
{parent}

Return a complete proposed solution with short, checkable evidence.{context.answer_format}""")
                    candidates.append((judge(context, problem, answer).score, answer))
        except BudgetExhausted:
            complete = False
        ranked = sorted(candidates, key=lambda candidate: candidate[0], reverse=True)
        seen = set()
        beam = []
        for score, answer in ranked:
            key = " ".join(answer.casefold().split())
            if key not in seen:
                seen.add(key)
                beam.append((score, answer))
            if len(beam) == population:
                break
        history.append(context.checkpoint(generation, beam[0][1], complete=complete))
        if not complete:
            break
    return history


def evolutionary(context, problem, *, generations, population):
    """Original elitism, LLM evaluation, refinements and fresh candidates."""
    if population < 2:
        raise ValueError("Evolutionary population must be at least 2")
    history = []
    best = None
    for generation in range(1, generations + 1):
        if context.exhausted:
            break
        candidates = [] if best is None else [best]
        scored = []
        try:
            if generation == 1:
                for _ in range(population):
                    candidates.append(generate(context, problem))
            else:
                for _ in range(population - 2):
                    candidates.append(refine(context, problem, best))
                candidates.append(generate(context, problem))
            for candidate in candidates:
                scored.append((evaluate(context, problem, candidate), candidate))
        except BudgetExhausted:
            # Keep the best evaluated candidate, or the incumbent if no scores
            # were obtained. The first generated answer is the initial fallback.
            if scored:
                best = max(scored, key=lambda pair: pair[0])[1]
            elif best is None:
                best = candidates[0]
            history.append(context.checkpoint(generation, best, complete=False))
            break
        best = max(scored, key=lambda pair: pair[0])[1]
        history.append(context.checkpoint(generation, best))
    return history


SCOUT_DIRECTIONS = (
    ("continue", "Continue the current approach and independently recompute its result."),
    ("decompose", "Break the problem into a different set of smaller subproblems and solve them."),
    ("independent", "Derive the answer independently using a different method."),
    ("backward", "Work backward from the proposed conclusion to test and correct it."),
    ("reverse", "Reconsider the current approach's main assumption and reverse it if appropriate."),
    ("representation", "Express the problem in another useful representation and solve it."),
    ("challenge", "Identify the weakest inference and replace it with a verifiable one."),
    ("alternative", "Try a substantially different hypothesis or solving strategy."),
)
SCOUT_GROUPS = ((0,), (4,), (2, 6), (1, 3, 5, 7))
SCOUT_SCOPES = ("Change one major portion of the solution if needed.",
                "Make a focused correction or verify one critical inference.")
RIDGE_RAYS = (0, 4, 2)


@dataclass(frozen=True)
class ScoutCandidate:
    answer: str
    judgment: Judgment

    @property
    def score(self):
        return self.judgment.score

    @property
    def valley(self):
        # A conclusion-level fingerprint lets the controller recognize an old
        # valley even when the solution is phrased differently.
        lines = self.answer.strip().splitlines()
        final = re.fullmatch(r"FINAL:\s*(.+)", lines[-1], re.IGNORECASE) if lines else None
        if final:
            conclusion = final.group(1)
        else:
            conclusion = self.answer
        if re.fullmatch(r"[+-]?[0-9]+", conclusion.strip()):
            return str(int(conclusion))
        return " ".join(conclusion.casefold().split())


class ScoutsSearch:
    """Directional search in solution space with optional ScoutsD escape."""

    def __init__(self, context, problem, escape):
        self.context = context
        self.problem = problem
        self.escape = escape
        self.current = self.best = None
        self.generation = 1
        self.direction = 0
        self.scope = 0
        self.valleys = set()

    def record(self, action, candidate=None, *, phase="local", direction=None):
        if self.context.trace is not None:
            self.context.trace.append({
                "generation": self.generation, "phase": phase, "action": action,
                "direction": SCOUT_DIRECTIONS[direction][0] if direction is not None else "",
                "scope": self.scope, "score": candidate.score if candidate else None,
                "judge_valid": candidate.judgment.valid if candidate else None,
                "check": candidate.judgment.check if candidate else "",
                "current_score": self.current.score if self.current else None,
                "best_score": self.best.score if self.best else None,
                "answer": candidate.answer if candidate else "", "calls": self.context.calls,
                "output_tokens": self.context.output_tokens,
            })

    def score(self, answer, *, phase, direction=None):
        candidate = ScoutCandidate(answer, judge(self.context, self.problem, answer))
        if self.best is None or candidate.score > self.best.score:
            self.best = candidate
        self.record("evaluate", candidate, phase=phase, direction=direction)
        return candidate

    def probe(self, origin, direction, *, phase="local"):
        instruction = SCOUT_DIRECTIONS[direction][1]
        scope = SCOUT_SCOPES[self.scope] if phase == "local" else (
            "Explore a different way of approaching the problem. Develop it even if the previous approach "
            "appears more convincing. Use your new approach to produce a complete candidate solution."
        )
        answer = self.context.ask(f"""Explore one reasoning direction.

Problem:
{self.problem}

Current proposed solution (may contain errors):
{origin.answer}

Direction: {instruction}
Scope: {scope}
Return a complete proposed solution with short, checkable evidence.{self.context.answer_format}""")
        return self.score(answer, phase=phase, direction=direction)

    def local_step(self):
        for group in SCOUT_GROUPS:
            candidates = []
            for offset in group:
                direction = (self.direction + offset) % len(SCOUT_DIRECTIONS)
                candidates.append((self.probe(self.current, direction), direction))
            candidate, direction = max(candidates, key=lambda item: item[0].score)
            if candidate.score > self.current.score:
                self.current, self.direction = candidate, direction
                self.record("move", candidate, direction=direction)
                return True
        if self.scope + 1 < len(SCOUT_SCOPES):
            self.scope += 1
            self.record("shrink", self.current)
            return True
        return False

    def escape_valley(self):
        repeated = self.current.valley in self.valleys
        self.valleys.add(self.current.valley)
        self.record("remember_valley", self.current, phase="escape")
        self.scope = 0
        ridge_paths = []
        if not repeated:
            for offset in RIDGE_RAYS:
                direction = (self.direction + offset) % len(SCOUT_DIRECTIONS)
                crest = self.probe(self.current, direction, phase="ridge")
                if crest.score >= self.current.score:
                    continue
                far_side = self.probe(crest, direction, phase="ridge")
                if far_side.score > crest.score and far_side.valley not in self.valleys:
                    ridge_paths.append((self.current.score - crest.score, crest, far_side, direction))
        if ridge_paths:
            _, crest, far_side, direction = min(ridge_paths, key=lambda path: path[0])
            # The scout already evaluated both candidates. Move through the
            # lower-scored crest, then to its far side, without another LLM call.
            self.current = crest
            self.record("cross_crest", crest, phase="escape", direction=direction)
            self.current, self.direction = far_side, direction
            self.record("cross_exit", far_side, phase="escape", direction=direction)
        else:
            # A fresh solution sees only the problem, just as on initialization.
            self.current = self.score(generate(self.context, self.problem), phase="restart")
            self.direction = 0
            self.record("restart", self.current, phase="restart")

    def run(self, generations):
        initial = generate(self.context, self.problem)
        try:
            self.current = self.score(initial, phase="initial")
        except BudgetExhausted:
            return [self.context.checkpoint(1, initial, complete=False)]
        history = [self.context.checkpoint(1, self.best.answer)]
        for self.generation in range(2, generations + 1):
            if self.context.exhausted:
                break
            try:
                active = self.local_step()
                if not active and self.escape:
                    self.escape_valley()
                    active = True
            except BudgetExhausted:
                history.append(self.context.checkpoint(self.generation, self.best.answer, complete=False))
                break
            history.append(self.context.checkpoint(self.generation, self.best.answer))
            if not active:
                break
        return history


def scouts_local(context, problem, *, generations, population):
    return ScoutsSearch(context, problem, escape=False).run(generations)


def scouts_d(context, problem, *, generations, population):
    return ScoutsSearch(context, problem, escape=True).run(generations)


def scouts_d_2(context, problem, *, generations, population):
    from scouts_d_2 import ScoutsD_2

    return ScoutsD_2(context, problem, judge=judge, generate=generate).run(generations)


def scouts_d_3(context, problem, *, generations, population):
    from scouts_d_3 import ScoutsD_3

    return ScoutsD_3(context, problem, fallback=scouts_d_2).run(generations, population)


def scouts_d_3_logic(context, problem, *, generations, population):
    from scouts_d_3_logic import ScoutsD_3_Logic

    return ScoutsD_3_Logic(context, problem, fallback=scouts_d_3,
                          semantic_fallback=scouts_d_2).run(generations, population)


def scouts_d_3_auto(context, problem, *, generations, population):
    from scouts_d_3_auto import run_auto

    return run_auto(context, problem, generations=generations, population=population,
                    optimization=scouts_d_3, logic=scouts_d_3_logic,
                    semantic=scouts_d_2, direct=direct)


ALGORITHMS = {"direct": direct, "sequential": sequential, "evolutionary": evolutionary,
              "scouts_local": scouts_local, "scouts_d": scouts_d, "scouts_d_2": scouts_d_2, "scouts_d_3": scouts_d_3,
              "scouts_d_3_logic": scouts_d_3_logic, "scouts_d_3_auto": scouts_d_3_auto,
              "native_thinking": native_thinking, "self_consistency": self_consistency, "beam_search": beam_search}


def run_algorithm(name, client, problem, *, budget, generations, population,
                  seed=None, temperature=0.7, answer_format="", verbose=False, trace=None):
    if generations < 1:
        raise ValueError("Generations must be positive")
    context = RunContext(client, budget, seed=seed, temperature=temperature,
                         answer_format=answer_format, verbose=verbose, trace=trace)
    return ALGORITHMS[name](context, problem, generations=generations, population=population)


def ask(prompt, temperature=0.7):
    return OllamaClient().generate(prompt, temperature=temperature, num_predict=512).text


def reason(problem, population=4, generations=5, *, verbose=False, client=None):
    history = run_algorithm("evolutionary", client or OllamaClient(), problem,
                            budget=Budget(), population=population, generations=generations,
                            verbose=verbose)
    return history[-1].answer


def read_problem(stream):
    """Read a complete pasted problem, preserving paragraph breaks."""
    if stream.isatty():
        print("Paste your problem below. Finish with /done on its own line, or press Ctrl+D.", flush=True)
    lines = []
    for line in stream:
        if line.strip() == "/done":
            break
        lines.append(line)
    return "".join(lines).rstrip("\r\n")


def main():
    parser = argparse.ArgumentParser(description="Interactive Ollama reasoning")
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="evolutionary")
    parser.add_argument("--population", type=int, default=4)
    parser.add_argument("--generations", type=int, default=5)
    parser.add_argument("--url", default=URL)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if args.population < 2 or args.generations < 1:
        parser.error("Population must be at least 2 and generations must be positive")
    problem = read_problem(sys.stdin)
    if not problem.strip():
        parser.error("Problem text is empty")
    history = run_algorithm(args.algorithm, OllamaClient(args.url, args.model), problem,
                            budget=Budget(), population=args.population, generations=args.generations,
                            seed=args.seed, verbose=args.verbose)
    print("\n===== FINAL ANSWER =====")
    print(history[-1].answer)


if __name__ == "__main__":
    main()
