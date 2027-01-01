"""ScoutsD_2: search a model-discovered mixed-variable reasoning space."""

from dataclasses import dataclass
import itertools
import json
import math
import random
from typing import Any


# A bounded grid gives continuous axes a reproducible minimum resolution.
CONTINUOUS_INTERVALS = 16
INITIAL_STEP = 0.25
VALLEY_RADIUS = 0.10
RIDGE_RAYS = 3
DIAGONAL_LIMIT = 2
DISCOVERY_TOKENS = 256

DIMENSION_FORMAT = {
    "type": "object",
    "properties": {
        "dimensions": {
            "type": "array", "minItems": 1, "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "meaning": {"type": "string"},
                    "kind": {"enum": ["continuous", "discrete", "ordinal", "categorical"]},
                    "values": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 5},
                    "initial": {"type": "string"},
                    "weight": {"type": "integer", "minimum": 1, "maximum": 3},
                },
                "required": ["name", "meaning", "kind", "values", "initial", "weight"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["dimensions"], "additionalProperties": False,
}


@dataclass(frozen=True)
class Dimension:
    name: str
    meaning: str
    kind: str
    values: tuple[str, ...]
    weight: int
    initial: int
    max_index: int
    lower: float | int | None = None
    upper: float | int | None = None

    @classmethod
    def from_spec(cls, spec):
        name, meaning, kind, options, initial, weight = (spec[key] for key in
                                                       ("name", "meaning", "kind", "values", "initial", "weight"))
        if not isinstance(name, str) or not name.strip() or len(name) > 80:
            raise ValueError("Invalid dimension name")
        if name.strip().casefold() in {"continuous", "discrete", "ordinal", "categorical", "axis", "dimension"}:
            raise ValueError("Dimension name must identify a controllable solver choice")
        if not isinstance(meaning, str) or not meaning.strip() or len(meaning) > 160:
            raise ValueError("Dimension requires a short explanation of what its value controls")
        if type(weight) is not int or not 1 <= weight <= 3:
            raise ValueError("Invalid dimension weight")
        if not isinstance(options, list) or not 2 <= len(options) <= 5:
            raise ValueError("A dimension requires 2–5 values")
        if not all(isinstance(value, str) and value.strip() and len(value) <= 100 for value in options):
            raise ValueError("Invalid dimension values")
        if not isinstance(initial, str):
            raise ValueError("Initial value must be a string")
        values = tuple(value.strip() for value in options)
        initial = initial.strip()
        if kind in ("categorical", "ordinal"):
            if len({value.casefold() for value in values}) != len(values) or initial not in values:
                raise ValueError("Duplicate values or invalid initial choice")
            return cls(name.strip(), meaning.strip(), kind, values, weight, values.index(initial), len(values) - 1)
        if kind not in ("continuous", "discrete") or len(values) != 2:
            raise ValueError("Numeric dimensions require two bounds")
        convert = float if kind == "continuous" else int
        lower, upper = map(convert, values)
        start = convert(initial)
        if not all(math.isfinite(value) for value in (lower, upper, start)) or not lower < upper or not lower <= start <= upper:
            raise ValueError("Initial value or bounds outside dimension")
        width = upper - lower
        if not math.isfinite(width) or kind == "discrete" and width > 1_000_000:
            raise ValueError("Unsupported numeric range")
        max_index = CONTINUOUS_INTERVALS if kind == "continuous" else width
        index = round((start - lower) / width * max_index)
        dimension = cls(name.strip(), meaning.strip(), kind, values, weight, index, max_index, lower, upper)
        if kind == "continuous" and len({dimension.value(i) for i in range(max_index + 1)}) != max_index + 1:
            raise ValueError("Continuous range is too narrow to resolve the grid")
        return dimension

    def value(self, index):
        if self.kind in ("categorical", "ordinal"):
            return self.values[index]
        if self.kind == "discrete":
            return self.lower + index
        if index == self.max_index:
            return self.upper
        return self.lower + (self.upper - self.lower) * (index / self.max_index)

    def distance(self, first, second):
        if self.kind == "categorical":
            return float(first != second)
        return abs(first - second) / self.max_index

    def initial_step(self):
        if self.kind == "categorical":
            return 1
        return max(1, math.ceil(INITIAL_STEP * self.max_index))

    def neighbors(self, index, step):
        if self.kind == "categorical":
            return [other for other in range(self.max_index + 1) if other != index]
        return [other for other in (min(self.max_index, index + step), max(0, index - step)) if other != index]

    def normalized_step(self, stride):
        return 1.0 if self.kind == "categorical" else stride / self.max_index

    def definition(self):
        return {"name": self.name, "meaning": self.meaning, "kind": self.kind, "values": list(self.values),
                "initial": self.value(self.initial), "weight": self.weight, "grid_intervals": self.max_index}


@dataclass(frozen=True)
class Move:
    position: tuple[int, ...]
    axes: tuple[int, ...]
    signs: tuple[int, ...]


@dataclass(frozen=True)
class Landscape:
    dimensions: tuple[Dimension, ...]

    @classmethod
    def from_json(cls, response, rejected=None):
        specs = json.loads(response)["dimensions"]
        if not isinstance(specs, list) or not 1 <= len(specs) <= 4:
            raise ValueError("Expected 1–4 dimensions")
        dimensions = []
        names = set()
        for spec in specs:
            try:
                dimension = Dimension.from_spec(spec)
                name = dimension.name.casefold()
                if name in names:
                    raise ValueError("Dimension names must be distinct")
            except (ValueError, KeyError, TypeError, OverflowError) as error:
                if rejected is None:
                    raise ValueError(str(error)) from error
                rejected.append(f"{error}: {json.dumps(spec)}")
                continue
            names.add(name)
            dimensions.append(dimension)
        if not dimensions:
            raise ValueError("No valid dimensions discovered")
        return cls(tuple(dimensions))

    @property
    def initial(self):
        return tuple(dimension.initial for dimension in self.dimensions)

    @property
    def initial_steps(self):
        return tuple(dimension.initial_step() for dimension in self.dimensions)

    def describe(self, position):
        return {dimension.name: dimension.value(index) for dimension, index in zip(self.dimensions, position)}

    def describe_steps(self, steps):
        return {dimension.name: dimension.normalized_step(step)
                for dimension, step in zip(self.dimensions, steps)}

    def distance(self, first, second):
        return (sum(dimension.weight * dimension.distance(a, b)
                    for dimension, a, b in zip(self.dimensions, first, second))
                / sum(dimension.weight for dimension in self.dimensions))

    def axial_moves(self, position, steps, preferred=None):
        moves = []
        for axis, dimension in enumerate(self.dimensions):
            for index in dimension.neighbors(position[axis], steps[axis]):
                target = list(position)
                target[axis] = index
                sign = 0 if dimension.kind == "categorical" else (1 if index > position[axis] else -1)
                moves.append(Move(tuple(target), (axis,), (sign,)))
        if preferred is not None:
            # Preserve the last successful axis and direction, then consider
            # its other neighbors and the remaining dimensions.
            moves.sort(key=lambda move: (
                0 if (move.axes[0], move.signs[0]) == preferred else 1 if move.axes[0] == preferred[0] else 2,
                -self.dimensions[move.axes[0]].weight, move.axes[0]))
        else:
            moves.sort(key=lambda move: -self.dimensions[move.axes[0]].weight)
        return moves

    def diagonal_moves(self, axial):
        for first, second in itertools.combinations(axial, 2):
            a, b = first.axes[0], second.axes[0]
            if a == b:
                continue
            target = list(first.position)
            target[b] = second.position[b]
            yield Move(tuple(target), (a, b), (first.signs[0], second.signs[0]))

    def move_label(self, origin, move):
        return "; ".join(f"{self.dimensions[axis].name}: {self.dimensions[axis].value(origin[axis])} -> "
                         f"{self.dimensions[axis].value(move.position[axis])}" for axis in move.axes)

    def positions_for_restart(self, rng):
        radices = [dimension.max_index + 1 for dimension in self.dimensions]
        size = math.prod(radices)
        if size <= 512:
            indices = range(size)
        else:
            indices = sorted({rng.randrange(size) for _ in range(128)})

        for index in indices:
            position = []
            for radix in radices:
                index, coordinate = divmod(index, radix)
                position.append(coordinate)
            yield tuple(position)


@dataclass(frozen=True)
class Candidate:
    position: tuple[int, ...]
    answer: str
    judgment: Any

    @property
    def score(self):
        return self.judgment.score


class ScoutsD_2:
    def __init__(self, context, problem, *, judge, generate):
        self.context, self.problem = context, problem
        self.judge, self.generate = judge, generate
        self.landscape = None
        self.current = self.best = None
        self.generation = 1
        self.steps = ()
        self.preferred = None
        self.visited = {}
        self.valleys = []
        self.rng = random.Random()
        if context.rng is not None:
            self.rng.setstate(context.rng.getstate())

    def record(self, action, candidate=None, *, phase="local", origin=None, move=None, position=None,
               definition="", raw_definition="", answer="", check=""):
        if self.context.trace is None:
            return
        if candidate is not None:
            position = candidate.position
        elif move is not None:
            position = move.position
        self.context.trace.append({
            "generation": self.generation, "phase": phase, "action": action,
            "direction": self.landscape.move_label(origin, move) if origin is not None and move is not None else "",
            "scope": "coordinate", "score": candidate.score if candidate else None,
            "judge_valid": candidate.judgment.valid if candidate else None,
            "check": candidate.judgment.check if candidate else "", "detail": check,
            "current_score": self.current.score if self.current else None,
            "best_score": self.best.score if self.best else None,
            "answer": candidate.answer if candidate else answer, "calls": self.context.calls,
            "output_tokens": self.context.output_tokens,
            "position": json.dumps(self.landscape.describe(position)) if position is not None else "",
            "origin_position": json.dumps(self.landscape.describe(origin)) if origin is not None else "",
            "step_sizes": json.dumps(self.landscape.describe_steps(self.steps)) if self.landscape else "",
            "distance": self.landscape.distance(origin, position) if origin is not None and position is not None else None,
            "dimensions": definition,
            "dimensions_raw": raw_definition,
        })

    def discover(self):
        cap = DISCOVERY_TOKENS
        if self.context.budget.max_output_tokens is not None:
            remaining = self.context.budget.max_output_tokens - self.context.output_tokens
            cap = min(cap, remaining - min(64, max(1, remaining // 2)))
        response = self.context.ask(f"""Identify the controllable reasoning dimensions for this question:
{self.problem}

Choose 1–3 independently adjustable solver choices specific to this question. All values must be valid methods for the SAME question and preserve given facts, mathematical rules and exact-answer requirements. Use only text reasoning.
Each axis has a short meaningful name (e.g. "verification depth"), meaning (what varying its value controls), kind, values, initial, weight (1–3 importance). Never use a kind name as the dimension name. Categorical: unrelated methods. Ordinal: ordered levels. Continuous/discrete: exactly two numeric bounds as strings and meaning must explain the numerical scale. Initial must be a listed value or within bounds. Use few, concise axes and return only JSON with a dimensions array.""",
                                    temperature=0.0, num_predict=cap, response_format=DIMENSION_FORMAT)
        rejected = []
        try:
            self.landscape = Landscape.from_json(response, rejected)
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            self.record("discovery_failed", phase="space", raw_definition=response, check=str(error))
            return False
        self.steps = self.landscape.initial_steps
        self.record("discover", phase="space", position=self.landscape.initial,
                    definition=json.dumps([axis.definition() for axis in self.landscape.dimensions]),
                    raw_definition=response, check="; ".join(rejected))
        return True

    def probe(self, position, *, phase, origin=None, move=None):
        if position in self.visited:
            candidate = self.visited[position]
            self.record("cache_hit", candidate, phase=phase, origin=origin, move=move)
            return candidate
        if self.context.exhausted:
            return None
        settings = "\n".join(f"- {dimension.name}: {dimension.value(index)} ({dimension.meaning})"
                             for dimension, index in zip(self.landscape.dimensions, position))
        answer = self.context.ask(f"""Solve the problem using the following reasoning settings.
Problem:
{self.problem}

Chosen settings:
{settings}

Follow each setting when solving or checking the problem. Keep the original question and its facts fixed. Give a complete solution with concise, checkable evidence.{self.context.answer_format}""")
        if self.context.exhausted:
            self.record("unscored", phase=phase, origin=origin, move=move, position=position, answer=answer)
            self.unscored_answer = answer
            return None
        candidate = Candidate(position, answer, self.judge(self.context, self.problem, answer))
        self.visited[position] = candidate
        if self.best is None or candidate.score > self.best.score:
            self.best = candidate
        self.record("evaluate", candidate, phase=phase, origin=origin, move=move)
        return candidate

    def accept(self, candidate, move, origin):
        self.current = candidate
        self.preferred = (move.axes[0], move.signs[0])
        self.record("move", candidate, origin=origin, move=move)

    def local_step(self):
        origin = self.current.position
        axial = self.landscape.axial_moves(origin, self.steps, self.preferred)
        axis_scores = {}
        for move in axial:
            candidate = self.probe(move.position, phase="local", origin=origin, move=move)
            if candidate is None:
                return "budget"
            axis = move.axes[0]
            axis_scores[axis] = max(axis_scores.get(axis, -1), candidate.score)
            if candidate.score > self.current.score:
                self.accept(candidate, move, origin)
                return "active"

        # Probe a bounded number of new diagonals; axial probes take priority.
        diagonals = (move for move in self.landscape.diagonal_moves(axial) if move.position not in self.visited)
        for move in itertools.islice(diagonals, DIAGONAL_LIMIT):
            candidate = self.probe(move.position, phase="local", origin=origin, move=move)
            if candidate is None:
                return "budget"
            if candidate.score > self.current.score:
                self.accept(candidate, move, origin)
                return "active"

        shrinkable = [axis for axis, step in enumerate(self.steps) if step > 1]
        if shrinkable:
            # Reduce only the axis with the strongest unsuccessful probe.
            axis = max(shrinkable, key=lambda a: (axis_scores.get(a, -1), self.landscape.dimensions[a].weight, -a))
            steps = list(self.steps)
            steps[axis] = math.ceil(steps[axis] / 2)
            self.steps = tuple(steps)
            self.record("shrink", self.current, check=self.landscape.dimensions[axis].name)
            return "active"
        return "stalled"

    def known_valley(self, position):
        return any(self.landscape.distance(position, valley) <= VALLEY_RADIUS for valley in self.valleys)

    def ridge_exit(self, crest, origin, first):
        options = [move for move in self.landscape.axial_moves(crest, self.steps, (first.axes[0], first.signs[0]))
                   if move.position != origin]
        if not options:
            return None
        # Follow a numeric/ordinal ray where possible; categorical paths can
        # continue along another graph edge without an invented orientation.
        if first.signs[0] != 0:
            for move in options:
                if (move.axes[0], move.signs[0]) == (first.axes[0], first.signs[0]):
                    return move
        return max(options, key=lambda move: self.landscape.distance(origin, move.position))

    def escape_valley(self):
        origin = self.current.position
        repeated = self.known_valley(origin)
        if not repeated:
            self.valleys.append(origin)
        self.record("remember_valley", self.current, phase="escape", check="repeated" if repeated else "new")
        self.steps = self.landscape.initial_steps
        paths = []
        if not repeated:
            axial = self.landscape.axial_moves(origin, self.steps, self.preferred)
            for first in axial[:RIDGE_RAYS]:
                crest = self.probe(first.position, phase="ridge", origin=origin, move=first)
                if crest is None:
                    return "budget"
                if crest.score >= self.current.score:
                    continue
                second = self.ridge_exit(crest.position, origin, first)
                if second is None or self.known_valley(second.position):
                    continue
                far_side = self.probe(second.position, phase="ridge", origin=crest.position, move=second)
                if far_side is None:
                    return "budget"
                if far_side.score > crest.score:
                    paths.append((self.current.score - crest.score, crest, far_side, first, second))
        if paths:
            _, crest, far_side, first, second = min(paths, key=lambda path: (path[0], -path[2].score))
            self.current = crest
            self.record("cross_crest", crest, phase="escape", origin=origin, move=first)
            self.current = far_side
            self.preferred = (second.axes[0], second.signs[0])
            self.record("cross_exit", far_side, phase="escape", origin=crest.position, move=second)
            return "active"

        # Restart at a new position, favoring distance from known valleys.
        unvisited = [position for position in self.landscape.positions_for_restart(self.rng)
                     if position not in self.visited and not self.known_valley(position)]
        if not unvisited:
            self.record("stop", self.current, phase="escape", check="No sampled unvisited position outside known valleys")
            return "stalled"
        position = max(unvisited, key=lambda p: min(self.landscape.distance(p, valley) for valley in self.valleys))
        restart = self.probe(position, phase="restart", origin=origin)
        if restart is None:
            return "budget"
        self.current = restart
        self.preferred = None
        self.record("restart", restart, phase="restart", origin=origin)
        return "active"

    def run(self, generations):
        budget = self.context.budget
        if self.context.exhausted:
            return [self.context.checkpoint(1, "", complete=False)]
        remaining_calls = None if budget.max_calls is None else budget.max_calls - self.context.calls
        remaining_tokens = (None if budget.max_output_tokens is None else
                            budget.max_output_tokens - self.context.output_tokens)
        if remaining_calls == 1 or remaining_tokens == 1:
            answer = self.generate(self.context, self.problem)
            self.record("fallback", phase="space", answer=answer, check="Insufficient budget for dimension discovery and solution")
            return [self.context.checkpoint(1, answer, complete=False)]
        if not self.discover():
            answer = "" if self.context.exhausted else self.generate(self.context, self.problem)
            self.record("fallback", phase="space", answer=answer, check="Dimension discovery failed")
            return [self.context.checkpoint(1, answer, complete=False)]

        self.current = self.probe(self.landscape.initial, phase="initial")
        if self.current is None:
            return [self.context.checkpoint(1, self.unscored_answer, complete=False)]
        history = [self.context.checkpoint(1, self.best.answer)]
        for self.generation in range(2, generations + 1):
            if self.context.exhausted:
                break
            status = self.local_step()
            if status == "stalled":
                status = self.escape_valley()
            history.append(self.context.checkpoint(self.generation, self.best.answer, complete=status != "budget"))
            if status != "active":
                break
        return history
