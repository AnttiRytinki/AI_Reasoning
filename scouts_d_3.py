"""ScoutsD_3: model-formulated, deterministically evaluated linear optimization."""

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import json
import math
import random

from scouts_d_2 import Dimension, Landscape, VALLEY_RADIUS


MAX_FORMAL_EVALUATIONS = 512
MAX_VARIABLES = 4
MAX_CONSTRAINTS = 8

COEFFICIENTS = {"type": "array", "items": {"type": "number"}, "maxItems": MAX_VARIABLES}
FORMULATION_FORMAT = {
    "type": "object",
    "properties": {
        "kind": {"enum": ["linear_integer", "unsupported"]},
        "variables": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_VARIABLES},
        "constraints": {"type": "array", "maxItems": MAX_CONSTRAINTS, "items": {
            "type": "object",
            "properties": {"name": {"type": "string"}, "coefficients": COEFFICIENTS,
                           "relation": {"enum": ["<=", ">=", "="]}, "rhs": {"type": "number"}},
            "required": ["name", "coefficients", "relation", "rhs"], "additionalProperties": False,
        }},
        "objective": {"type": "object", "properties": {
            "name": {"type": "string"}, "sense": {"enum": ["maximize", "minimize"]},
            "coefficients": COEFFICIENTS,
        }, "required": ["name", "sense", "coefficients"], "additionalProperties": False},
    },
    "required": ["kind", "variables", "constraints", "objective"], "additionalProperties": False,
}
VALIDATION_FORMAT = {
    "type": "object", "properties": {"valid": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["valid", "reason"], "additionalProperties": False,
}
EXPLANATION_FORMAT = {
    "type": "object", "properties": {
        "values": {"type": "array", "items": {"type": "integer"}},
        "objective": {"type": "string"}, "explanation": {"type": "string"},
    }, "required": ["values", "objective", "explanation"], "additionalProperties": False,
}


class UnsupportedFormulation(ValueError):
    pass


def label(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 100:
        raise ValueError("Invalid model label")
    return value.strip()


def exact_number(value):
    # Model output is data. Never execute expressions or generated code.
    if type(value) not in (int, Decimal):
        raise ValueError("Expected a finite JSON number")
    if not math.isfinite(value) or abs(value) > 1_000_000_000:
        raise ValueError("Number outside supported range")
    if isinstance(value, Decimal) and abs(value.as_tuple().exponent) > 12:
        raise ValueError("Number exceeds supported precision")
    return Fraction(value)


def coefficients(values, count):
    if not isinstance(values, list) or len(values) != count:
        raise ValueError("Coefficient count must match variable count")
    return tuple(exact_number(value) for value in values)


def dot(coeffs, values):
    return sum((coefficient * value for coefficient, value in zip(coeffs, values)), Fraction(0))


def json_number(value):
    return int(value) if value.denominator == 1 else str(value)


@dataclass(frozen=True)
class LinearConstraint:
    name: str
    coefficients: tuple[Fraction, ...]
    relation: str
    rhs: Fraction

    def satisfied(self, lhs):
        if self.relation == "<=":
            return lhs <= self.rhs
        if self.relation == ">=":
            return lhs >= self.rhs
        return lhs == self.rhs

    def upper_bound_rows(self):
        if self.relation in ("<=", "="):
            yield self.coefficients, self.rhs
        if self.relation in (">=", "="):
            yield tuple(-coefficient for coefficient in self.coefficients), -self.rhs


@dataclass(frozen=True)
class LinearIntegerModel:
    variables: tuple[str, ...]
    constraints: tuple[LinearConstraint, ...]
    objective_name: str
    objective_coefficients: tuple[Fraction, ...]
    sense: str
    upper_bounds: tuple[int, ...]

    @classmethod
    def from_json(cls, response):
        data = json.loads(response, parse_float=Decimal)
        if data["kind"] == "unsupported":
            raise UnsupportedFormulation("No supported nonnegative-integer linear model identified")
        if data["kind"] != "linear_integer":
            raise ValueError("Unrecognized formulation kind")
        names = data["variables"]
        if not isinstance(names, list) or not 1 <= len(names) <= MAX_VARIABLES:
            raise ValueError("Invalid number of variables")
        variables = tuple(label(name) for name in names)
        if len({name.casefold() for name in variables}) != len(variables):
            raise ValueError("Variable names must be distinct")
        count = len(variables)
        specs = data["constraints"]
        if not isinstance(specs, list) or not 1 <= len(specs) <= MAX_CONSTRAINTS:
            raise ValueError("Expected at least one boundedness constraint")
        constraints = []
        for spec in specs:
            relation = spec["relation"]
            if relation not in ("<=", ">=", "="):
                raise ValueError("Invalid constraint relation")
            constraints.append(LinearConstraint(label(spec["name"]), coefficients(spec["coefficients"], count),
                                                relation, exact_number(spec["rhs"])))
        objective = data["objective"]
        sense = objective["sense"]
        if sense not in ("maximize", "minimize"):
            raise ValueError("Invalid objective direction")
        objective_name = label(objective["name"])
        objective_coefficients = coefficients(objective["coefficients"], count)

        # All variables are nonnegative integers. A nonnegative resource row
        # gives an independently derived upper bound for every positive term.
        bounds = [None] * count
        for constraint in constraints:
            for coeffs, rhs in constraint.upper_bound_rows():
                if any(coefficient < 0 for coefficient in coeffs):
                    continue
                if rhs < 0:
                    raise ValueError("Nonnegative variables cannot satisfy a negative resource bound")
                for index, coefficient in enumerate(coeffs):
                    if coefficient > 0:
                        upper = math.floor(rhs / coefficient)
                        bounds[index] = upper if bounds[index] is None else min(bounds[index], upper)
        if any(bound is None for bound in bounds):
            raise UnsupportedFormulation("Finite variable bounds cannot be derived from the supplied resource constraints")
        if any(bound > 1_000_000 for bound in bounds):
            raise UnsupportedFormulation("Derived integer range exceeds the supported coordinate grid")
        return cls(variables, tuple(constraints), objective_name, objective_coefficients, sense, tuple(bounds))

    def definition(self):
        return {"kind": "linear_integer", "variables": list(self.variables),
                "bounds": dict(zip(self.variables, [[0, bound] for bound in self.upper_bounds])),
                "constraints": [{"name": constraint.name,
                                 "coefficients": [json_number(value) for value in constraint.coefficients],
                                 "relation": constraint.relation, "rhs": json_number(constraint.rhs)}
                                for constraint in self.constraints],
                "objective": {"name": self.objective_name, "sense": self.sense,
                              "coefficients": [json_number(value) for value in self.objective_coefficients]}}

    def evaluate(self, values):
        if len(values) != len(self.variables) or any(type(value) is not int or not 0 <= value <= bound
                                                    for value, bound in zip(values, self.upper_bounds)):
            raise ValueError("Position is outside the derived integer domain")
        lhs = tuple(dot(constraint.coefficients, values) for constraint in self.constraints)
        feasible = all(constraint.satisfied(actual) for constraint, actual in zip(self.constraints, lhs))
        objective = dot(self.objective_coefficients, values)
        return Evaluation(tuple(values), objective, feasible, lhs,
                          objective if self.sense == "maximize" else -objective)

    def checks(self, evaluation):
        return [{"name": constraint.name, "lhs": json_number(actual), "relation": constraint.relation,
                 "rhs": json_number(constraint.rhs), "satisfied": constraint.satisfied(actual)}
                for constraint, actual in zip(self.constraints, evaluation.lhs)]

    def describe(self, values):
        return dict(zip(self.variables, values))

    def answer(self, evaluation):
        if evaluation is None:
            return "No feasible position was found within the search budget."
        assignment = ", ".join(f"{name} = {value}" for name, value in zip(self.variables, evaluation.values))
        checks = [f"- {constraint.name}: {actual} {constraint.relation} {constraint.rhs} (satisfied)"
                  for constraint, actual in zip(self.constraints, evaluation.lhs)]
        return (f"Best feasible solution found: {assignment}.\n"
                f"{self.objective_name} ({self.sense}): {evaluation.objective}.\n"
                "Constraint checks:\n" + "\n".join(checks))


@dataclass(frozen=True)
class Evaluation:
    values: tuple[int, ...]
    objective: Fraction
    feasible: bool
    lhs: tuple[Fraction, ...]
    fitness: Fraction


@dataclass(frozen=True)
class Point:
    position: tuple[int, ...]
    evaluation: Evaluation

    @property
    def fitness(self):
        return self.evaluation.fitness

    @property
    def feasible(self):
        return self.evaluation.feasible


class ScoutsD_3:
    def __init__(self, context, problem, *, fallback):
        self.context, self.problem = context, problem
        self.fallback = fallback
        self.model = self.landscape = None
        self.free_axes = ()
        self.steps = ()
        self.current = self.best = None
        self.preferred = None
        self.generation = 1
        self.visited = {}
        self.valleys = []
        self.rng = random.Random()
        if context.rng is not None:
            self.rng.setstate(context.rng.getstate())

    def expand(self, position):
        values = [0] * len(self.model.variables)
        for axis, value in zip(self.free_axes, position):
            values[axis] = value
        return tuple(values)

    def record(self, action, point=None, *, phase="formal", origin=None, move=None, detail="",
               raw="", validation="", answer=""):
        if self.context.trace is None:
            return
        evaluation = point.evaluation if point else None
        position = point.position if point else None
        self.context.trace.append({
            "generation": self.generation, "phase": phase, "action": action, "scope": "formal",
            "direction": self.landscape.move_label(origin, move) if origin is not None and move is not None else "",
            "score": json_number(evaluation.fitness) if evaluation and evaluation.feasible else None,
            "judge_valid": None, "check": "", "detail": detail,
            "current_score": json_number(self.current.fitness) if self.current else None,
            "best_score": json_number(self.best.fitness) if self.best else None,
            "answer": answer, "calls": self.context.calls, "output_tokens": self.context.output_tokens,
            "position": json.dumps(self.model.describe(evaluation.values)) if evaluation else "",
            "origin_position": json.dumps(self.model.describe(self.expand(origin))) if origin is not None else "",
            "step_sizes": json.dumps(self.landscape.describe_steps(self.steps)) if self.landscape else "",
            "distance": self.landscape.distance(origin, position) if origin is not None and position is not None and self.free_axes else None,
            "dimensions": "", "dimensions_raw": "", "formulation": raw, "validation": validation,
            "feasible": evaluation.feasible if evaluation else None,
            "objective_value": str(evaluation.objective) if evaluation else "",
            "constraint_values": json.dumps(self.model.checks(evaluation)) if evaluation else "",
            "point_evaluations": len(self.visited),
        })

    def formulate(self):
        feedback = ""
        for attempt in range(2):
            if self.context.exhausted:
                break
            raw = self.context.ask(f"""Translate the user's problem into a nonnegative-integer linear optimization model, if possible.
Problem:
{self.problem}

Return JSON with kind, variables, constraints and objective. Use kind linear_integer only for optimization with controllable nonnegative whole-number variables, linear constraints and a linear objective. Otherwise use unsupported, empty variable/constraint/coefficient arrays and an empty objective name. Variable names must describe the actual quantities, not strategies. List coefficient arrays in the exact variable order. Each constraint has name, coefficients, relation (<=, >=, or =), and rhs. The objective has name, sense (maximize or minimize), and coefficients. Preserve every stated constraint and coefficient. Use numeric constants, never formulas as strings. Do not invent bounds: Python derives them from the constraints. Do not solve the problem. Keep the JSON concise.
{feedback}""", temperature=0.0, response_format=FORMULATION_FORMAT, num_predict=512)
            self.record("formulate_attempt", raw=raw, detail=f"Attempt {attempt + 1}")
            try:
                model = LinearIntegerModel.from_json(raw)
            except UnsupportedFormulation as error:
                self.record("formalization_unsupported", detail=str(error), raw=raw)
                return False
            except (ValueError, KeyError, TypeError, OverflowError) as error:
                feedback = f"The previous formulation was rejected: {error}. Correct the JSON model."
                self.record("formalization_rejected", detail=str(error), raw=raw)
                continue

            if not self.context.exhausted:
                verification = self.context.ask(f"""Check this proposed mathematical formulation against the exact original problem.
Problem:
{self.problem}

Formulation:
{raw}

Check every coefficient against the variable order, all restrictions, the objective direction, and that variables are nonnegative whole numbers. Return JSON with valid (true or false) and a short reason. Judge only the formulation and do not solve the optimization.""",
                                                temperature=0.0, response_format=VALIDATION_FORMAT, num_predict=192)
                try:
                    judgment = json.loads(verification)
                    valid = judgment["valid"] is True and isinstance(judgment["reason"], str)
                except (ValueError, KeyError, TypeError):
                    valid = False
                self.record("validate_formulation", validation=verification, detail="accepted" if valid else "rejected")
                if not valid:
                    feedback = f"The previous formulation was rejected by the verifier: {verification}. Correct the model."
                    continue
            else:
                self.record("validation_skipped", detail="LLM budget exhausted after structural validation")

            self.model = model
            self.free_axes = tuple(index for index, bound in enumerate(model.upper_bounds) if bound > 0)
            axes = tuple(Dimension.from_spec({"name": model.variables[index], "meaning": "Nonnegative integer decision variable",
                                             "kind": "discrete", "values": ["0", str(model.upper_bounds[index])],
                                             "initial": "0", "weight": 1}) for index in self.free_axes)
            self.landscape = Landscape(axes)
            self.steps = self.landscape.initial_steps
            self.record("formulate", raw=json.dumps(model.definition()))
            return True
        return False

    def probe(self, position, *, phase, origin=None, move=None):
        if position in self.visited:
            point = self.visited[position]
            self.record("cache_hit", point, phase=phase, origin=origin, move=move)
            return point
        if len(self.visited) >= MAX_FORMAL_EVALUATIONS:
            return None
        point = Point(position, self.model.evaluate(self.expand(position)))
        self.visited[position] = point
        if point.feasible and (self.best is None or point.fitness > self.best.fitness):
            self.best = point
        self.record("evaluate", point, phase=phase, origin=origin, move=move)
        return point

    def neighbors(self, position, steps):
        axial = self.landscape.axial_moves(position, steps, self.preferred)
        return axial + list(self.landscape.diagonal_moves(axial))

    def accept(self, point, origin, move):
        self.current = point
        self.preferred = (move.axes[0], move.signs[0])
        self.record("move", point, phase="local", origin=origin, move=move)

    def local_step(self):
        origin = self.current.position
        for move in self.neighbors(origin, self.steps):
            point = self.probe(move.position, phase="local", origin=origin, move=move)
            if point is None:
                return "budget"
            if point.feasible and point.fitness > self.current.fitness:
                self.accept(point, origin, move)
                return "active"
        shrinkable = [index for index, step in enumerate(self.steps) if step > 1]
        if shrinkable:
            axis = max(shrinkable, key=lambda a: self.landscape.dimensions[a].normalized_step(self.steps[a]))
            steps = list(self.steps)
            steps[axis] = math.ceil(steps[axis] / 2)
            self.steps = tuple(steps)
            self.record("shrink", self.current, phase="local", detail=self.landscape.dimensions[axis].name)
            return "active"
        return "stalled"

    def known_valley(self, position):
        return any(self.landscape.distance(position, valley) <= VALLEY_RADIUS for valley in self.valleys)

    def ridge_moves(self, position):
        coarse = self.landscape.initial_steps
        middle = tuple(max(1, math.ceil(step / 2)) for step in coarse)
        fine = tuple(1 for _ in coarse)
        seen = set()
        for steps in dict.fromkeys((middle, coarse, fine)):
            for move in self.neighbors(position, steps):
                if move.position not in seen:
                    seen.add(move.position)
                    yield move

    def escape_valley(self):
        origin = self.current.position
        repeated = self.known_valley(origin)
        if not repeated:
            self.valleys.append(origin)
        self.record("remember_valley", self.current, phase="escape", detail="repeated" if repeated else "new")
        origin_fitness = self.current.fitness
        paths = []
        if not repeated:
            for first in self.ridge_moves(origin):
                crest = self.probe(first.position, phase="ridge", origin=origin, move=first)
                if crest is None:
                    break
                if not crest.feasible or crest.fitness >= origin_fitness:
                    continue
                for second in self.ridge_moves(crest.position):
                    if second.position == origin or self.known_valley(second.position):
                        continue
                    exit_point = self.probe(second.position, phase="ridge", origin=crest.position, move=second)
                    if exit_point is None:
                        break
                    if exit_point.feasible and exit_point.fitness > crest.fitness:
                        paths.append((crest, exit_point, first, second))
                if len(self.visited) >= MAX_FORMAL_EVALUATIONS:
                    break
            if paths:
                # Prefer paths that surpass the old valley, then the lowest
                # barrier and strongest recovery. Feasibility is mandatory.
                crest, exit_point, first, second = min(paths, key=lambda path: (
                    path[1].fitness <= origin_fitness, origin_fitness - path[0].fitness, -path[1].fitness))
                self.current = crest
                self.record("cross_crest", crest, phase="escape", origin=origin, move=first)
                self.current = exit_point
                self.preferred = (second.axes[0], second.signs[0])
                self.steps = self.landscape.initial_steps
                self.record("cross_exit", exit_point, phase="escape", origin=crest.position, move=second)
                return "active"
        if len(self.visited) >= MAX_FORMAL_EVALUATIONS:
            return "budget"

        # Visit unseen regions in the bounded grid. Infeasible points can be
        # recorded but never become a restart or a reported best solution.
        options = [position for position in self.landscape.positions_for_restart(self.rng)
                   if position not in self.visited and not self.known_valley(position)]
        options.sort(key=lambda position: -min(self.landscape.distance(position, valley) for valley in self.valleys))
        for position in options:
            point = self.probe(position, phase="restart", origin=origin)
            if point is None:
                return "budget"
            if point.feasible:
                self.current = point
                self.preferred = None
                self.steps = self.landscape.initial_steps
                self.record("restart", point, phase="restart", origin=origin)
                return "active"
        self.record("stop", self.current, phase="escape", detail="No sampled unseen feasible restart outside known valleys")
        return "stalled"

    def initial_point(self):
        point = self.probe(self.landscape.initial, phase="initial")
        if point.feasible or not self.free_axes:
            return point if point.feasible else None
        for position in self.landscape.positions_for_restart(self.rng):
            point = self.probe(position, phase="initial")
            if point is None or point.feasible:
                return point
        return None

    def with_final_integer(self, answer, evaluation):
        # Integer-answer benchmarks ask for the objective value on an explicit
        # final line. It comes from the model's own evaluated formulation.
        if (evaluation is not None and evaluation.objective.denominator == 1
                and "FINAL: <signed integer>" in self.context.answer_format):
            return f"{answer}\n\nFINAL: {evaluation.objective.numerator}"
        return answer

    def explain(self):
        evaluation = self.best.evaluation if self.best else None
        answer = self.model.answer(evaluation)
        if evaluation is None:
            return answer
        if len(self.visited) == math.prod(bound + 1 for bound in self.model.upper_bounds):
            answer = answer.replace("Best feasible solution found:",
                                    "Globally optimal for the formulated model (all grid positions checked):", 1)
        if not self.context.exhausted:
            count = len(evaluation.values)
            explanation_format = {**EXPLANATION_FORMAT, "properties": {
                **EXPLANATION_FORMAT["properties"],
                "values": {"type": "array", "items": {"type": "integer"}, "minItems": count, "maxItems": count},
            }}
            raw = self.context.ask(f"""Explain this verified candidate briefly and faithfully. Do not assert global optimality unless the provided result says it is proven. Preserve the exact assignment and objective.
Original problem:
{self.problem}

Verified result:
{answer}

Return JSON with values (exactly {count} decision variable integers, in variable order), objective (exact number as a string in its separate field), and a short explanation. Do not append the objective to the values array.""",
                                   temperature=0.0, num_predict=192, response_format=explanation_format)
            try:
                explanation = json.loads(raw)
                values = explanation["values"]
                valid = (isinstance(values, list) and all(type(value) is int for value in values)
                         and values == list(evaluation.values) and isinstance(explanation["objective"], str)
                         and Fraction(explanation["objective"]) == evaluation.objective
                         and isinstance(explanation["explanation"], str))
            except (ValueError, KeyError, TypeError, ZeroDivisionError):
                valid = False
            # The certified assignment, objective and constraint checks are
            # always rendered by Python. Keep the model's paraphrase separate
            # from that verified result and omit it when its values disagree.
            self.record("explanation", self.best, phase="final", validation=raw,
                        detail="matching structured values" if valid else "rejected mismatched or malformed explanation")
            if valid and explanation["explanation"].strip():
                answer += "\n\nModel explanation: " + explanation["explanation"].strip()
        answer = self.with_final_integer(answer, evaluation)
        self.record("result", self.best, phase="final", answer=answer)
        return answer

    def run(self, generations, population):
        if not self.formulate():
            self.record("formal_fallback", detail="Use semantic ScoutsD_2 when a validated bounded linear model is unavailable")
            if self.context.exhausted:
                return [self.context.checkpoint(1, "Unable to formulate a supported problem within the LLM budget.", complete=False)]
            return self.fallback(self.context, self.problem, generations=generations, population=population)

        self.current = self.initial_point()
        if self.current is None:
            answer = self.model.answer(None)
            self.record("no_feasible_point", phase="final", answer=answer)
            return [self.context.checkpoint(1, answer, complete=False)]
        history = [self.context.checkpoint(1, self.with_final_integer(self.model.answer(self.best.evaluation),
                                                                     self.best.evaluation))]
        status = "active"
        if self.free_axes:
            for self.generation in range(2, generations + 1):
                if len(self.visited) == math.prod(bound + 1 for bound in self.model.upper_bounds):
                    break
                status = self.local_step()
                if status == "stalled":
                    status = self.escape_valley()
                answer = self.with_final_integer(self.model.answer(self.best.evaluation), self.best.evaluation)
                history.append(self.context.checkpoint(self.generation, answer, complete=status != "budget"))
                if status != "active":
                    break
        self.generation = history[-1].generation
        final_answer = self.explain()
        history[-1] = self.context.checkpoint(self.generation, final_answer, complete=history[-1].complete)
        return history
