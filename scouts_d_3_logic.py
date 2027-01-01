"""Finite-domain constraint deduction for the logic-capable ScoutsD_3 variant."""

from dataclasses import dataclass
import json
from operator import eq, ge, gt, le, lt, ne

from scouts_d_3 import VALIDATION_FORMAT


MAX_VARIABLES = 8
MAX_DOMAIN_SIZE = 24
MAX_CONSTRAINTS = 32
MAX_SEARCH_NODES = 50_000
RELATIONS = {"=": eq, "!=": ne, "<": lt, "<=": le, ">": gt, ">=": ge}
CLUE_RELATIONS = {
    "before": ("<", 0), "after": (">", 0),
    "immediately_before": ("=", -1), "immediately_after": ("=", 1),
    "exactly_before": ("=", -1), "exactly_after": ("=", 1),
    "position": ("=", 1), "not_position": ("!=", 1),
    "same": ("=", 0), "different": ("!=", 0),
}

LOGIC_FORMAT = {
    "type": "object",
    "properties": {
        "kind": {"enum": ["finite_domain", "unsupported"]},
        "variables": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_VARIABLES},
        "lower": {"type": "integer"}, "upper": {"type": "integer"},
        "all_different": {"type": "boolean"},
        "constraints": {
            "type": "array", "maxItems": MAX_CONSTRAINTS,
            "items": {"type": "object", "properties": {
                "subject": {"type": "string"}, "relation": {"enum": list(CLUE_RELATIONS)},
                "other": {"type": "string"}, "number": {"type": "integer"},
            }, "required": ["subject", "relation", "other", "number"], "additionalProperties": False},
        },
        "target": {"type": "string"},
    },
    "required": ["kind", "variables", "lower", "upper", "all_different", "constraints", "target"],
    "additionalProperties": False,
}


class UnsupportedLogic(ValueError):
    pass


@dataclass(frozen=True)
class Relation:
    left: str
    op: str
    right: str
    offset: int

    def ready(self, assignment):
        return self.left in assignment and (not self.right or self.right in assignment)

    def satisfied(self, assignment):
        rhs = (assignment[self.right] if self.right else 0) + self.offset
        return RELATIONS[self.op](assignment[self.left], rhs)

    def describe(self):
        if not self.right:
            rhs = str(self.offset)
        elif self.offset:
            rhs = f"{self.right} {self.offset:+d}"
        else:
            rhs = self.right
        return f"{self.left} {self.op} {rhs}"


@dataclass(frozen=True)
class ConstraintModel:
    variables: tuple[str, ...]
    lower: int
    upper: int
    all_different: bool
    constraints: tuple[Relation, ...]
    target: str

    @classmethod
    def from_json(cls, text):
        structure = json.loads(text)
        if structure["kind"] == "unsupported":
            raise UnsupportedLogic("Not a supported finite-domain deduction problem")
        if structure["kind"] != "finite_domain":
            raise ValueError("Unknown formulation kind")
        names = structure["variables"]
        if (not isinstance(names, list) or not 1 <= len(names) <= MAX_VARIABLES
                or any(not isinstance(name, str) or not name.strip() or len(name) > 80 for name in names)):
            raise ValueError("Invalid variable names")
        names = tuple(name.strip() for name in names)
        by_name = {name.casefold(): name for name in names}
        if len(by_name) != len(names):
            raise ValueError("Duplicate variable names")
        lower, upper = structure["lower"], structure["upper"]
        if (type(lower) is not int or type(upper) is not int or lower > upper
                or upper - lower + 1 > MAX_DOMAIN_SIZE or max(abs(lower), abs(upper)) > 1_000_000):
            raise ValueError("Invalid or oversized finite integer domain")
        distinct = structure["all_different"]
        if type(distinct) is not bool:
            raise ValueError("all_different must be Boolean")

        def resolve(name, *, allow_constant=False):
            if not isinstance(name, str):
                raise ValueError("Variable reference must be text")
            key = name.strip().casefold()
            if allow_constant and not key:
                return ""
            if key not in by_name:
                raise ValueError(f"Unknown variable: {name}")
            return by_name[key]

        target = resolve(structure["target"])
        specifications = structure["constraints"]
        if not isinstance(specifications, list) or len(specifications) > MAX_CONSTRAINTS:
            raise ValueError("Invalid number of constraints")
        constraints = []
        for specification in specifications:
            if "relation" in specification:
                specification = cls.compile_clue(specification)
            left = resolve(specification["left"])
            right = resolve(specification["right"], allow_constant=True)
            op, offset = specification["op"], specification["offset"]
            if op not in RELATIONS or type(offset) is not int or abs(offset) > 1_000_000:
                raise ValueError("Invalid relation or offset")
            constraints.append(Relation(left, op, right, offset))
        return cls(names, lower, upper, distinct, tuple(constraints), target)

    @staticmethod
    def compile_clue(clue):
        relation, number, other = clue["relation"], clue["number"], clue["other"]
        if relation not in CLUE_RELATIONS or type(number) is not int:
            raise ValueError("Invalid clue relation or number")
        op, sign = CLUE_RELATIONS[relation]
        if relation in ("position", "not_position"):
            if other != "":
                raise ValueError("Position clue must have no other entity")
            offset = number
        else:
            if not isinstance(other, str) or not other.strip():
                raise ValueError("Pairwise clue requires another entity")
            if relation.startswith("exactly_"):
                if number < 1:
                    raise ValueError("Exact gap must be positive")
                offset = sign * number
            else:
                offset = sign
        return {"left": clue["subject"], "op": op, "right": other, "offset": offset}

    def definition(self):
        return {"kind": "finite_domain", "variables": list(self.variables), "lower": self.lower, "upper": self.upper,
                "all_different": self.all_different,
                "constraints": [{"left": c.left, "op": c.op, "right": c.right, "offset": c.offset}
                                for c in self.constraints], "target": self.target}

    def checks(self, assignment):
        checks = [{"constraint": c.describe(), "satisfied": c.ready(assignment) and c.satisfied(assignment)}
                  for c in self.constraints]
        if self.all_different:
            checks.append({"constraint": "All variables are distinct",
                           "satisfied": len(set(assignment.values())) == len(assignment)})
        checks.append({"constraint": f"All variables in [{self.lower}, {self.upper}]",
                       "satisfied": set(assignment) == set(self.variables)
                                    and all(self.lower <= value <= self.upper for value in assignment.values())})
        return checks


@dataclass(frozen=True)
class Deduction:
    status: str
    target_values: tuple[int, ...]
    witness: dict[str, int] | None
    nodes: int
    solutions: int
    complete: bool


def solve_constraints(model, max_nodes=MAX_SEARCH_NODES):
    """Exhaustive bounded backtracking; certify a target only if all alternatives are excluded."""
    if max_nodes < 1:
        raise ValueError("Search budget must be positive")
    assignment = {}
    target_values = set()
    witness = None
    nodes = solutions = 0
    cutoff = False
    by_variable = {name: [c for c in model.constraints if name in (c.left, c.right)]
                   for name in model.variables}
    # High-constraint variables first reduces search without changing solutions.
    order = sorted(model.variables, key=lambda name: -len(by_variable[name]))
    domain = range(model.lower, model.upper + 1)

    def visit(depth):
        nonlocal nodes, solutions, witness, cutoff
        if len(target_values) > 1 or cutoff:
            return
        if depth == len(order):
            solutions += 1
            target_values.add(assignment[model.target])
            if witness is None:
                witness = assignment.copy()
            return
        name = order[depth]
        for value in domain:
            if model.all_different and value in assignment.values():
                continue
            if nodes >= max_nodes:
                cutoff = True
                break
            nodes += 1
            assignment[name] = value
            if all(not relation.ready(assignment) or relation.satisfied(assignment)
                   for relation in by_variable[name]):
                visit(depth + 1)
            del assignment[name]
            if cutoff or len(target_values) > 1:
                break

    visit(0)
    if len(target_values) > 1:
        status = "ambiguous"
    elif cutoff:
        status = "budget"
    elif not target_values:
        status = "infeasible"
    else:
        status = "unique"
    return Deduction(status, tuple(sorted(target_values)), witness, nodes, solutions, not cutoff and status != "ambiguous")


class ScoutsD_3_Logic:
    """Extend D3 with a certified finite-domain constraint deduction path."""

    def __init__(self, context, problem, *, fallback, semantic_fallback):
        self.context, self.problem = context, problem
        self.fallback = fallback
        self.semantic_fallback = semantic_fallback
        self.model = None
        self.point_evaluations = 0

    def record(self, action, *, phase="logic", detail="", raw="", validation="", result=None, answer=""):
        if self.context.trace is None:
            return
        witness = result.witness if result else None
        self.context.trace.append({
            "generation": 1, "phase": phase, "action": action, "scope": "logic", "direction": "",
            "score": None, "judge_valid": None, "check": "", "detail": detail,
            "current_score": None, "best_score": None, "answer": answer,
            "calls": self.context.calls, "output_tokens": self.context.output_tokens,
            "position": json.dumps(witness) if witness is not None else "",
            "origin_position": "", "step_sizes": "", "distance": None, "dimensions": "", "dimensions_raw": "",
            "formulation": raw, "validation": validation,
            "feasible": bool(result and witness is not None) if result else None,
            "objective_value": str(result.target_values[0]) if result and result.status == "unique" else "",
            "constraint_values": json.dumps(self.model.checks(witness)) if self.model and witness is not None else "",
            "point_evaluations": self.point_evaluations,
        })

    def propose(self, feedback):
        return self.context.ask(f"""Extract the entities, integer domain and stated clues from this logical deduction question. Do not solve it. If the question is not representable by these finite-domain clues or does not ask for an integer variable value, use kind unsupported, empty variables, constraints, target, bounds 0, and false for all_different.
Question:
{self.problem}

For kind finite_domain, list every entity as its own variable, the inclusive common integer domain lower and upper, whether all variables must be distinct, each stated clue, and the queried target entity. Positions numbered 1 to N have lower=1 and upper=N. Keep each clue's subject and other entity in the same order as in the original sentence. Copy the relation word and number directly. Examples:
- A is somewhere before B: {{"subject":"A","relation":"before","other":"B","number":0}}
- A is immediately before B: {{"subject":"A","relation":"immediately_before","other":"B","number":1}}
- B is immediately after A: {{"subject":"B","relation":"immediately_after","other":"A","number":1}}
- B is exactly 3 positions after A: {{"subject":"B","relation":"exactly_after","other":"A","number":3}}
- A occupies position 2: {{"subject":"A","relation":"position","other":"","number":2}}
Use the relation words exactly as stated, preserving before versus after and immediately versus somewhere versus exactly. Include all clues. Use no invented assumptions. Return only concise JSON.
{feedback}""", temperature=0.0, response_format=LOGIC_FORMAT, num_predict=512)

    def verify(self, model):
        if self.context.exhausted:
            self.record("logic_validation_skipped", detail="LLM budget exhausted after structural validation")
            return False, "Budget exhausted before semantic validation"
        readable = '\n'.join(relation.describe() for relation in model.constraints)
        raw = self.context.ask(f"""Audit this finite-domain constraint model against the original question. Reject any missing or changed clue, variable, bound, all-different condition or queried target. Positions 1 to N require lower=1 and upper=N. Immediately before/after requires equality with an offset of 1 in the correct direction. Exactly k positions after requires equality with offset k. A strict inequality with an offset does not encode an exact gap. Each relation means left op (right + offset); empty right is the integer constant offset. Return JSON with valid true or false and a short reason.
Question:
{self.problem}

Model:
{json.dumps(model.definition())}
Equations and inequalities:
{readable}""", temperature=0.0, response_format=VALIDATION_FORMAT, num_predict=128)
        try:
            verification = json.loads(raw)
            valid = verification["valid"] is True and isinstance(verification["reason"], str)
        except (ValueError, KeyError, TypeError):
            valid = False
        self.record("logic_validate", validation=raw, detail="accepted" if valid else "rejected")
        return valid, raw

    def render(self, deduction):
        model = self.model
        value = deduction.target_values[0]
        witness = ", ".join(f"{name} = {deduction.witness[name]}" for name in model.variables)
        checks = "\n".join(f"- {check['constraint']} (satisfied)" for check in model.checks(deduction.witness))
        return (f"Exhaustive constraint search establishes that {model.target} = {value} in every satisfying assignment "
                f"of the formulated model.\nOne satisfying assignment: {witness}.\nConstraint checks:\n{checks}\n\nFINAL: {value}")

    def run(self, generations, population):
        recognized = False
        feedback = ""
        last_result = None
        for attempt in range(2):
            if self.context.exhausted:
                break
            raw = self.propose(feedback)
            self.record("logic_formulate_attempt", raw=raw, detail=f"Attempt {attempt + 1}")
            try:
                model = ConstraintModel.from_json(raw)
            except UnsupportedLogic as error:
                self.record("logic_unsupported", raw=raw, detail=str(error))
                break
            except (ValueError, TypeError, KeyError, OverflowError) as error:
                self.record("logic_rejected", raw=raw, detail=str(error))
                feedback = f"The previous formulation was rejected: {error}. Correct the model."
                continue
            recognized = True
            self.model = model
            valid, verification = self.verify(model)
            if not valid:
                feedback = f"The verifier rejected the previous formulation: {verification}. Correct its transcription."
                continue
            self.record("logic_formulate", raw=json.dumps(model.definition()))
            last_result = solve_constraints(model)
            self.point_evaluations += last_result.nodes
            details = json.dumps({"status": last_result.status, "target": model.target,
                                  "target_values": last_result.target_values, "solutions": last_result.solutions,
                                  "complete": last_result.complete})
            self.record("logic_solve", detail=details, result=last_result)
            if last_result.status == "unique":
                answer = self.render(last_result)
                self.record("logic_result", detail=details, result=last_result, answer=answer)
                return [self.context.checkpoint(1, answer)]
            feedback = (f"Exact search could not certify a unique queried value (status: {last_result.status}). "
                        f"Previous target values found: {last_result.target_values}. "
                        "Review the original clues for a transcription error, including omitted constraints and reversed offsets. "
                        "Do not add unstated constraints.")
        self.record("logic_fallback", detail="No certified finite-domain result")
        if self.context.exhausted:
            status = last_result.status if last_result else "unvalidated formulation"
            return [self.context.checkpoint(1, f"Unable to certify a unique logic answer ({status}) within the budget.", complete=False)]
        fallback = self.semantic_fallback if recognized else self.fallback
        return fallback(self.context, self.problem, generations=generations, population=population)
