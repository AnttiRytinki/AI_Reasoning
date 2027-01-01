"""Held-out arithmetic, logic and bounded integer optimization problems."""

from dataclasses import dataclass
from itertools import permutations, product
import json
import random

from answer_parsing import tolerant_integer
from reasoning import ANSWER_FORMAT


@dataclass(frozen=True)
class ChallengeProblem:
    id: str
    question: str
    expected: int
    family: str
    difficulty: str
    metadata: str


def make_problem(family, seed, index, difficulty, question, expected, metadata):
    return ChallengeProblem(f"{family}-{seed}-{index + 1:02d}", question, expected,
                            family, difficulty, json.dumps(metadata, sort_keys=True))


class ChallengeArithmetic:
    answer_format = ANSWER_FORMAT
    parse_answer = staticmethod(tolerant_integer)

    @staticmethod
    def generate(count, seed):
        rng = random.Random(seed)
        problems = []
        seen = set()
        for index in range(count):
            hard = index >= (count + 1) // 2
            while True:
                a, b, c, d, e = (rng.randint(2, 99) for _ in range(5))
                if hard:
                    operation = rng.randrange(4)
                    if operation == 0:
                        expression, expected = f"({a} + {b}) * ({c} - {d}) + {e}", (a + b) * (c - d) + e
                    elif operation == 1:
                        expression, expected = f"{a} * ({b} - {c}) - ({d} + {e})", a * (b - c) - (d + e)
                    elif operation == 2:
                        expression, expected = f"({a} * {b} - {c}) * ({d} + {e})", (a * b - c) * (d + e)
                    else:
                        expression, expected = f"{a} - {b} * ({c} + {d}) + {e}", a - b * (c + d) + e
                else:
                    operation = rng.randrange(4)
                    if operation == 0:
                        expression, expected = f"({a} + {b}) * {c}", (a + b) * c
                    elif operation == 1:
                        expression, expected = f"{a} * {b} - {c}", a * b - c
                    elif operation == 2:
                        expression, expected = f"{a} - {b} * {c}", a - b * c
                    else:
                        expression, expected = f"({a} - {b}) * {c}", (a - b) * c
                if expression not in seen:
                    seen.add(expression)
                    break
            problems.append(make_problem("arithmetic", seed, index, "hard" if hard else "standard",
                                         f"Calculate {expression} exactly.", expected, {"expression": expression}))
        return problems


def respects_clue(order, clue):
    kind, first, second, gap = clue
    positions = {name: index + 1 for index, name in enumerate(order)}
    if kind == "before":
        return positions[first] < positions[second]
    if kind == "gap":
        return positions[second] - positions[first] == gap
    return positions[first] == gap


def describe_clue(clue):
    kind, first, second, gap = clue
    if kind == "before":
        return f"{first} is somewhere before {second}."
    if kind == "gap":
        if gap == 1:
            return f"{first} is immediately before {second}."
        return f"{second} is exactly {gap} positions after {first}."
    return f"{first} occupies position {gap}."


class ChallengeLogic:
    answer_format = ANSWER_FORMAT
    parse_answer = staticmethod(tolerant_integer)

    @staticmethod
    def generate(count, seed):
        rng = random.Random(seed)
        problems = []
        seen = set()
        for index in range(count):
            hard = index >= (count + 1) // 2
            names = ("Ada", "Ben", "Cora", "Dan", "Eva")[:5 if hard else 4]
            while True:
                secret = rng.sample(names, len(names))
                target = rng.choice(names)
                pool = []
                for left, first in enumerate(secret):
                    for right in range(left + 1, len(secret)):
                        second = secret[right]
                        pool.append(("before", first, second, 0))
                        pool.append(("gap", first, second, right - left))
                    if first != target:
                        pool.append(("position", first, "", left + 1))
                rng.shuffle(pool)
                candidates = list(permutations(names))
                clues = []
                for clue in pool:
                    remaining = [order for order in candidates if respects_clue(order, clue)]
                    if len(remaining) < len(candidates):
                        candidates = remaining
                        clues.append(clue)
                    if len(candidates) == 1:
                        break
                # The full set of possible orders independently establishes uniqueness.
                assert len(candidates) == 1
                question = (f"There are {len(names)} people, {', '.join(names)}, in a line. Each person occupies a different "
                            f"position from 1 to {len(names)}, numbered from left to right.\n"
                            + "\n".join(f"- {describe_clue(clue)}" for clue in clues)
                            + f"\nExactly which numbered position does {target} occupy?")
                if question not in seen:
                    seen.add(question)
                    break
            expected = candidates[0].index(target) + 1
            problems.append(make_problem("logic", seed, index, "hard" if hard else "standard", question, expected,
                                         {"people": names, "clues": clues, "target": target,
                                          "solutions": len(candidates)}))
        return problems


def dot(coefficients, values):
    return sum(coefficient * value for coefficient, value in zip(coefficients, values))


def feasible(values, constraints):
    for constraint in constraints:
        lhs = dot(constraint["coefficients"], values)
        rhs = constraint["rhs"]
        if constraint["relation"] == "<=" and lhs > rhs:
            return False
        if constraint["relation"] == ">=" and lhs < rhs:
            return False
    return all(type(value) is int and value >= 0 for value in values)


class ChallengeOptimization:
    answer_format = ANSWER_FORMAT
    parse_answer = staticmethod(tolerant_integer)

    @staticmethod
    def generate(count, seed):
        rng = random.Random(seed)
        problems = []
        seen = set()
        for index in range(count):
            hard = index >= (count + 1) // 2
            names = ("x", "y", "z")[:3 if hard else 2]
            sense = "maximize" if index % 2 == 0 else "minimize"
            while True:
                coefficients = [[rng.randint(2, 5) for _ in names] for _ in range(2)]
                resources = [rng.randint(12, 24) for _ in range(2)]
                objective = [rng.randint(5, 28) for _ in names]
                constraints = [{"coefficients": coefficients[row], "relation": "<=", "rhs": resources[row]}
                               for row in range(2)]
                bounds = [min(resources[row] // coefficients[row][axis] for row in range(2))
                          for axis in range(len(names))]
                grid = list(product(*(range(bound + 1) for bound in bounds)))
                if sense == "minimize":
                    requirement = rng.randint(2, 4)
                    constraints.append({"coefficients": [1] * len(names), "relation": ">=", "rhs": requirement})
                choices = [(dot(objective, values), values) for values in grid if feasible(values, constraints)]
                if not choices:
                    continue
                optimum = (max if sense == "maximize" else min)(value for value, _ in choices)
                optimal = [values for value, values in choices if value == optimum]
                objective_name = "profit" if sense == "maximize" else "cost"
                target = "maximum" if sense == "maximize" else "minimum"
                row_descriptions = [f"- Each unit of {name} uses {coefficients[0][i]} units of material and "
                                    f"{coefficients[1][i]} hours of work, and has {objective_name} {objective[i]}."
                                    for i, name in enumerate(names)]
                demand = (f"\nAt least {requirement} whole units in total must be produced."
                          if sense == "minimize" else "")
                question = (f"A workshop produces items {', '.join(names)} in nonnegative whole-number quantities. "
                            f"Use {', '.join(names)} as the decision variable names.\n"
                            + "\n".join(row_descriptions)
                            + f"\nThere are at most {resources[0]} units of material and {resources[1]} hours of work available."
                            + demand + f"\nWhat is the {target} total {objective_name} attainable? "
                            "Give the item quantities in your explanation and the integer objective value on the final line.")
                if question not in seen:
                    seen.add(question)
                    break
            problems.append(make_problem("optimization", seed, index, "hard" if hard else "standard", question, optimum,
                                         {"variables": names, "constraints": constraints, "objective": objective,
                                          "sense": sense, "bounds": bounds, "grid_points": len(grid),
                                          "optimal_assignments": optimal}))
        return problems


class ChallengeMixed:
    answer_format = ANSWER_FORMAT
    parse_answer = staticmethod(tolerant_integer)

    @staticmethod
    def generate(count, seed):
        rng = random.Random(seed)
        families = [ChallengeArithmetic, ChallengeLogic, ChallengeOptimization]
        rng.shuffle(families)
        per_family, remainder = divmod(count, len(families))
        problems = []
        for index, generator in enumerate(families):
            problems.extend(generator.generate(per_family + (index < remainder), seed))
        rng.shuffle(problems)
        return problems


CHALLENGE_GENERATORS = {"challenge_arithmetic": ChallengeArithmetic, "challenge_logic": ChallengeLogic,
                        "challenge_optimization": ChallengeOptimization, "challenge_mixed": ChallengeMixed}
