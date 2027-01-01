"""Budget-aware dispatch between the formal and semantic ScoutsD solvers."""

import json


ROUTING_TOKENS = 48
ROUTING_FORMAT = {
    "type": "object",
    "properties": {"method": {"enum": ["linear_integer", "finite_domain", "semantic"]}},
    "required": ["method"],
    "additionalProperties": False,
}


def record_route(context, method, *, raw="", detail=""):
    if context.trace is not None:
        context.trace.append({
            "generation": 1, "phase": "routing", "action": "route", "scope": "routing",
            "direction": method, "score": None, "judge_valid": None, "check": raw,
            "detail": detail, "current_score": None, "best_score": None, "answer": "",
            "calls": context.calls, "output_tokens": context.output_tokens,
            "position": "", "origin_position": "", "step_sizes": "", "distance": None,
            "dimensions": "", "dimensions_raw": "", "formulation": "", "validation": "",
            "feasible": None, "objective_value": "", "constraint_values": "", "point_evaluations": 0,
        })


def run_auto(context, problem, *, generations, population, optimization, logic, semantic, direct):
    """Classify the question once, then use an existing solver with the remaining budget."""
    methods = {"linear_integer": optimization, "finite_domain": logic, "semantic": semantic}
    options = {"generations": generations, "population": population}
    if context.exhausted:
        record_route(context, "unavailable", detail="Reasoning budget exhausted")
        return [context.checkpoint(1, "Reasoning budget exhausted.", complete=False)]

    # Reserve a useful answer when the budget cannot support routing and solving.
    if ((context.budget.max_calls is not None and context.budget.max_calls - context.calls == 1) or
            (context.budget.max_output_tokens is not None and
             context.budget.max_output_tokens - context.output_tokens <= ROUTING_TOKENS)):
        record_route(context, "direct", detail="Budget too small for a separate routing call")
        return direct(context, problem, **options)

    raw = context.ask(f"""Choose the appropriate reasoning method for the following question. Do not solve it.
- linear_integer: maximize or minimize an objective using bounded nonnegative whole-number decision variables and linear resource or demand constraints. Example: maximize profit from producing chairs and tables given material and time limits.
- finite_domain: find a specific integer position or value from a finite-domain logical deduction puzzle with ordering, exact gaps, equality, or distinctness clues. Example: five people occupy different positions in a line, and the question asks where one person sits.
- semantic: all other questions, including ordinary arithmetic, general knowledge, and problems that cannot be represented by either formal method above.
Return only JSON with the method.

Question:
{problem}""", temperature=0.0, response_format=ROUTING_FORMAT, num_predict=ROUTING_TOKENS)
    detail = "LLM-selected method"
    try:
        method = json.loads(raw)["method"]
        if method not in methods:
            raise ValueError("Unknown reasoning method")
    except (ValueError, KeyError, TypeError):
        method = "semantic"
        detail = "Invalid routing response; use semantic search"
    record_route(context, method, raw=raw, detail=detail)

    if context.exhausted:
        return [context.checkpoint(1, "Reasoning budget exhausted during method selection.", complete=False)]
    if context.budget.max_calls is not None and context.budget.max_calls - context.calls == 1:
        record_route(context, "direct", detail="One LLM call remains after method selection")
        return direct(context, problem, **options)
    return methods[method](context, problem, **options)
