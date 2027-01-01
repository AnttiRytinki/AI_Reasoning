"""Deterministic extraction of explicitly claimed integer answers."""

import re


def strict_integer(answer):
    lines = answer.strip().splitlines()
    if not lines:
        return None
    pattern = r"(?:FINAL:\s*)?([+-]?[0-9]+)" if len(lines) == 1 else r"FINAL:\s*([+-]?[0-9]+)"
    match = re.fullmatch(pattern, lines[-1].strip(), flags=re.IGNORECASE)
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            pass
    return None


def undecorate(text):
    text = text.strip()
    for left, right in (("**", "**"), ("__", "__"), ("`", "`"), ("$", "$"),
                        (r"\(", r"\)"), (r"\boxed{", "}")):
        if text.startswith(left) and text.endswith(right):
            return text[len(left):-len(right)].strip()
    return text


def tolerant_integer(answer):
    """Accept clear formatting variations of a final claim, without solving it."""
    strict = strict_integer(answer)
    if strict is not None:
        return strict
    lines = answer.strip().splitlines()
    if not lines:
        return None
    line = undecorate(lines[-1])
    label = re.match(r"(?i)(?:\*\*final(?: answer)?:\*\*|__final(?: answer)?:__|final(?: answer)?:)\s*", line)
    if label:
        value = undecorate(line[label.end():])
        if "=" in value:
            expression, result = value.rsplit("=", 1)
            if not re.fullmatch(r"[0-9\s+*/()\-−×÷=,]+", expression):
                return None
            value = undecorate(result)
    elif len(lines) == 1 or lines[-1].strip().startswith(r"\boxed{"):
        value = line
    else:
        return None
    if re.fullmatch(r"[+\-−]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)", value):
        try:
            return int(value.replace("−", "-").replace(",", ""))
        except ValueError:
            pass
    return None
