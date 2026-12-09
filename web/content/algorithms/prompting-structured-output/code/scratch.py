"""Structured output from scratch: validate against a schema, tolerate cosmetic wrappers, retry with feedback."""

import json
import re

SCHEMA = {
    "name": {"type": str, "required": True},
    "age": {"type": int, "required": True, "min": 0, "max": 130},
    "role": {"type": str, "required": True, "enum": ["engineer", "designer", "manager"]},
}


def validate(obj) -> list[str]:
    if not isinstance(obj, dict):
        return ["$: expected an object"]
    errors = []
    for key, rule in SCHEMA.items():
        if key not in obj:
            errors.append(f"$.{key}: is required")
            continue
        v = obj[key]
        if not isinstance(v, rule["type"]) or isinstance(v, bool):
            errors.append(f"$.{key}: expected {rule['type'].__name__}, got {type(v).__name__}")
        elif "enum" in rule and v not in rule["enum"]:
            errors.append(f"$.{key}: must be one of {rule['enum']}")
        elif "min" in rule and not rule["min"] <= v <= rule["max"]:
            errors.append(f"$.{key}: must be between {rule['min']} and {rule['max']}")
    errors += [f"$.{k}: is not allowed" for k in obj if k not in SCHEMA]
    return errors


def parse_loose(text: str):
    """Strip a markdown fence and prose around the object. Never changes values."""
    t = text.strip()
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", t, re.S | re.I)
    if m:
        t = m.group(1)
    start, end = t.find("{"), t.rfind("}")
    if start >= 0 and end > start:
        t = t[start : end + 1]
    return json.loads(t)


def run(script: list[str], retries: int):
    """`script` stands in for the model: one reply per attempt."""
    calls = 0
    for i in range(retries + 1):
        reply = script[min(i, len(script) - 1)]
        calls += 1
        try:
            errors = validate(parse_loose(reply))
        except json.JSONDecodeError as err:
            errors = [f"$: not valid JSON ({err.msg})"]
        if not errors:
            return parse_loose(reply), calls
        # A real loop would send this back with the failed reply; the scripted model ignores it.
        feedback = "Fix these and answer with JSON only:\n" + "\n".join(f"- {e}" for e in errors)
        assert feedback.startswith("Fix these")
    return None, calls


good = '{"name": "Priya Raman", "age": 34, "role": "designer"}'
fenced = "```json\n" + good + "\n```"
wrong_type = good.replace("34", '"34"')

assert run([good], 0) == (json.loads(good), 1)
assert run([fenced], 0)[0] is not None  # cosmetic wrapper repaired with no retry
assert run([wrong_type], 0)[0] is None  # fail closed: schema catches the type error
assert run([wrong_type, good], 1) == (json.loads(good), 2)  # retry with feedback fixes it
assert run(['{"name": "A", "age": 3, "role": "UX designer"}'], 3) == (None, 4)  # cap reached: error, not bad data
assert validate({"name": "A", "age": 3, "role": "engineer", "extra": 1}) == ["$.extra: is not allowed"]
print("ok")
