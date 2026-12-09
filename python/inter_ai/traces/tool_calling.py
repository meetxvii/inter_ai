"""Record the tool-calling module's agent traces against Gemini.

    cd python && uv run --group agents python -m inter_ai.traces.tool_calling

Writes web/content/algorithms/tool-calling/traces.json (committed; the playground
replays it, so the site needs no API key). The key comes from GEMINI_API_KEY or
web/.env.local and is never printed. Tools mirror web/lib/llm/agent/demoTools.ts:
keep the two in sync (the web tests pin the TS side).
"""

from __future__ import annotations

import ast
import json
import operator
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "web" / "content" / "algorithms" / "tool-calling" / "traces.json"

WEATHER = {"paris": "18°C, light rain", "tokyo": "24°C, clear", "cairo": "33°C, sunny", "lima": "19°C, overcast"}
UTC_OFFSET = {"paris": 1, "tokyo": 9, "cairo": 2, "lima": -5}
UTC_HOUR = 12  # fixed "now" so recorded and live runs agree

CITY = {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}}, "required": ["city"]}
TOOLS = {
    "get_weather": ("Current weather for a city. Supported cities: Paris, Tokyo, Cairo, Lima.", CITY),
    "get_time": ("Current local time (24 h) for a city. Supported cities: Paris, Tokyo, Cairo, Lima.", CITY),
    "calculate": (
        "Evaluate an arithmetic expression using + - * / ( ) and decimals. Use it for any maths instead of guessing.",
        {"type": "object", "properties": {"expression": {"type": "string", "description": "e.g. (18 + 24) / 2"}}, "required": ["expression"]},
    ),
}
SYSTEM = "You are a concise assistant. Use the provided tools when they help; never guess facts a tool can provide. Answer in one or two sentences."


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _arith(node: ast.AST) -> float:
    """Evaluate + - * / and unary minus over numbers only (no eval)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_arith(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_arith(node.left), _arith(node.right))
    raise ValueError("unsupported expression")


def run_tool(name: str, args: dict) -> tuple[bool, str]:
    city = str(args.get("city", "")).strip().lower()
    if name == "get_weather":
        return (True, WEATHER[city]) if city in WEATHER else (False, f"Unknown city '{args.get('city', '')}'. Supported: Paris, Tokyo, Cairo, Lima.")
    if name == "get_time":
        if city not in UTC_OFFSET:
            return False, f"Unknown city '{args.get('city', '')}'. Supported: Paris, Tokyo, Cairo, Lima."
        return True, f"{(UTC_HOUR + UTC_OFFSET[city]) % 24:02d}:00"
    if name == "calculate":
        expr = re.sub(r"\s+", "", str(args.get("expression", "")))
        if not re.fullmatch(r"[0-9+\-*/().]{1,80}", expr):
            return False, "Could not evaluate: only numbers and + - * / ( ) are allowed"
        try:
            value = _arith(ast.parse(expr, mode="eval").body)
        except Exception as err:  # noqa: BLE001
            return False, f"Could not evaluate: {err}"
        return True, str(int(value) if float(value).is_integer() else round(value, 6))
    return False, f"Unknown tool '{name}'."


def load_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    env_file = ROOT / "web" / ".env.local"
    if not key and env_file.exists():
        m = re.search(r"^GEMINI_API_KEY=(.+)$", env_file.read_text(), re.M)
        key = m.group(1).strip().strip("'\"") if m else ""
    if not key:
        sys.exit("No GEMINI_API_KEY in the environment or web/.env.local")
    return key


def model_name() -> str:
    return os.environ.get("INTER_AI_TUTOR_MODEL", "").strip() or "gemini-3.8-flash"


def record(client, types, model: str, prompt: str, max_turns: int = 5) -> list[dict]:
    decls = [types.FunctionDeclaration(name=n, description=d, parameters_json_schema=s) for n, (d, s) in TOOLS.items()]
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM,
        tools=[types.Tool(function_declarations=decls)],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    events: list[dict] = [{"type": "user", "text": prompt}]
    contents = [types.Content(role="user", parts=[types.Part(text=prompt)])]
    for turn in range(max_turns):
        t0 = time.time()
        res = client.models.generate_content(model=model, contents=contents, config=config)
        latency = round((time.time() - t0) * 1000)
        calls = [
            {"id": c.id or f"call-{turn}-{i}", "name": c.name, "args": dict(c.args or {})}
            for i, c in enumerate(res.function_calls or [])
        ]
        usage = res.usage_metadata
        ev = {
            "type": "llm_call",
            "model": model,
            "inputTokens": (usage.prompt_token_count or 0) if usage else 0,
            "outputTokens": (usage.candidates_token_count or 0) if usage else 0,
            "latencyMs": latency,
        }
        if calls:
            ev["calls"] = calls
        elif res.text:
            ev["text"] = res.text
        events.append(ev)
        contents.append(res.candidates[0].content)
        if not calls:
            events.append({"type": "final", "text": res.text or ""})
            return events
        parts = []
        for c in calls:
            t1 = time.time()
            ok, out = run_tool(c["name"], c["args"])
            events.append({"type": "tool_result", "callId": c["id"], "name": c["name"], "ok": ok, "output": out, "latencyMs": max(1, round((time.time() - t1) * 1000))})
            parts.append(types.Part.from_function_response(name=c["name"], response={"output": out} if ok else {"error": out}))
        contents.append(types.Content(role="user", parts=parts))
    events.append({"type": "final", "text": f"(stopped after {max_turns} turns without a final answer)"})
    return events


def has_parallel(events: list[dict]) -> bool:
    return any(e["type"] == "llm_call" and len(e.get("calls", [])) > 1 for e in events)


def has_recovery(events: list[dict]) -> bool:
    results = [e for e in events if e["type"] == "tool_result"]
    return any(not r["ok"] for r in results) and results[-1]["ok"] and events[-1]["type"] == "final"


def has_tool_then_answer(events: list[dict]) -> bool:
    return any(e["type"] == "tool_result" and e["ok"] for e in events) and events[-1]["type"] == "final" and not has_parallel(events)


SCENARIOS = [
    ("Happy path: one tool call", "The model needs a fact it cannot know, asks for one tool, reads the result and answers.", "What's the weather in Paris right now?", has_tool_then_answer),
    (
        "Parallel calls, then a calculation",
        "Two independent lookups go out in the same turn; the average needs a third call that depends on both results.",
        "Compare the weather in Tokyo and Cairo, and give me the average of the two temperatures.",
        has_parallel,
    ),
    (
        "Tool error, then recovery",
        "The first call fails because of a misspelt city. The error text goes back to the model, which fixes the argument and retries.",
        "What time is it in Tokio? (sic: I may have misspelt it; use the tool with exactly the spelling I gave first.)",
        has_recovery,
    ),
]


def main() -> None:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=load_key())
    model = model_name()
    traces = []
    for title, note, prompt, good in SCENARIOS:
        for attempt in range(1, 6):
            events = record(client, types, model, prompt)
            if good(events):
                break
            print(f"  [{title}] attempt {attempt} did not show the intended behaviour, retrying")
        else:
            sys.exit(f"Could not record '{title}' after 5 attempts; adjust the prompt.")
        traces.append({"title": title, "note": note, "tools": {n: d for n, (d, _) in TOOLS.items()}, "events": events})
        print(f"recorded: {title} ({len(events)} events)")
    OUT.write_text(json.dumps(traces, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} using {model}")


if __name__ == "__main__":
    main()
