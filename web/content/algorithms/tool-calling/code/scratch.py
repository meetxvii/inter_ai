"""Tool calling from scratch: the loop, with a scripted model so it runs offline.

The "model" here is a stand-in that follows the real protocol: given the conversation,
it either returns a tool call or a final text. Swap it for a real LLM and the loop
around it does not change.
"""

import json

WEATHER = {"paris": "18C, light rain", "tokyo": "24C, clear"}


def get_weather(city: str) -> str:
    key = city.strip().lower()
    if key not in WEATHER:
        raise ValueError(f"Unknown city '{city}'. Supported: Paris, Tokyo.")
    return WEATHER[key]


TOOLS = {"get_weather": get_weather}


def scripted_model(messages: list[dict]) -> dict:
    """Returns {"call": {...}} or {"text": ...}. Misspells the city once to show recovery."""
    last = messages[-1]
    if last["role"] == "user":
        return {"call": {"name": "get_weather", "args": {"city": "Pariss"}}}
    if last["role"] == "tool" and last["is_error"]:
        return {"call": {"name": "get_weather", "args": {"city": "Paris"}}}
    return {"text": f"Paris right now: {last['content']}."}


def run(prompt: str, max_turns: int = 4) -> list[dict]:
    messages = [{"role": "user", "content": prompt}]
    for _ in range(max_turns):
        reply = scripted_model(messages)
        if "text" in reply:
            messages.append({"role": "assistant", "content": reply["text"]})
            return messages
        call = reply["call"]
        messages.append({"role": "assistant", "content": json.dumps(call)})
        try:
            result, is_error = TOOLS[call["name"]](**call["args"]), False
        except Exception as err:  # errors go back to the model as text
            result, is_error = str(err), True
        messages.append({"role": "tool", "content": result, "is_error": is_error})
    messages.append({"role": "assistant", "content": "(stopped: turn cap reached)"})
    return messages


if __name__ == "__main__":
    transcript = run("What's the weather in Paris?")
    for m in transcript:
        print(f"{m['role']:>9}: {m['content']}")
    assert transcript[-1]["content"] == "Paris right now: 18C, light rain."
    assert any(m.get("is_error") for m in transcript), "the first call should have failed"
    capped = run("loop forever", max_turns=1)
    assert capped[-1]["content"].startswith("(stopped")
