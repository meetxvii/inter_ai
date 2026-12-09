# requires: GEMINI_API_KEY
"""Tool calling with the Gemini SDK (google-genai). Needs GEMINI_API_KEY; pytest skips it without one."""

import os

from google.genai import Client, types


def get_weather(city: str) -> str:
    """Current weather for a city. Supported cities: Paris, Tokyo."""
    data = {"paris": "18C, light rain", "tokyo": "24C, clear"}
    if city.strip().lower() not in data:
        return f"Unknown city '{city}'. Supported: Paris, Tokyo."
    return data[city.strip().lower()]


client = Client(api_key=os.environ["GEMINI_API_KEY"])
response = client.models.generate_content(
    model=os.environ.get("INTER_AI_TUTOR_MODEL", "gemini-3.8-flash"),
    contents="What's the weather in Paris?",
    # The SDK runs the loop for you here: it calls get_weather and sends the result back.
    # To see each step (and to cap turns yourself), disable it as in inter_ai/traces/tool_calling.py.
    config=types.GenerateContentConfig(tools=[get_weather]),
)
print(response.text)
