# Tool Calling: design brief

Pilot of the `llms-agents` family. The plan (including this brief) was approved by the user on 2026-12-09; the visuals below were built from it. Cheat sheet, Q&A, MCQs and code snippets are drafts awaiting the user's review.

- **Playground**: replays an agent run step by step. Left: source (Recorded, no key / Live Gemini), scenario, and in Live mode a prompt, tool toggles with editable descriptions and a turn cap. Centre: the context window the model would see next turn (growing message stack with a token bar) and run stats. Right: trace timeline and the tool schemas offered.
- **Step granularity**: one trace event per step (user message, model turn, each tool result, final answer). Parallel calls show as two pending results that clear one by one.
- **Recorded traces**: three scenarios (happy path, parallel calls then a dependent calculation, tool error then recovery). **Currently scripted examples** written in the recorder's format, because no GEMINI_API_KEY was active; run `uv run --group agents python -m inter_ai.traces.tool_calling` to replace them with real Gemini recordings.
- **Live mode**: `POST /api/llm` runs the loop server-side with only the allowlisted demo tools and a turn cap, and returns a trace that replays like the recorded ones.
- **Explainer video (~75 s, three scenes)**: ToolCallLoop (prompt, request, result, answer), ParallelCalls (independent vs dependent calls), ErrorRecovery (error text, retry, turn cap).
- **Loss lab**: the "loss" is the tool-description style. A deterministic toy router (word overlap, not an LLM) picks tools for 12 fixed requests under four description styles; metrics are right-call rate, wrong-tool rate, missed-call rate and schema tokens.
- **Math depth**: one cost equation (input tokens grow with every turn). No derivations.
- **Interview focus**: the model never executes tools; descriptions as prompts; errors as results; parallel vs dependent calls; turn caps; cost growth; prompt injection via results; idempotency; evaluating a tool set.
