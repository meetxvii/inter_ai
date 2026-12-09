/**
 * Deterministic demo tools for the tool-calling module. The Python recorder
 * (python/inter_ai/traces/tool_calling.py) mirrors this data, and the live
 * route executes ONLY these: no network, no filesystem, no eval.
 */

export interface DemoToolResult {
  ok: boolean;
  output: string;
}

export interface DemoToolSpec {
  name: string;
  description: string;
  /** JSON-schema (OpenAPI subset) for the arguments. */
  parameters: { type: "object"; properties: Record<string, { type: string; description: string }>; required: string[] };
}

const WEATHER: Record<string, string> = {
  paris: "18°C, light rain",
  tokyo: "24°C, clear",
  cairo: "33°C, sunny",
  lima: "19°C, overcast",
};

const UTC_OFFSET: Record<string, number> = { paris: 1, tokyo: 9, cairo: 2, lima: -5 };

export const DEMO_TOOLS: DemoToolSpec[] = [
  {
    name: "get_weather",
    description: "Current weather for a city. Supported cities: Paris, Tokyo, Cairo, Lima.",
    parameters: { type: "object", properties: { city: { type: "string", description: "City name, e.g. Paris" } }, required: ["city"] },
  },
  {
    name: "get_time",
    description: "Current local time (24 h) for a city. Supported cities: Paris, Tokyo, Cairo, Lima.",
    parameters: { type: "object", properties: { city: { type: "string", description: "City name, e.g. Tokyo" } }, required: ["city"] },
  },
  {
    name: "calculate",
    description: "Evaluate an arithmetic expression using + - * / ( ) and decimals. Use it for any maths instead of guessing.",
    parameters: { type: "object", properties: { expression: { type: "string", description: "e.g. (18 + 24) / 2" } }, required: ["expression"] },
  },
];

/** The fixed "now" every demo uses, so recorded and live runs agree: 12:00 UTC. */
const UTC_HOUR = 12;

/** Tiny recursive-descent arithmetic parser. Never uses eval/Function. */
export function evaluate(expression: string): number {
  const src = expression.replace(/\s+/g, "");
  if (!/^[0-9+\-*/().]+$/.test(src) || src.length > 80) throw new Error("only numbers and + - * / ( ) are allowed");
  let i = 0;
  const peek = () => src[i];
  function number(): number {
    if (peek() === "(") {
      i++;
      const v = sum();
      if (peek() !== ")") throw new Error("missing )");
      i++;
      return v;
    }
    if (peek() === "-") {
      i++;
      return -number();
    }
    const m = /^[0-9]*\.?[0-9]+/.exec(src.slice(i));
    if (!m) throw new Error(`unexpected '${peek() ?? "end"}'`);
    i += m[0].length;
    return Number(m[0]);
  }
  function product(): number {
    let v = number();
    while (peek() === "*" || peek() === "/") {
      const op = src[i++];
      const r = number();
      if (op === "/" && r === 0) throw new Error("division by zero");
      v = op === "*" ? v * r : v / r;
    }
    return v;
  }
  function sum(): number {
    let v = product();
    while (peek() === "+" || peek() === "-") {
      const op = src[i++];
      const r = product();
      v = op === "+" ? v + r : v - r;
    }
    return v;
  }
  const result = sum();
  if (i !== src.length) throw new Error(`unexpected '${peek()}'`);
  return result;
}

export function runDemoTool(name: string, args: Record<string, unknown>): DemoToolResult {
  const city = typeof args.city === "string" ? args.city.trim().toLowerCase() : "";
  switch (name) {
    case "get_weather":
      return city in WEATHER ? { ok: true, output: WEATHER[city] } : { ok: false, output: `Unknown city '${args.city ?? ""}'. Supported: Paris, Tokyo, Cairo, Lima.` };
    case "get_time": {
      if (!(city in UTC_OFFSET)) return { ok: false, output: `Unknown city '${args.city ?? ""}'. Supported: Paris, Tokyo, Cairo, Lima.` };
      const h = (((UTC_HOUR + UTC_OFFSET[city]) % 24) + 24) % 24;
      return { ok: true, output: `${String(h).padStart(2, "0")}:00` };
    }
    case "calculate":
      try {
        const v = evaluate(String(args.expression ?? ""));
        return { ok: true, output: String(Number.isInteger(v) ? v : Number(v.toFixed(6))) };
      } catch (err) {
        return { ok: false, output: `Could not evaluate: ${err instanceof Error ? err.message : String(err)}` };
      }
    default:
      return { ok: false, output: `Unknown tool '${name}'.` };
  }
}
