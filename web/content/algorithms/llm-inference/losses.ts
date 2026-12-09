import { defineLosses } from "@/lib/content/types";

// Inference has no training loss. The "objective" is the serving policy; the metrics say what it costs.
export default defineLosses({
  intro:
    "Serving an LLM is a resource problem, not a learning problem. The **serving policy** (cache or not, how big the cached values are, what is shared between requests) decides how much compute and memory one request uses, and so how many requests a GPU can serve.",
  tryThis:
    "Compare the first two rows. Without a cache one request runs 259,900 tokens through the network; with it, 1,399 (186× fewer), and attention pairs fall from 169M to 1M. But the cache now costs memory: 29 requests fit in 20 GiB. Each later row attacks that: grouped-query attention gives 117, int8 values 234, and sharing the system prompt across requests 816.",
  groups: [
    {
      title: "Serving policies",
      kind: "objective",
      entries: [
        { id: "no-cache", name: "No KV cache", formula: "$\\text{work} \\sim \\sum_{t} (P + t) \\sim GP + G^2/2$", what: "Recompute keys and values for the whole context on every new token. Simple, and quadratic in total work.", pros: ["No cache memory", "Trivial to implement"], cons: ["Cost explodes with output length", "Almost never used in production"] },
        { id: "kv-cache", name: "KV cache", formula: "$\\text{work} \\sim P + G, \\quad \\text{memory} \\sim 2LHd \\cdot n$", what: "Store each token's keys and values once and reuse them. Each new token computes one position and reads the rest from memory.", pros: ["Linear work in generated tokens", "Standard in every serving stack"], cons: ["Memory grows with context length and batch", "Decoding becomes memory-bandwidth bound"], standard: true },
        { id: "gqa", name: "Grouped-query attention", formula: "$\\text{bytes/token} = 2 L \\, H_{kv} \\, d \\, b$", what: "Many query heads share a few key/value heads, so the cache shrinks by the sharing factor (4× here). Built into the model architecture.", pros: ["Cuts cache size and bandwidth", "Little quality loss when trained that way"], cons: ["Must be chosen at training time", "Slightly less expressive than full multi-head"] },
        { id: "kv-quant", name: "Quantised KV values", formula: "$b: 2 \\to 1 \\text{ byte}$", what: "Store cached keys and values in int8 (or lower) instead of fp16. Halves the cache again.", pros: ["Roughly 2× more requests per GPU", "Works on an existing model"], cons: ["Small accuracy loss, worse at long contexts", "Needs dequantisation in the kernel"] },
        { id: "prefix-cache", name: "Shared-prefix caching", formula: "$\\text{work} \\sim U + G$ instead of $S + U + G$", what: "Requests that start with the same system prompt or document reuse its cached keys and values, so only the new part is computed.", pros: ["Big savings for agents with long fixed prompts", "Cuts time-to-first-token"], cons: ["Only helps when the prefix is identical, token for token", "Needs cache eviction and routing"] },
      ],
    },
    {
      title: "Serving metrics",
      kind: "metric",
      entries: [
        { id: "tokens-computed", name: "Tokens computed per request", formula: "$\\sum_{\\text{passes}} \\#\\text{tokens run through the network}$", what: "How much forward-pass work a request needs. Prefill reads the prompt in parallel; each decode step adds one token.", pros: ["Directly proportional to compute cost"], cons: ["Ignores memory traffic, which dominates decoding"] },
        { id: "kv-bytes", name: "KV bytes per token", formula: "$2 \\cdot L \\cdot H_{kv} \\cdot d \\cdot b$", what: "Cache memory per token across all layers: keys and values (2), layers, KV heads, head size, bytes per value.", pros: ["Predicts memory exactly", "Shows which architecture choices matter"], cons: ["Needs the model's configuration"], standard: true },
        { id: "capacity", name: "Concurrent requests per GPU", formula: "$\\left\\lfloor \\dfrac{M_{\\text{cache}}}{n \\cdot \\text{bytes/token}} \\right\\rfloor$", what: "How many sequences fit in the cache budget at once. Higher means higher throughput and lower cost per token.", pros: ["Connects memory to money"], cons: ["Assumes equal lengths; real traffic varies (hence paged caches)"] },
        { id: "ttft", name: "Time to first token", formula: "$\\text{TTFT} \\approx \\text{queue} + \\text{prefill}(P)$", what: "How long the user waits for the first word. Dominated by prefill, so long prompts and missing prefix caches hurt it most.", pros: ["Matches how latency feels"], cons: ["Depends on load and batching"] },
        { id: "throughput", name: "Decode throughput (tokens/s)", formula: "$\\frac{\\#\\text{generated tokens}}{\\text{seconds}}$", what: "Tokens produced per second, per user or across the whole GPU. Batching raises total throughput while slowing each user slightly.", pros: ["Measures capacity and speed together"], cons: ["Per-user and aggregate numbers tell different stories"] },
      ],
    },
  ],
});
