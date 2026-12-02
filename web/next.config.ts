import type { NextConfig } from "next";
import createMDX from "@next/mdx";
import { execFileSync } from "node:child_process";
import { hostname, networkInterfaces } from "node:os";

/**
 * Dev-only: Next blocks its client scripts and hot-reload socket for any origin
 * other than localhost, so opening the dev server at a LAN/VPN address
 * (e.g. http://192.168.0.4:3100) renders HTML but nothing is interactive.
 * Allow this machine's own addresses (Docker bridges skipped) and names (hostname,
 * hostname.local, its Tailscale MagicDNS name), plus any extra hostnames in
 * INTER_AI_DEV_ORIGINS (comma-separated). Production is unaffected.
 */
function devOrigins(): string[] {
  const own = Object.entries(networkInterfaces())
    .filter(([name]) => !/^(docker|br-|veth|virbr)/.test(name))
    .flatMap(([, addrs]) => addrs ?? [])
    .filter((a) => a.family === "IPv4" && !a.internal)
    .map((a) => a.address);
  const host = hostname();
  const names = [host, `${host}.local`, tailscaleName()].filter((n): n is string => Boolean(n));
  const extra = (process.env.INTER_AI_DEV_ORIGINS ?? "").split(",").map((s) => s.trim()).filter(Boolean);
  return [...new Set([...own, ...names, ...extra])];
}

/** This machine's MagicDNS name (e.g. box.tailnet.ts.net), if Tailscale is installed and up. */
function tailscaleName(): string | null {
  try {
    const out = execFileSync("tailscale", ["status", "--self", "--json"], { timeout: 1500, stdio: ["ignore", "pipe", "ignore"] });
    const name: unknown = JSON.parse(out.toString()).Self?.DNSName;
    return typeof name === "string" && name ? name.replace(/\.$/, "") : null;
  } catch {
    return null;
  }
}

const nextConfig: NextConfig = {
  allowedDevOrigins: devOrigins(),
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

// Turbopack needs plugins as strings (options must be serialisable).
const withMDX = createMDX({
  options: {
    remarkPlugins: ["remark-gfm", "remark-math"],
    rehypePlugins: [["rehype-katex", { strict: false, throwOnError: false }]],
  },
});

export default withMDX(nextConfig);
