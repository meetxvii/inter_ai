#!/usr/bin/env bash
# inter_ai task runner: one entry point for running and checking the app.
#
#   ./run.sh              start the dev server (same as ./run.sh dev)
#   ./run.sh setup        install web (pnpm) and python (uv) dependencies
#   ./run.sh dev          dev server with live reload
#   ./run.sh prod         production build + server (what a deploy would serve)
#   ./run.sh check        lint, typecheck, tests, build, python tests
#   ./run.sh render [...] render Manim videos (args go to inter-ai-render, e.g. mlp-backprop -q l)
#   ./run.sh new <slug>   scaffold a new algorithm module (args go to pnpm new:algo)
#
# PORT defaults to 3100 (3000 is often taken). Override: PORT=3200 ./run.sh dev
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEB="$ROOT/web"
PY="$ROOT/python"
PORT="${PORT:-3100}"

say() { printf '\033[1m%s\033[0m\n' "$*"; }
die() { printf '%s\n' "$*" >&2; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "Missing '$1'. $2"; }

usage() { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; }

require_port() {
  if command -v ss >/dev/null 2>&1 && ss -ltn | grep -qE ":${PORT}[[:space:]]"; then
    die "Port $PORT is already in use (maybe inter_ai is already running: http://localhost:$PORT).
Stop that process, or pick another port: PORT=3200 ./run.sh $1"
  fi
}

setup_web() {
  need node "Install Node.js 20+."
  need pnpm "Install pnpm: https://pnpm.io/installation"
  if [ ! -d "$WEB/node_modules" ]; then
    say "Installing web dependencies…"
    (cd "$WEB" && pnpm install)
  fi
}

setup_py() {
  need uv "Install uv: https://docs.astral.sh/uv/getting-started/installation/"
  say "Syncing python environment…"
  (cd "$PY" && uv sync --quiet)
}

cmd="${1:-dev}"
[ $# -gt 0 ] && shift

case "$cmd" in
  setup)
    setup_web
    setup_py
    command -v ffmpeg >/dev/null 2>&1 || echo "Note: ffmpeg is missing; it's only needed to render videos."
    say "Ready. Start the app with ./run.sh"
    ;;
  dev)
    setup_web
    require_port dev
    say "inter_ai dev server: http://localhost:$PORT  (Ctrl+C to stop)"
    cd "$WEB" && exec pnpm dev --port "$PORT"
    ;;
  prod)
    setup_web
    require_port prod
    (cd "$WEB" && pnpm build)
    say "inter_ai production server: http://localhost:$PORT  (Ctrl+C to stop)"
    cd "$WEB" && exec pnpm start --port "$PORT"
    ;;
  check)
    setup_web
    setup_py
    (cd "$WEB" && pnpm lint && pnpm typecheck && pnpm test && pnpm build)
    (cd "$PY" && uv run pytest -q)
    say "All checks passed."
    ;;
  render)
    setup_py
    need ffmpeg "Install ffmpeg (sudo apt install ffmpeg)."
    cd "$PY" && exec uv run inter-ai-render "$@"
    ;;
  new)
    setup_web
    cd "$WEB" && exec pnpm new:algo "$@"
    ;;
  help | -h | --help)
    usage
    ;;
  *)
    usage
    die "Unknown command: $cmd"
    ;;
esac
