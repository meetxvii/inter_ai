# inter_ai

An interactive platform for learning AI algorithms, from classic ML to deep learning, generative models, RL and search. Each algorithm page has a live playground, Manim/ManimML explainer videos, code (from scratch and with libraries), a cheat sheet and interview questions.


## Run it

Needs Node 20+, pnpm and, for videos and Python checks, uv + ffmpeg (cairo/pango for Manim; LaTeX optional).

```bash
./run.sh setup     # first time: install web + python dependencies
./run.sh           # dev server with live reload → http://localhost:3100
```

| Command | What it does |
|---|---|
| `./run.sh dev` | Dev server with live reload (default command) |
| `./run.sh prod` | Production build, then serve it |
| `./run.sh check` | Lint, typecheck, Vitest, production build, pytest |
| `./run.sh render [slug…] [-q l\|m\|h]` | Render Manim videos into `web/public/media/` (cached, so unchanged scenes are skipped) |
| `./run.sh new <slug>` | Scaffold a new algorithm module |

The port defaults to 3100: `PORT=3200 ./run.sh dev` to change it. The dev server also works from other devices at this machine's LAN or VPN address (allowed automatically in `web/next.config.ts`); for any other hostname, set `INTER_AI_DEV_ORIGINS=my-host.example ./run.sh dev`. Next.js allows one dev server per project, so stop a running one before starting another.
