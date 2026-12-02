# Minimax & Alpha-Beta: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground**: tic-tac-toe. You play; the computer answers with minimax. Every empty cell shows its exact value for the player to move (win/draw/loss), and a table compares nodes searched by plain minimax, alpha-beta, and alpha-beta with move ordering for the current position.
- **No steps**: you play moves (or load a puzzle); everything is solved exactly each turn.
- **Controls**: puzzle presets, who moves first, "let the computer move", undo.
- **Video**: one scene. Values back up a small game tree (max, min, max), and alpha-beta crosses out a branch it doesn't need.
- **Interview focus**: the minimax principle, alpha-beta's bounds and best-case b^(d/2), move ordering, depth limits and evaluation functions, horizon effect, transposition tables, minimax vs MCTS.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: PlayPerfectOpponent (Play against a perfect opponent) · HowMuchPruningSaves (How many positions does it look at?).
- **Real-world examples**: Deep Blue vs Kasparov (1997), Game AI, Worst-case planning.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
