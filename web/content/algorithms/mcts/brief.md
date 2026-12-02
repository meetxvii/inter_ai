# Monte Carlo Tree Search: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground**: tic-tac-toe positions. Each step is one MCTS iteration: **select** down the tree with UCT, **expand** one new move, **simulate** a random playout, **backpropagate** the result. The board shows each move's visit count and win rate; the move MCTS would play is ringed. A line reads out the last iteration's path and playout result.
- **Controls**: position, exploration constant c, seed; "play MCTS's move" advances the game.
- **Side panel**: visits per root move over iterations, and whether MCTS's choice matches the exact minimax answer yet.
- **Video**: one scene walking through the four phases of one iteration.
- **Interview focus**: the four phases, UCT/UCB1 and exploration vs exploitation, why random playouts work, anytime behaviour, AlphaZero's value/policy networks, MCTS vs minimax.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: RandomPlayouts (Judging moves by playing randomly to the end) · TreeSearchGrows (Monte Carlo tree search, live).
- **Real-world examples**: Move 37, Games, Planning and design.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
