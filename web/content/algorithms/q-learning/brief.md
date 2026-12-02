# Q-Learning: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground**: the same gridworlds as value iteration, but the agent doesn't know the rules. It acts ε-greedily, one action per step, and updates Q(s, a) from what happens. Squares show max Q, arrows the greedy action (once a square has been visited), the dot is the agent and the line its current episode.
- **Controls**: world, learning rate α, discount γ, exploration ε, slip, seed.
- **Side panel**: return per episode with a moving average; episodes and steps so far.
- **Video**: one scene. An agent's random walk slowly turns into arrows pointing at the goal.
- **Interview focus**: the TD update, off-policy learning, exploration vs exploitation, Q-learning vs SARSA (the cliff), convergence conditions, DQN tricks.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: CliffLearner (Learning the cliff walk by trial and error) · ExploreOrExploit (Your usual restaurant, or the new one?).
- **Real-world examples**: Atari from pixels (2013–2015), Control and resource management, Recommendations as a long game.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
