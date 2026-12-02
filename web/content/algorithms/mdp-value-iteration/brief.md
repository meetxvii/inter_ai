# MDPs & Value Iteration: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground**: a gridworld (classic 4×3, cliff walk, small maze) with goal +1 and pit −1. Each step is one synchronous Bellman sweep: values (blue +, orange −) spread outward from the goal, and the greedy policy's arrows settle.
- **Controls**: layout, discount γ, slip probability (stochastic moves), living reward per step.
- **Side panel**: largest value change per sweep (log scale) until it falls below 10⁻⁴.
- **Video**: one scene. Value flows backwards from the goal one sweep at a time.
- **Interview focus**: the Bellman optimality equation, γ, value vs policy iteration, contraction and convergence, the living reward's effect on behaviour, MDP vs RL (known vs unknown model).

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: ValuesSpreadOut (Values spreading out from the goal) · WhatChangesThePlan (Same grid, different rules) · LaterIsWorthLess (A reward later is worth less than a reward now).
- **Real-world examples**: Reward design in the real world, Planning under uncertainty, Robot and drone navigation.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
