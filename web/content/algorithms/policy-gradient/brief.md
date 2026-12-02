# Policy Gradient (REINFORCE): design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground**: a softmax policy (one logit per square and move) on the gridworld. Each step samples a whole episode, then shifts probability toward actions that were followed by high return. Arrows show action probabilities (length ∝ probability); the line is the last episode.
- **Controls**: world, learning rate, discount, baseline on/off (variance reduction), seed.
- **Side panel**: return per episode and its moving average, plus the spread of returns: the baseline makes learning steadier.
- **Video**: one scene. After a good episode the probabilities of the actions taken grow; after a bad one they shrink.
- **Interview focus**: the policy gradient theorem / log-derivative trick, REINFORCE's variance and baselines, on-policy vs off-policy, actor-critic, PPO, continuous actions, RLHF.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: DoMoreOfWhatWorked (Three ways to open a sales call) · PolicyInTheGrid (Learning a policy in the gridworld).
- **Real-world examples**: Teaching chatbots to be helpful (RLHF), Games and robots, AlphaGo’s policy network.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
