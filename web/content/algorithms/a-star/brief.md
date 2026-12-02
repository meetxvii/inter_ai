# A* Search: design brief

Proposed by Claude on 2026-11-23 under the "complete all ML algorithms" goal. **Awaiting the user's review.**

- **Playground**: a 22×14 grid. Click cells to add or remove walls. A* expands one cell per step: explored cells grey, frontier outlined, the current cell ringed, and the final path in blue.
- **Controls**: map preset, heuristic (Manhattan, Euclidean, none = Dijkstra, weighted 3× Manhattan = greedy-ish).
- **Side panel**: nodes expanded and path length for every heuristic on the current map, which shows that admissible heuristics stay optimal and weighted ones trade optimality for speed.
- **Video**: one scene. Dijkstra floods in all directions; A* leans toward the goal.
- **Interview focus**: f = g + h, admissibility and consistency, A* vs Dijkstra vs greedy best-first, data structures, memory.

## Explained simply (2026-12-01)

Plain-language layer (`explain.mdx` + `explain.tsx`), built in the k-means format the user approved on 2026-12-01.

- **Figures**: ThreeSearches (Flood, focus, or rush?) · DrawYourOwnMaze (Draw walls and watch A* re-plan).
- **Real-world examples**: Why games love A*, Route planners, Robots and drones.

## Loss functions & metrics (added 2026-12-01, awaiting the user's review)

`losses.ts` lists the losses/criteria and evaluation metrics with formula, pros and cons; `losslab.tsx` runs this algorithm under each one and scores every result on every metric. Built under a `/goal` without the pairing Q&A. The lab's "Try this" claim was checked against its actual numbers.
