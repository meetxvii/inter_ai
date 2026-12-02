import { describe, expect, it } from "vitest";
import { MAPS, presetWalls, solve, type MapName } from "./algo";

describe("A*", () => {
  for (const map of Object.keys(MAPS) as MapName[]) {
    it(`admissible heuristics find the same (optimal) length as Dijkstra on '${map}'`, () => {
      const walls = presetWalls(map);
      const dijkstra = solve({ walls, heuristic: "zero" });
      const man = solve({ walls, heuristic: "manhattan" });
      const euc = solve({ walls, heuristic: "euclidean" });
      expect(man.path!.length).toBe(dijkstra.path!.length);
      expect(euc.path!.length).toBe(dijkstra.path!.length);
      expect(man.expanded).toBeLessThanOrEqual(dijkstra.expanded);
    });
  }

  it("a weighted heuristic expands fewer nodes and never beats the optimum", () => {
    const walls = presetWalls("maze");
    const opt = solve({ walls, heuristic: "manhattan" });
    const w = solve({ walls, heuristic: "weighted" });
    expect(w.expanded).toBeLessThan(opt.expanded);
    expect(w.path!.length).toBeGreaterThanOrEqual(opt.path!.length);
  });

  it("reports failure when the goal is walled off", () => {
    const walls = presetWalls("open");
    const goal = 11 * 22 + 19;
    for (const n of [goal - 1, goal + 1, goal - 22, goal + 22]) walls[n] = true;
    const s = solve({ walls, heuristic: "manhattan" });
    expect(s.path).toBeNull();
    expect(s.exhausted).toBe(true);
  });
});
