import { describe, expect, it } from "vitest";
import { emptyBoard, fromString } from "@/lib/games/tictactoe";
import { bestMove, moveValues, search } from "./algo";

describe("minimax & alpha-beta", () => {
  it("perfect play from the empty board is a draw", () => {
    expect(search(emptyBoard(), "minimax").value).toBe(0);
  });

  it("alpha-beta returns the same value with far fewer nodes; ordering helps further", () => {
    const b = emptyBoard();
    const plain = search(b, "minimax");
    const ab = search(b, "alphabeta");
    const ordered = search(b, "ordered");
    expect(ab.value).toBe(plain.value);
    expect(plain.nodes).toBe(549946); // the full tic-tac-toe game tree
    expect(ab.nodes).toBeLessThan(plain.nodes / 10);
    expect(ordered.nodes).toBeLessThan(ab.nodes);
  });

  it("finds the win in one and the forced block", () => {
    expect(bestMove(fromString("XX.OO...."))).toBe(2);
    expect(bestMove(fromString("X.X.O...."))).toBe(1);
    const vals = moveValues(fromString("X.X.O...."));
    expect(vals[1]).toBe(0);
    expect(vals[3]).toBe(-1);
  });
});
