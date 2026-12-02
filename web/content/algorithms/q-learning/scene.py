"""Explainer for Q-learning. Render: ./run.sh render q-learning"""

import numpy as np

import inter_ai  # noqa: F401
from inter_ai import style
from manim import DOWN, LEFT, UP, Dot, FadeIn, FadeOut, Scene, Square, Text, VGroup

GRID = ["S....", ".##..", "....G"]
ARROWS = ["↑", "→", "↓", "←"]


def caption(text, color=style.SOFT):
    return Text(text, font=style.FONT, color=color).scale(0.42).to_edge(DOWN, buff=0.45)


class TrialAndError(Scene):
    def construct(self):
        style.apply(self)
        self.add(Text("Learning by trial and error", font=style.FONT, color=style.FOREGROUND, weight="BOLD").scale(0.55).to_corner(UP + LEFT, buff=0.5))
        R, C, size = 3, 5, 1.1
        pos = lambda s: [(s[1] - C / 2 + 0.5) * size, (R / 2 - s[0] - 0.5) * size + 0.3, 0]
        self.play(FadeIn(VGroup(*[Square(size, stroke_color=style.RULE, fill_color=style.FOREGROUND if GRID[r][c] == "#" else style.BACKGROUND, fill_opacity=1).move_to(pos((r, c))) for r in range(R) for c in range(C)])))
        rng = np.random.default_rng(0)
        Q = np.zeros((R, C, 4))
        moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]

        def step(s, a):
            n = (s[0] + moves[a][0], s[1] + moves[a][1])
            return s if not (0 <= n[0] < R and 0 <= n[1] < C) or GRID[n[0]][n[1]] == "#" else n

        agent = Dot(pos((0, 0)), radius=0.15, color=style.FOREGROUND)
        cap = caption("The agent doesn't know the rules. It tries moves and remembers what happened")
        self.play(FadeIn(agent), FadeIn(cap))
        arrows = VGroup()
        for episode in range(60):
            s = (0, 0)
            for t in range(40):
                a = rng.integers(4) if rng.random() < 0.3 else int(np.argmax(Q[s]))
                n = step(s, a)
                done = GRID[n[0]][n[1]] == "G"
                Q[s][a] += 0.5 * ((1 if done else -0.02) + (0 if done else 0.9 * Q[n].max()) - Q[s][a])
                if episode == 0 and t < 10:
                    self.play(agent.animate.move_to(pos(n)), run_time=0.18)
                s = n
                if done:
                    break
            if episode in (5, 20, 59):
                new_arrows = VGroup(*[Text(ARROWS[int(np.argmax(Q[r, c]))], font=style.FONT, color=style.POSITIVE).scale(0.55).move_to(pos((r, c))) for r in range(R) for c in range(C) if GRID[r][c] not in "#G" and Q[r, c].any()])
                if episode == 5:
                    new = caption("Each move updates Q(s, a) toward reward + best value of the next square", style.POSITIVE)
                    self.play(FadeOut(cap), FadeIn(new))
                    cap = new
                self.play(FadeOut(arrows), FadeIn(new_arrows), run_time=0.8)
                arrows = new_arrows
        self.play(FadeOut(cap), FadeIn(caption("After enough episodes, the greedy arrows lead to the goal")))
        self.wait(2.5)
