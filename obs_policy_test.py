"""Win rate of a hand-written policy that reads ONLY the observation (checks the new features carry enough info)."""
import sys, numpy as np
import game
from game import Game, Rules, MAX_SPOTS, SPOT_F, MAX_COLORS
from levels import LEVELS
M = MAX_COLORS
def run(lvl, n, use_new):
    wins = 0
    for seed in range(1, n + 1):
        g = Game.generate(seed * 7919, LEVELS[lvl], Rules()); t = 0
        while not g.done and t < 300:
            t += 1
            o = g.observe(); legal = g.legal()
            best, bk = None, None
            for i in range(MAX_SPOTS):
                if not legal[i]: continue
                f = o[i*SPOT_F:(i+1)*SPOT_F]
                if use_new:
                    key = (f[12+M], f[17+M], f[13+M], f[14+M], f[16+M])
                else:
                    key = (f[12+M], f[13+M])
                if bk is None or key > bk: best, bk = i, key
            g.step(best)
        wins += g.won
    return wins / n
for lvl in (5, 6):
    print(f"level {lvl}: old features {run(lvl, 300, False):.0%} | new features {run(lvl, 300, True):.0%}")