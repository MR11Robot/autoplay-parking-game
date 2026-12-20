"""Usage: python smoke_test.py
Random play on every level, to see how hard each level is before training. Does not need gymnasium."""
import random

import numpy as np
from game import Game, Rules
from levels import LEVELS

rng = random.Random(0)
for lv, p in enumerate(LEVELS):
    wins, N = 0, 300
    for s in range(N):
        g = Game.generate(lv * 10_000 + s, p, Rules())
        while not g.done:
            legal = np.flatnonzero(g.legal())
            if len(legal) == 0:
                break
            g.step(int(rng.choice(list(legal))))
        wins += g.won
    print(f"level {lv}: random win rate = {wins / N:.0%}")
