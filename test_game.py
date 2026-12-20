"""Usage: python test_game.py
Sanity checks for the simulator. Does not need gymnasium."""
import random
import time

import numpy as np
from game import OBS_DIM, GenParams, Game

HARD = GenParams(w=9, h=9, n_spots=18, n_colors=7, n_garages=3, garage_depth=3,
                 hidden_prob=0.25, big_prob=0.3)

# 1) The reference solution must always win
for seed in range(300):
    for p in (GenParams(), HARD):
        g = Game.generate(seed, p)
        assert len(g.solution) == g.total_cars, f"seed {seed}: solution does not cover all cars"
        for a in g.solution:
            assert g.legal()[a], f"seed {seed}: reference move not legal\n{g.render()}"
            g.step(a)
        assert g.won, f"seed {seed} was not won\n{g.render()}"
print("OK: reference solution wins on 600 generated levels")

# 2) Random play always terminates and observations are valid
rng, wins, N, steps = random.Random(7), 0, 300, 0
t0 = time.time()
for seed in range(N):
    g = Game.generate(seed, HARD)
    while not g.done:
        legal = np.flatnonzero(g.legal())
        if len(legal) == 0:
            break
        g.step(int(rng.choice(list(legal))))
        o = g.observe()
        assert o.shape == (OBS_DIM,) and np.isfinite(o).all()
        steps += 1
    assert g.done
    wins += g.won
dt = time.time() - t0
print(f"OK: random win rate on the hard level = {wins}/{N}")
print(f"Speed (step + observe + legal): {steps / dt:,.0f} steps/sec on one core")

# 3) Sample level
print(Game.generate(3, HARD).render())
