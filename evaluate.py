"""Usage: python evaluate.py --level 3 --n 200
Evaluates the trained model and prints one full game step by step."""
import argparse

from sb3_contrib import MaskablePPO

from parking_env import ParkingGym

ap = argparse.ArgumentParser()
ap.add_argument("--level", type=int, default=3)
ap.add_argument("--n", type=int, default=200)
a = ap.parse_args()

model = MaskablePPO.load("parking_ppo", device="cpu")
env = ParkingGym(level=a.level, curriculum=False, seed=12345)
wins = 0
for ep in range(a.n):
    obs, _ = env.reset()
    done = trunc = False
    while not (done or trunc):
        if ep == 0:
            print(env.render())
        act, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
        if ep == 0:
            print(f"-> tap spot {int(act)}\n")
        obs, _, done, trunc, info = env.step(act)
    wins += info.get("won", False)
print(f"level {a.level}: win rate {wins / a.n:.0%}")
