"""MaskablePPO training with curriculum.

Usage:
  python train.py --steps 5000000                         # fresh start
  python train.py --resume --start-level 3 --steps 5000000  # continue from parking_ppo.zip

With --resume, --steps means ADDITIONAL steps on top of the saved model.
"""
import argparse
import os
from collections import deque

from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

from parking_env import ParkingGym

MODEL_PATH = "parking_ppo"

# Win rate of a purely random player on each level (measured with smoke_test.py)
RANDOM_BASELINE = {0: 1.00, 1: 0.92, 2: 0.75, 3: 0.43, 4: 0.09, 5: 0.01, 6: 0.00}


class Progress(BaseCallback):
    """Prints one readable line: AI win rate vs random win rate on the current level."""

    def __init__(self, every=50_000):
        super().__init__()
        self.every, self.last = every, 0
        self.wins = {}  # level -> last 200 results

    def _on_training_start(self):
        self.last = self.num_timesteps

    def _on_step(self):
        for info in self.locals["infos"]:
            if info.get("episode_end"):
                self.wins.setdefault(info["level"], deque(maxlen=200)).append(info["won"])
        if self.num_timesteps - self.last >= self.every and self.wins:
            self.last = self.num_timesteps
            level = max(self.wins)
            results = self.wins[level]
            if len(results) < 30:
                print(f"[steps {self.num_timesteps}] just reached level {level}, warming up...", flush=True)
            else:
                rate = sum(results) / len(results)
                base = RANDOM_BASELINE.get(level, 0.0)
                verdict = "learning" if rate > base + 0.15 else "not better than random yet"
                print(f"[steps {self.num_timesteps}] current level {level}: "
                      f"AI wins {rate:.0%} | random wins {base:.0%} -> {verdict}", flush=True)
            self.model.save(MODEL_PATH)
        return True


def make(rank, level):
    return lambda: ParkingGym(level=level, curriculum=True, seed=rank * 100_003)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=5_000_000)
    ap.add_argument("--envs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--resume", action="store_true", help="continue from parking_ppo.zip")
    ap.add_argument("--start-level", type=int, default=0, help="curriculum level to start from")
    a = ap.parse_args()

    env = SubprocVecEnv([make(i, a.start_level) for i in range(a.envs)])
    resume = a.resume and os.path.exists(MODEL_PATH + ".zip")
    if resume:
        model = MaskablePPO.load(MODEL_PATH, env=env, device="cpu")
        print(f"Resumed from {MODEL_PATH}.zip at {model.num_timesteps} steps, level {a.start_level}", flush=True)
        model.ent_coef = 0.005
        model.learning_rate = lambda progress_remaining: 3e-5 + (3e-4 - 3e-5) * progress_remaining
        model.batch_size = 1024
    else:
        if a.resume:
            print("No saved model found, starting from scratch.", flush=True)
        model = MaskablePPO(
            "MlpPolicy", env, device="cpu", verbose=0,
            n_steps=256, batch_size=512, n_epochs=4, gamma=0.995, gae_lambda=0.95,
            ent_coef=0.01, learning_rate=3e-4, policy_kwargs=dict(net_arch=[256, 256]),
        )
    model.learn(a.steps, callback=Progress(), reset_num_timesteps=not resume)
    model.save(MODEL_PATH)