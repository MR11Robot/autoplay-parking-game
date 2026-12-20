"""Gymnasium env around the simulator, with automatic curriculum."""
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from game import MAX_SPOTS, OBS_DIM, Game, Rules
from levels import LEVELS


class ParkingGym(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, level=0, curriculum=True, seed=0, max_steps=300, rules=None,
                 promote_at=0.8, window=200):
        super().__init__()
        self.rules = rules or Rules()
        self.level, self.curriculum = level, curriculum
        self.max_steps, self.promote_at = max_steps, promote_at
        self.history = deque(maxlen=window)
        self.counter = seed
        self.observation_space = spaces.Box(-1.0, 3.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Discrete(MAX_SPOTS)
        self.game = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is None:
            self.counter += 1
            seed = self.counter
        self.t = 0
        self.game = Game.generate(seed, LEVELS[self.level], self.rules)
        return self.game.observe(), {"level": self.level}

    def step(self, action):
        self.t += 1
        r, done = self.game.step(int(action))
        truncated = (not done) and self.t >= self.max_steps
        info = {"level": self.level}
        if done or truncated:
            info.update(episode_end=True, won=bool(self.game.won))
            self.history.append(float(self.game.won))
            if (self.curriculum and len(self.history) >= 100 and self.level < len(LEVELS) - 1
                    and np.mean(self.history) >= self.promote_at):
                self.level += 1
                self.history.clear()
        return self.game.observe(), float(r), bool(done), truncated, info

    def action_masks(self):
        return self.game.legal()

    def render(self):
        return self.game.render()
