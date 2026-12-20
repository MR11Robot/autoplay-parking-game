# Parking AI (pure Python)

Reinforcement-learning agent that learns to play a Parking Jam style mobile puzzle game.
It trains on a fast simulator of the game using random generated levels and an automatic curriculum.

## Setup (Poetry)
```bash
poetry init --no-interaction --python ">=3.10,<3.13"
poetry config virtualenvs.in-project true --local
poetry source add --priority=explicit pytorch-cpu https://download.pytorch.org/whl/cpu
poetry add --source pytorch-cpu torch
poetry add numpy gymnasium stable-baselines3 sb3-contrib
```

## Run
```bash
poetry run python test_game.py      # simulator sanity checks
poetry run python smoke_test.py     # random-play difficulty of each level
poetry run python train.py --steps 5000000
poetry run python evaluate.py --level 3
```

## Files
- `game.py`: rules, level generator, observation (edit rules here).
- `levels.py`: curriculum levels.
- `parking_env.py`: Gymnasium env.
- `project_context.json`: full project summary to hand to another AI.
