# Retro Catch RL

This repository contains a tiny retro-style arcade game and a reinforcement learning
agent that learns to play it. The game is inspired by early Atari titles: a paddle
at the bottom of the screen must catch falling energy orbs.

## Features

- Minimalist grid-based environment implemented from scratch (`CatchGameEnv`).
- Tabular Q-learning agent that can be trained in seconds.
- Real-time retro UI rendered with pygame so you can *watch* the agent learning or
  replay its skills afterwards.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

The project exposes a single CLI entry point:

```
python retro_ai.py --help
```

### Train the agent

```bash
python retro_ai.py train --episodes 3000 --render
```

- `--render` lets you observe the training in real time (press the window close
  button or `Ctrl+C` to stop early).
- Trained weights are stored in `q_table.npy` by default.

### Watch the trained agent

```bash
python retro_ai.py play --episodes 5
```

This loads the saved Q-table and runs a few demo episodes at a comfortable speed.
Use `--fps` to slow down or speed up playback.

## Project structure

- `retro_ai.py` – environment, renderer, Q-learning agent, and CLI logic.
- `requirements.txt` – Python dependencies (numpy + pygame).
- `README.md` – this document.

Enjoy the neon pixels!

## License

The original software and documentation by Alfaxad Eyembe are licensed under [MIT + No Claude (MITNC-1.0)](LICENSE). Third-party materials are governed by their respective license terms.
