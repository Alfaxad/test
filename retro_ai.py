"""Retro Catch game with a reinforcement learning agent.

Run ``python retro_ai.py --help`` to see the available commands.
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import numpy as np

try:
    import pygame
except ImportError as exc:  # pragma: no cover - pygame is required at runtime
    raise SystemExit(
        "pygame is required to run this project. Install it with 'pip install pygame'."
    ) from exc


Action = int
State = Tuple[int, int, int]


class CatchGameEnv:
    """Minimalist environment inspired by classic Atari catch games."""

    def __init__(self, width: int = 8, height: int = 10) -> None:
        if width < 3 or height < 4:
            raise ValueError("Width must be >= 3 and height must be >= 4")
        self.width = width
        self.height = height
        self.player_x: int = 0
        self.object_x: int = 0
        self.object_y: int = 0
        self.rng = random.Random()

    @property
    def state_shape(self) -> Tuple[int, int, int]:
        return self.width, self.width, self.height

    @property
    def n_actions(self) -> int:
        return 3  # left, stay, right

    def reset(self) -> State:
        self.player_x = self.width // 2
        self.object_x = self.rng.randrange(self.width)
        self.object_y = 0
        return self._state()

    def _state(self) -> State:
        return self.player_x, self.object_x, self.object_y

    def step(self, action: Action) -> Tuple[State, float, bool, Dict[str, float]]:
        """Perform one environment step."""

        move = {-1: -1, 0: 0, 1: 1}.get(action - 1, 0)
        self.player_x = int(np.clip(self.player_x + move, 0, self.width - 1))

        self.object_y += 1
        done = False
        reward = 0.0
        if self.object_y >= self.height - 1:
            done = True
            caught = self.player_x == self.object_x
            reward = 1.0 if caught else -1.0
        info = {"caught": float(reward > 0)}
        if done:
            info["target_x"] = float(self.object_x)
        return self._state(), reward, done, info


class QLearningAgent:
    def __init__(
        self,
        env: CatchGameEnv,
        alpha: float = 0.2,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        table_path: Path | str = "q_table.npy",
    ) -> None:
        self.env = env
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.table_path = Path(table_path)
        table_shape = (*env.state_shape, env.n_actions)
        if self.table_path.exists():
            data = np.load(self.table_path)
            if data.shape != table_shape:
                raise ValueError(
                    "Saved Q-table shape does not match the environment."
                )
            self.q_table = data
        else:
            self.q_table = np.zeros(table_shape, dtype=np.float32)

    def _state_index(self, state: State) -> Tuple[int, int, int]:
        px, ox, oy = state
        px = int(np.clip(px, 0, self.env.width - 1))
        ox = int(np.clip(ox, 0, self.env.width - 1))
        oy = int(np.clip(oy, 0, self.env.height - 1))
        return px, ox, oy

    def select_action(self, state: State, training: bool = True) -> Action:
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.env.n_actions)
        px, ox, oy = self._state_index(state)
        return int(np.argmax(self.q_table[px, ox, oy]))

    def update(self, state: State, action: Action, reward: float, next_state: State, done: bool) -> None:
        px, ox, oy = self._state_index(state)
        next_px, next_ox, next_oy = self._state_index(next_state)
        best_next = float(np.max(self.q_table[next_px, next_ox, next_oy]))
        target = reward + (0.0 if done else self.gamma * best_next)
        current = self.q_table[px, ox, oy, action]
        self.q_table[px, ox, oy, action] = current + self.alpha * (target - current)

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self) -> None:
        np.save(self.table_path, self.q_table)


@dataclass
class RetroRenderer:
    env: CatchGameEnv
    scale: int = 48
    caption: str = "Retro Catch RL"

    def __post_init__(self) -> None:
        pygame.init()
        self.clock = pygame.time.Clock()
        self.screen = pygame.display.set_mode(
            (self.env.width * self.scale, self.env.height * self.scale)
        )
        pygame.display.set_caption(self.caption)
        self.font = pygame.font.SysFont("Courier", max(16, self.scale // 2))

    def close(self) -> None:
        pygame.display.quit()
        pygame.quit()

    def tick(self, fps: float) -> None:
        self.clock.tick(fps)

    def draw(self, state: State, episode: int, step: int, reward: float, total: float) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                raise KeyboardInterrupt

        self.screen.fill((10, 10, 10))
        px, ox, oy = state
        cell_w = self.scale
        cell_h = self.scale

        grid_color = (30, 30, 30)
        for x in range(self.env.width + 1):
            pygame.draw.line(
                self.screen,
                grid_color,
                (x * cell_w, 0),
                (x * cell_w, self.env.height * cell_h),
                1,
            )
        for y in range(self.env.height + 1):
            pygame.draw.line(
                self.screen,
                grid_color,
                (0, y * cell_h),
                (self.env.width * cell_w, y * cell_h),
                1,
            )

        player_rect = pygame.Rect(
            px * cell_w,
            (self.env.height - 1) * cell_h,
            cell_w,
            cell_h,
        )
        pygame.draw.rect(self.screen, (0, 200, 255), player_rect)

        obj_rect = pygame.Rect(ox * cell_w, oy * cell_h, cell_w, cell_h)
        pygame.draw.rect(self.screen, (255, 150, 0), obj_rect)

        text = self.font.render(
            f"Episode {episode}  Step {step}  Reward {reward:+.0f}  Total {total:+.1f}",
            True,
            (220, 220, 220),
        )
        self.screen.blit(text, (8, 8))
        pygame.display.flip()


def train_agent(args: argparse.Namespace) -> None:
    env = CatchGameEnv(width=args.width, height=args.height)
    agent = QLearningAgent(
        env,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon=args.epsilon,
        epsilon_min=args.epsilon_min,
        epsilon_decay=args.epsilon_decay,
        table_path=args.q_table,
    )
    renderer: Optional[RetroRenderer] = None
    if args.render:
        renderer = RetroRenderer(env)

    try:
        for episode in range(1, args.episodes + 1):
            state = env.reset()
            done = False
            total_reward = 0.0
            step = 0
            while not done:
                action = agent.select_action(state, training=True)
                next_state, reward, done, _ = env.step(action)
                agent.update(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward
                step += 1
                if renderer:
                    renderer.draw(state, episode, step, reward, total_reward)
                    renderer.tick(args.fps)
            agent.decay_epsilon()
            if episode % args.log_interval == 0:
                print(
                    f"Episode {episode:04d}  epsilon={agent.epsilon:.3f}  total_reward={total_reward:+.1f}"
                )
    except KeyboardInterrupt:
        print("Training interrupted by user.")
    finally:
        if renderer:
            renderer.close()

    agent.save()
    print(f"Saved Q-table to {agent.table_path}")


def play_agent(args: argparse.Namespace) -> None:
    env = CatchGameEnv(width=args.width, height=args.height)
    agent = QLearningAgent(
        env,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon=0.0,
        epsilon_min=0.0,
        epsilon_decay=1.0,
        table_path=args.q_table,
    )
    agent.epsilon = 0.0
    renderer = RetroRenderer(env)
    try:
        for episode in range(1, args.episodes + 1):
            state = env.reset()
            done = False
            total_reward = 0.0
            step = 0
            while not done:
                action = agent.select_action(state, training=False)
                state, reward, done, _ = env.step(action)
                total_reward += reward
                step += 1
                renderer.draw(state, episode, step, reward, total_reward)
                renderer.tick(args.fps)
            print(f"Episode {episode:03d} finished with total reward {total_reward:+.1f}")
    except KeyboardInterrupt:
        print("Playback interrupted by user.")
    finally:
        renderer.close()


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--width", type=int, default=8, help="grid width")
    common.add_argument("--height", type=int, default=10, help="grid height")
    common.add_argument("--q-table", type=Path, default=Path("q_table.npy"), help="Q-table path")
    common.add_argument("--alpha", type=float, default=0.2, help="learning rate")
    common.add_argument("--gamma", type=float, default=0.95, help="discount factor")

    train_parser = subparsers.add_parser("train", parents=[common], help="train the agent")
    train_parser.add_argument("--episodes", type=int, default=2000, help="number of training episodes")
    train_parser.add_argument("--epsilon", type=float, default=1.0, help="initial exploration rate")
    train_parser.add_argument("--epsilon-min", type=float, default=0.05, help="minimum exploration")
    train_parser.add_argument("--epsilon-decay", type=float, default=0.995, help="exploration decay per episode")
    train_parser.add_argument("--render", action="store_true", help="render episodes during training")
    train_parser.add_argument("--fps", type=float, default=15.0, help="frames per second when rendering")
    train_parser.add_argument("--log-interval", type=int, default=50, help="log progress every N episodes")

    play_parser = subparsers.add_parser("play", parents=[common], help="watch the trained agent")
    play_parser.add_argument("--episodes", type=int, default=5, help="playback episodes")
    play_parser.add_argument("--fps", type=float, default=10.0, help="frames per second")

    args = parser.parse_args(list(argv) if argv is not None else None)
    return args


def main(argv: Optional[Iterable[str]] = None) -> None:
    args = parse_args(argv)
    if args.command == "train":
        train_agent(args)
    elif args.command == "play":
        play_agent(args)
    else:  # pragma: no cover - handled by argparse
        raise SystemExit("Unknown command")


if __name__ == "__main__":
    main()
