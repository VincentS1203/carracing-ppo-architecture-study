from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from stable_baselines3 import DQN

from car_racing.envs.environment import CarRacingEnv


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 1e-4
    buffer_size: int = 10_000
    learning_starts: int = 1_000
    batch_size: int = 32
    train_freq: int = 4
    gradient_steps: int = 1
    target_update_interval: int = 1_000
    gamma: float = 0.99
    exploration_fraction: float = 0.2
    exploration_final_eps: float = 0.05
    seed: int = 0


class CarAgent:
    """Small DQN facade used by the first train-and-play prototype."""

    def __init__(
        self,
        config: TrainingConfig | None = None,
        render_mode: str | None = None,
    ):
        self.config = config or TrainingConfig()
        self.env = CarRacingEnv(render_mode=render_mode)
        self.model = DQN(
            "CnnPolicy",
            self.env,
            learning_rate=self.config.learning_rate,
            buffer_size=self.config.buffer_size,
            learning_starts=self.config.learning_starts,
            batch_size=self.config.batch_size,
            train_freq=self.config.train_freq,
            gradient_steps=self.config.gradient_steps,
            target_update_interval=self.config.target_update_interval,
            gamma=self.config.gamma,
            exploration_fraction=self.config.exploration_fraction,
            exploration_final_eps=self.config.exploration_final_eps,
            seed=self.config.seed,
            verbose=1,
        )

    def train(self, total_timesteps: int) -> None:
        if total_timesteps < 1:
            raise ValueError("total_timesteps muss größer als 0 sein.")
        self.model.learn(total_timesteps=total_timesteps)

    def save(self, path: str | Path) -> None:
        self.model.save(str(path))

    def close(self) -> None:
        self.env.close()


def load_agent(path: str | Path, render_mode: str | None = None) -> CarAgent:
    agent = CarAgent.__new__(CarAgent)
    agent.config = None
    agent.env = CarRacingEnv(render_mode=render_mode)
    agent.model = DQN.load(str(path), env=agent.env)
    return agent

