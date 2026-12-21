from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from math import isfinite
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

from car_racing.envs.environment import LaserCarRacingEnv


@dataclass(frozen=True)
class PPOTrainingConfig:
    learning_rate: float = 2.5e-4
    n_steps: int = 512
    batch_size: int = 64
    n_epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.005
    target_kl: float | None = 0.03
    seed: int = 0
    n_envs: int = 1
    net_arch: tuple[int, ...] = (64, 64)
    tensorboard_log: str | None = None
    misalignment_speed_penalty: float = 0.0
    include_vehicle_dynamics: bool = True
    action_repeat: int = 2

    def __post_init__(self) -> None:
        if self.n_envs < 1:
            raise ValueError("n_envs muss mindestens 1 sein.")
        if self.n_steps < 1 or self.batch_size < 1 or self.n_epochs < 1:
            raise ValueError("n_steps, batch_size und n_epochs müssen mindestens 1 sein.")
        if not self.net_arch or any(width < 1 for width in self.net_arch):
            raise ValueError("net_arch muss positive Layergrößen enthalten.")
        if self.seed < 0:
            raise ValueError("seed darf nicht negativ sein.")
        if not isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate muss endlich und positiv sein.")
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("gamma und gae_lambda müssen zwischen 0 und 1 liegen.")
        if not isfinite(self.clip_range) or self.clip_range <= 0:
            raise ValueError("clip_range muss endlich und positiv sein.")
        if (
            isinstance(self.misalignment_speed_penalty, bool)
            or not isinstance(self.misalignment_speed_penalty, (int, float))
            or not isfinite(self.misalignment_speed_penalty)
            or self.misalignment_speed_penalty < 0
        ):
            raise ValueError("misalignment_speed_penalty muss endlich und nicht-negativ sein.")
        if not isinstance(self.include_vehicle_dynamics, bool):
            raise TypeError("include_vehicle_dynamics muss ein boolescher Wert sein.")
        if self.action_repeat < 1:
            raise ValueError("action_repeat muss mindestens 1 sein.")


def make_laser_env(
    rank: int,
    seed: int,
    misalignment_speed_penalty: float = 0.0,
    include_vehicle_dynamics: bool = True,
    action_repeat: int = 2,
) -> Callable[[], LaserCarRacingEnv]:
    return partial(
        _create_laser_env,
        rank=rank,
        seed=seed,
        misalignment_speed_penalty=misalignment_speed_penalty,
        include_vehicle_dynamics=include_vehicle_dynamics,
        action_repeat=action_repeat,
    )


def _create_laser_env(
    rank: int,
    seed: int,
    misalignment_speed_penalty: float,
    include_vehicle_dynamics: bool,
    action_repeat: int,
) -> LaserCarRacingEnv:
    env = LaserCarRacingEnv(
        misalignment_speed_penalty=misalignment_speed_penalty,
        include_vehicle_dynamics=include_vehicle_dynamics,
        action_repeat=action_repeat,
    )
    env.reset(seed=seed + rank)
    return env


class PPOAgent:
    def __init__(
        self,
        config: PPOTrainingConfig | None = None,
        render_mode: str | None = None,
        resume_path: str | Path | None = None,
        init_from_path: str | Path | None = None,
    ):
        if resume_path is not None and init_from_path is not None:
            raise ValueError("--resume und --init-from können nicht kombiniert werden.")
        self.config = config or PPOTrainingConfig()
        if resume_path is not None:
            saved_model = PPO.load(str(resume_path))
            expected_shape = (
                LaserCarRacingEnv.OBSERVATION_SIZE
                if self.config.include_vehicle_dynamics
                else LaserCarRacingEnv.LEGACY_OBSERVATION_SIZE
            )
            if saved_model.observation_space.shape != (expected_shape,):
                raise ValueError(
                    "Das Resume-Modell hat eine inkompatible Beobachtungsgröße "
                    f"{saved_model.observation_space.shape}; erwartet wird ({expected_shape},). "
                    "Modelle mit 14 Beobachtungswerten müssen neu trainiert werden."
                )
        self._create_environment(render_mode)
        if resume_path is not None:
            self.model = PPO.load(
                str(resume_path),
                env=self.env,
                tensorboard_log=self.config.tensorboard_log,
            )
            if self.model.n_envs != self.config.n_envs:
                self.close()
                raise ValueError(
                    f"Das Modell erwartet {self.model.n_envs} Umgebungen, "
                    f"aber --envs ist {self.config.n_envs}."
                )
            return

        self.model = PPO(
            "MlpPolicy",
            self.env,
            learning_rate=self.config.learning_rate,
            n_steps=self.config.n_steps,
            batch_size=self.config.batch_size,
            n_epochs=self.config.n_epochs,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
            clip_range=self.config.clip_range,
            ent_coef=self.config.ent_coef,
            target_kl=self.config.target_kl,
            seed=self.config.seed,
            policy_kwargs={"net_arch": list(self.config.net_arch)},
            tensorboard_log=self.config.tensorboard_log,
            verbose=1,
        )
        if init_from_path is not None:
            self._initialize_from_model(init_from_path)

    def _initialize_from_model(self, path: str | Path) -> None:
        source_model = PPO.load(str(path))
        if source_model.observation_space.shape not in {
            (LaserCarRacingEnv.LEGACY_OBSERVATION_SIZE,),
            (LaserCarRacingEnv.OBSERVATION_SIZE,),
        }:
            raise ValueError(
                "Das Initialisierungsmodell muss 14 oder 16 Beobachtungswerte verwenden."
            )

        source_state = source_model.policy.state_dict()
        target_state = self.model.policy.state_dict()
        widened_weights = {
            "mlp_extractor.policy_net.0.weight",
            "mlp_extractor.value_net.0.weight",
        }
        with torch.no_grad():
            for key, target_tensor in target_state.items():
                source_tensor = source_state.get(key)
                if source_tensor is None:
                    raise ValueError(f"Initialisierungsmodell hat keinen Policy-Parameter {key}.")
                if key in widened_weights:
                    if (
                        source_tensor.ndim != 2
                        or target_tensor.ndim != 2
                        or source_tensor.shape[0] != target_tensor.shape[0]
                        or source_tensor.shape[1] > target_tensor.shape[1]
                    ):
                        raise ValueError(
                            "Initialisierungsmodell und Zielmodell müssen dieselbe "
                            "Netzarchitektur haben."
                        )
                    target_tensor.zero_()
                    target_tensor[:, : source_tensor.shape[1]].copy_(source_tensor)
                elif source_tensor.shape != target_tensor.shape:
                    raise ValueError(
                        "Initialisierungsmodell und Zielmodell müssen dieselbe "
                        f"Netzarchitektur haben; inkompatibler Parameter: {key}."
                    )
                else:
                    target_tensor.copy_(source_tensor)
        self.model.policy.load_state_dict(target_state)

    def _create_environment(self, render_mode: str | None) -> None:
        if self.config.n_envs == 1:
            self.env = LaserCarRacingEnv(
                render_mode=render_mode,
                misalignment_speed_penalty=self.config.misalignment_speed_penalty,
                include_vehicle_dynamics=self.config.include_vehicle_dynamics,
                action_repeat=self.config.action_repeat,
            )
        elif render_mode is not None:
            raise ValueError("Parallele Trainingsumgebungen dürfen nicht gerendert werden.")
        else:
            self.env = VecMonitor(
                SubprocVecEnv(
                    [
                        make_laser_env(
                            rank,
                            self.config.seed,
                            self.config.misalignment_speed_penalty,
                            self.config.include_vehicle_dynamics,
                            self.config.action_repeat,
                        )
                        for rank in range(self.config.n_envs)
                    ],
                    start_method="spawn",
                )
            )

    def train(
        self,
        total_timesteps: int,
        reset_num_timesteps: bool = True,
        callback: BaseCallback | list[BaseCallback] | None = None,
    ) -> None:
        if total_timesteps < 1:
            raise ValueError("total_timesteps muss größer als 0 sein.")
        self.model.learn(
            total_timesteps=total_timesteps,
            reset_num_timesteps=reset_num_timesteps,
            callback=callback,
        )

    def save(self, path: str | Path) -> None:
        self.model.save(str(path))

    def close(self) -> None:
        self.env.close()


def load_ppo_agent(path: str | Path, render_mode: str | None = None) -> PPOAgent:
    agent = PPOAgent.__new__(PPOAgent)
    model_metadata = PPO.load(str(path))
    observation_shape = model_metadata.observation_space.shape
    if observation_shape not in {
        (LaserCarRacingEnv.LEGACY_OBSERVATION_SIZE,),
        (LaserCarRacingEnv.OBSERVATION_SIZE,),
    }:
        raise ValueError(f"Nicht unterstützte Modell-Beobachtungsgröße: {observation_shape}")
    agent.config = PPOTrainingConfig(
        include_vehicle_dynamics=observation_shape == (LaserCarRacingEnv.OBSERVATION_SIZE,)
    )
    agent.env = LaserCarRacingEnv(
        render_mode=render_mode,
        misalignment_speed_penalty=agent.config.misalignment_speed_penalty,
        include_vehicle_dynamics=agent.config.include_vehicle_dynamics,
    )
    agent.model = PPO.load(str(path), env=agent.env)
    return agent
