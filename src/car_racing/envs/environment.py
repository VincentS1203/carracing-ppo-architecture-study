from __future__ import annotations

from typing import ClassVar

import gymnasium as gym
import numpy as np


class ContinuousCarRacingEnv(gym.Env):
    """Original CarRacing environment with continuous steering actions."""

    metadata: ClassVar[dict] = {"render_modes": ["human", None], "render_fps": 50}

    def __init__(self, render_mode: str | None = None):
        super().__init__()
        self.env = gym.make(
            "CarRacing-v3",
            render_mode=render_mode,
            lap_complete_percent=0.95,
            domain_randomize=False,
            continuous=True,
        )
        self.action_space = self.env.action_space
        self.observation_space = self.env.observation_space

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        return self.env.reset(seed=seed, options=options)

    def step(self, action: np.ndarray):
        if not self.action_space.contains(action):
            raise ValueError(f"Ungültige kontinuierliche Aktion: {action}")
        return self.env.step(action)

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()


class LaserCarRacingEnv(ContinuousCarRacingEnv):
    """Continuous CarRacing with sensors and track-relative driving state."""

    SENSOR_ANGLES = np.linspace(-np.pi / 2, np.pi / 2, 11, dtype=np.float32)
    MAX_SENSOR_DISTANCE = 60.0
    MAX_SPEED = 80.0
    LATERAL_VELOCITY_SCALE = 15.0
    ANGULAR_VELOCITY_SCALE = 5.0
    LEGACY_OBSERVATION_SIZE = 14
    OBSERVATION_SIZE = 17
    SPEED_OBSERVATION_INDEX = 13
    DEFAULT_MAX_STEPS = 2000
    DEFAULT_NO_PROGRESS_STEPS = 120
    DEFAULT_NO_PROGRESS_PENALTY = -0.05
    DEFAULT_NO_PROGRESS_PENALTY_START = 30
    DEFAULT_NO_PROGRESS_TERMINAL_PENALTY = -20.0
    DEFAULT_LAP_COMPLETION_REWARD = 100.0

    def __init__(
        self,
        render_mode: str | None = None,
        max_episode_steps: int = DEFAULT_MAX_STEPS,
        no_progress_steps: int = DEFAULT_NO_PROGRESS_STEPS,
        no_progress_penalty: float = DEFAULT_NO_PROGRESS_PENALTY,
        no_progress_penalty_start: int = DEFAULT_NO_PROGRESS_PENALTY_START,
        no_progress_terminal_penalty: float = DEFAULT_NO_PROGRESS_TERMINAL_PENALTY,
        lap_completion_reward: float = DEFAULT_LAP_COMPLETION_REWARD,
        misalignment_speed_penalty: float = 0.0,
        include_vehicle_dynamics: bool = True,
        combined_pedal: bool = True,
        action_repeat: int = 2,
    ):
        if max_episode_steps < 1:
            raise ValueError("max_episode_steps muss mindestens 1 sein.")
        if no_progress_steps < 1:
            raise ValueError("no_progress_steps muss mindestens 1 sein.")
        if no_progress_penalty_start < 0:
            raise ValueError("no_progress_penalty_start darf nicht negativ sein.")
        if not np.isfinite(no_progress_penalty):
            raise ValueError("no_progress_penalty muss endlich sein.")
        if not np.isfinite(lap_completion_reward):
            raise ValueError("lap_completion_reward muss endlich sein.")
        if (
            isinstance(misalignment_speed_penalty, bool)
            or not isinstance(misalignment_speed_penalty, (int, float))
            or not np.isfinite(misalignment_speed_penalty)
            or misalignment_speed_penalty < 0
        ):
            raise ValueError("misalignment_speed_penalty muss endlich und nicht-negativ sein.")
        if not isinstance(include_vehicle_dynamics, bool):
            raise TypeError("include_vehicle_dynamics muss ein boolescher Wert sein.")
        if action_repeat < 1:
            raise ValueError("action_repeat muss mindestens 1 sein.")
        super().__init__(render_mode=render_mode)
        self.include_vehicle_dynamics = include_vehicle_dynamics
        self.combined_pedal = combined_pedal
        self.action_repeat = action_repeat
        if combined_pedal:
            self.action_space = gym.spaces.Box(
                low=np.asarray([-1.0, -1.0], dtype=np.float32),
                high=np.asarray([1.0, 1.0], dtype=np.float32),
                dtype=np.float32,
            )
        observation_size = (
            self.OBSERVATION_SIZE
            if include_vehicle_dynamics
            else self.LEGACY_OBSERVATION_SIZE
        )
        observation_low = [-1.0, -1.0] + [0.0] * 12
        observation_high = [1.0] * observation_size
        if include_vehicle_dynamics:
            observation_low += [-1.0, -1.0, -1.0]
        self.observation_space = gym.spaces.Box(
            low=np.asarray(observation_low, dtype=np.float32),
            high=np.asarray(observation_high, dtype=np.float32),
            dtype=np.float32,
        )
        self.max_episode_steps = max_episode_steps
        self.no_progress_steps = no_progress_steps
        self.no_progress_penalty = no_progress_penalty
        self.no_progress_penalty_start = no_progress_penalty_start
        self.no_progress_terminal_penalty = no_progress_terminal_penalty
        self.lap_completion_reward = lap_completion_reward
        self.misalignment_speed_penalty = misalignment_speed_penalty
        self._boundary_starts = np.empty((0, 2), dtype=np.float32)
        self._boundary_ends = np.empty((0, 2), dtype=np.float32)
        self._sensor_points: list[np.ndarray] = []
        self._track_centers: np.ndarray | None = None
        self._episode_steps = 0
        self._steps_without_progress = 0
        self._last_tile_count = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        _, info = super().reset(seed=seed, options=options)
        self._build_boundary_segments()
        self._track_centers = np.asarray(
            [(point[2], point[3]) for point in self.env.unwrapped.track],
            dtype=np.float32,
        )
        self._episode_steps = 0
        self._steps_without_progress = 0
        self._last_tile_count = 0
        return self._get_observation(), info

    def _map_action(self, action: np.ndarray) -> np.ndarray:
        if not self.combined_pedal:
            return action
        steering = float(action[0])
        pedal = float(action[1])
        gas = max(pedal, 0.0)
        brake = max(-pedal, 0.0)
        return np.asarray([steering, gas, brake], dtype=np.float32)

    def step(self, action: np.ndarray):
        if not self.action_space.contains(action):
            raise ValueError(f"Ungültige kontinuierliche Aktion: {action}")
        mapped_action = self._map_action(action)
        total_reward = 0.0
        terminated = False
        truncated = False
        info: dict = {}
        for _ in range(self.action_repeat):
            _, step_reward, terminated, truncated, info = self.env.step(mapped_action)
            total_reward += float(step_reward)
            self._episode_steps += 1
            if self.env.render_mode == "human":
                self.render()
            if terminated or truncated:
                break

        tile_count = self.env.unwrapped.tile_visited_count
        made_progress = tile_count > self._last_tile_count
        if made_progress:
            self._steps_without_progress = 0
            self._last_tile_count = tile_count
        else:
            self._steps_without_progress += 1

        sensor_observation = self._get_observation()
        misalignment = max(abs(float(sensor_observation[0])), abs(float(sensor_observation[1])))
        speed = float(sensor_observation[self.SPEED_OBSERVATION_INDEX])
        reward = total_reward
        reward -= self.misalignment_speed_penalty * speed * misalignment
        lateral_offset_abs = abs(float(sensor_observation[1]))
        if lateral_offset_abs > 0.55:
            reward -= 0.2 * (lateral_offset_abs - 0.55)
        if not made_progress and self._steps_without_progress > self.no_progress_penalty_start:
            reward += self.no_progress_penalty

        if info.get("lap_finished", False):
            reward += self.lap_completion_reward
            info = {**info, "lap_completion_reward": self.lap_completion_reward}

        if (
            not terminated
            and not truncated
            and self._steps_without_progress >= self.no_progress_steps
        ):
            terminated = True
            reward += self.no_progress_terminal_penalty
            info = {
                **info,
                "episode_end_reason": "no_progress",
                "steps_without_progress": self._steps_without_progress,
            }
        elif not terminated and not truncated and self._episode_steps >= self.max_episode_steps:
            truncated = True
            info = {
                **info,
                "episode_end_reason": "time_limit",
                "episode_steps": self._episode_steps,
            }

        return sensor_observation, reward, terminated, truncated, info

    def _build_boundary_segments(self) -> None:
        edge_counts: dict[tuple[tuple[float, float], tuple[float, float]], int] = {}
        for polygon, _ in self.env.unwrapped.road_poly:
            points = [np.asarray(point, dtype=np.float32) for point in polygon]
            for start, end in zip(points, points[1:] + points[:1]):
                first = tuple(np.round(start, 3))
                second = tuple(np.round(end, 3))
                key = tuple(sorted((first, second)))
                edge_counts[key] = edge_counts.get(key, 0) + 1

        boundary_edges = [edge for edge, count in edge_counts.items() if count == 1]
        self._boundary_starts = np.asarray(
            [edge[0] for edge in boundary_edges], dtype=np.float32
        ).reshape(-1, 2)
        self._boundary_ends = np.asarray(
            [edge[1] for edge in boundary_edges], dtype=np.float32
        ).reshape(-1, 2)

    def _get_observation(self) -> np.ndarray:
        car = self.env.unwrapped.car
        origin = np.asarray(car.hull.position, dtype=np.float32)
        angle = float(car.hull.angle)
        heading = np.asarray([-np.sin(angle), np.cos(angle)], dtype=np.float32)
        side = np.asarray([heading[1], -heading[0]], dtype=np.float32)
        values = []
        self._sensor_points = []
        for sensor_angle in self.SENSOR_ANGLES:
            direction = heading * np.cos(sensor_angle) + side * np.sin(sensor_angle)
            distance = self._ray_distance(origin, direction)
            values.append(distance / self.MAX_SENSOR_DISTANCE)
            self._sensor_points.append(origin + direction * distance)

        velocity = np.asarray(car.hull.linearVelocity, dtype=np.float32)
        speed = float(np.linalg.norm(velocity))
        speed_value = min(speed / self.MAX_SPEED, 1.0)
        heading_error, lateral_offset, lookahead_angle_error = self._track_state(origin, heading)
        observation = [heading_error, lateral_offset] + values + [speed_value]
        if self.include_vehicle_dynamics:
            lateral_velocity = float(np.dot(velocity, side))
            yaw_rate = float(car.hull.angularVelocity)
            observation.extend(
                [
                    float(np.tanh(lateral_velocity / self.LATERAL_VELOCITY_SCALE)),
                    float(np.tanh(yaw_rate / self.ANGULAR_VELOCITY_SCALE)),
                    lookahead_angle_error,
                ]
            )
        return np.asarray(observation, dtype=np.float32)

    def _track_state(self, origin: np.ndarray, heading: np.ndarray) -> tuple[float, float, float]:
        if self._track_centers is None or len(self._track_centers) < 3:
            return 0.0, 0.0, 0.0
        distances = np.linalg.norm(self._track_centers - origin, axis=1)
        nearest_index = int(np.argmin(distances))
        previous_point = self._track_centers[nearest_index - 1]
        next_point = self._track_centers[(nearest_index + 1) % len(self._track_centers)]
        tangent = next_point - previous_point
        tangent /= max(float(np.linalg.norm(tangent)), 1e-8)

        dot = float(np.clip(np.dot(heading, tangent), -1.0, 1.0))
        cross = float(heading[0] * tangent[1] - heading[1] * tangent[0])
        heading_error = np.arctan2(cross, dot) / np.pi

        offset = origin - self._track_centers[nearest_index]
        lateral_distance = float(tangent[0] * offset[1] - tangent[1] * offset[0])
        lateral_offset = np.clip(lateral_distance / 12.0, -1.0, 1.0)

        lookahead_point = self._track_centers[(nearest_index + 4) % len(self._track_centers)]
        to_target = lookahead_point - origin
        to_target_norm = float(np.linalg.norm(to_target))
        if to_target_norm > 1e-8:
            to_target_dir = to_target / to_target_norm
            target_dot = float(np.clip(np.dot(heading, to_target_dir), -1.0, 1.0))
            target_cross = float(heading[0] * to_target_dir[1] - heading[1] * to_target_dir[0])
            lookahead_angle_error = float(np.arctan2(target_cross, target_dot) / np.pi)
        else:
            lookahead_angle_error = 0.0

        return float(heading_error), float(lateral_offset), lookahead_angle_error

    def _ray_distance(self, origin: np.ndarray, direction: np.ndarray) -> float:
        if not len(self._boundary_starts):
            return self.MAX_SENSOR_DISTANCE

        segments = self._boundary_ends - self._boundary_starts
        offsets = self._boundary_starts - origin
        denominators = direction[0] * segments[:, 1] - direction[1] * segments[:, 0]
        non_parallel = np.abs(denominators) >= 1e-8
        safe_denominators = np.where(non_parallel, denominators, 1.0)
        distances = (
            offsets[:, 0] * segments[:, 1] - offsets[:, 1] * segments[:, 0]
        ) / safe_denominators
        segment_positions = (
            offsets[:, 0] * direction[1] - offsets[:, 1] * direction[0]
        ) / safe_denominators
        intersections = (
            non_parallel
            & (distances >= 0.0)
            & (segment_positions >= 0.0)
            & (segment_positions <= 1.0)
        )
        if not np.any(intersections):
            return self.MAX_SENSOR_DISTANCE
        return min(self.MAX_SENSOR_DISTANCE, float(np.min(distances[intersections])))

    def render(self):
        result = self.env.render()
        if self.env.render_mode == "human" and self._sensor_points:
            import pygame
            from gymnasium.envs.box2d.car_racing import ZOOM

            car = self.env.unwrapped.car
            zoom = ZOOM * 6.0
            angle = -float(car.hull.angle)
            car_position = np.asarray(car.hull.position, dtype=np.float32)
            for point in self._sensor_points:
                start = self._to_screen(car_position, zoom, angle)
                end = self._to_screen(point, zoom, angle)
                pygame.draw.line(self.env.unwrapped.screen, (255, 40, 40), start, end, 2)
            pygame.display.flip()
        return result

    def _to_screen(self, point: np.ndarray, zoom: float, angle: float) -> tuple[int, int]:
        import pygame
        from gymnasium.envs.box2d.car_racing import WINDOW_H, WINDOW_W

        car_position = np.asarray(self.env.unwrapped.car.hull.position, dtype=np.float32)
        relative = pygame.math.Vector2(*(point - car_position)) * zoom
        relative = relative.rotate_rad(angle)
        x = WINDOW_W / 2 + relative.x
        y = WINDOW_H - (WINDOW_H / 4 + relative.y)
        return int(x), int(y)


class CarRacingEnv(ContinuousCarRacingEnv):
    """CarRacing with a small discrete action set for the DQN prototype."""

    ACTIONS = np.asarray(
        [
            [0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )

    def __init__(self, render_mode: str | None = None):
        super().__init__(render_mode=render_mode)
        self.action_space = gym.spaces.Discrete(len(self.ACTIONS))

    def step(self, action: int):
        if not self.action_space.contains(action):
            raise ValueError(f"Ungültige diskrete Aktion: {action}")
        return self.env.step(self.ACTIONS[int(action)])
