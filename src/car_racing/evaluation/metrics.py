from __future__ import annotations

import csv
import json
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from car_racing.envs.environment import LaserCarRacingEnv


class PredictiveModel(Protocol):
    def predict(
        self, observation: np.ndarray, deterministic: bool = True
    ) -> tuple[np.ndarray, object]: ...


@dataclass(frozen=True)
class EpisodeResult:
    seed: int
    episode_return: float
    episode_length: int
    lap_finished: bool
    end_reason: str
    tiles_visited: int = 0


def _include_vehicle_dynamics(model: PredictiveModel) -> bool:
    observation_space = getattr(model, "observation_space", None)
    observation_shape = getattr(observation_space, "shape", None)
    if observation_shape == (LaserCarRacingEnv.LEGACY_OBSERVATION_SIZE,):
        return False
    if observation_shape == (LaserCarRacingEnv.OBSERVATION_SIZE,):
        return True
    raise ValueError(f"Nicht unterstützte Modell-Beobachtungsgröße: {observation_shape}")


def evaluate_policy(
    model: PredictiveModel,
    seeds: list[int],
    render_mode: str | None = None,
    misalignment_speed_penalty: float = 0.0,
) -> list[EpisodeResult]:
    if not seeds:
        raise ValueError("Für die Auswertung muss mindestens ein Seed angegeben werden.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("Evaluierungs-Seeds müssen eindeutig sein.")

    env = LaserCarRacingEnv(
        render_mode=render_mode,
        misalignment_speed_penalty=misalignment_speed_penalty,
        include_vehicle_dynamics=_include_vehicle_dynamics(model),
    )
    results: list[EpisodeResult] = []
    try:
        for seed in seeds:
            observation, _ = env.reset(seed=seed)
            episode_return = 0.0
            episode_length = 0
            lap_finished = False
            terminated = truncated = False
            end_reason = "unknown"

            while not terminated and not truncated:
                action, _ = model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(action)
                episode_return += float(reward)
                episode_length += 1
                lap_finished = lap_finished or bool(info.get("lap_finished", False))
                if terminated:
                    end_reason = str(info.get("episode_end_reason", "terminated"))
                elif truncated:
                    end_reason = str(info.get("episode_end_reason", "truncated"))

            results.append(
                EpisodeResult(
                    seed=seed,
                    episode_return=episode_return,
                    episode_length=episode_length,
                    lap_finished=lap_finished,
                    end_reason=end_reason,
                    tiles_visited=int(env.env.unwrapped.tile_visited_count),
                )
            )
    finally:
        env.close()
    return results


def summarize_results(results: list[EpisodeResult]) -> dict[str, float | int]:
    if not results:
        raise ValueError("Für eine Zusammenfassung werden Ergebnisse benötigt.")
    returns = [result.episode_return for result in results]
    lengths = [result.episode_length for result in results]
    return {
        "episodes": len(results),
        "mean_return": statistics.fmean(returns),
        "std_return": statistics.pstdev(returns),
        "mean_episode_length": statistics.fmean(lengths),
        "lap_completion_rate": sum(result.lap_finished for result in results) / len(results),
        "mean_tiles_visited": statistics.fmean(result.tiles_visited for result in results),
    }


def checkpoint_selection_score(summary: dict[str, float | int]) -> tuple[float, float, float]:
    return (
        float(summary["lap_completion_rate"]),
        float(summary["mean_tiles_visited"]),
        float(summary["mean_return"]),
    )


def write_evaluation_report(
    results: list[EpisodeResult], output_dir: str | Path
) -> dict[str, float | int]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize_results(results)
    report = {
        "summary": summary,
        "episodes": [asdict(result) for result in results],
    }
    (output / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(asdict(results[0])))
        writer.writeheader()
        writer.writerows(asdict(result) for result in results)
    return summary
