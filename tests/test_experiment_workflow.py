from __future__ import annotations

import json
from pathlib import Path

import pytest

from car_racing.evaluation.metrics import (
    EpisodeResult,
    checkpoint_selection_score,
    summarize_results,
    write_evaluation_report,
)
from car_racing.training.run_experiments import load_experiment_config


def test_experiment_config_contains_architectures_and_seeds() -> None:
    config_path = Path(__file__).parents[1] / "configs" / "experiment.json"

    config = load_experiment_config(config_path)

    assert len(config["architectures"]) == 9
    assert config["seeds"] == [0, 1, 2]
    assert config["validation_seeds"] == [100, 101, 102, 103, 104]
    assert config["evaluation_seeds"] == [200, 201, 202, 203, 204]
    assert config["ppo_hyperparameters"]["n_steps"] == 1024


def test_experiment_config_rejects_duplicate_seeds(tmp_path: Path) -> None:
    config = {
        "environment": "CarRacing-v3",
        "algorithm": "PPO",
        "seeds": [0, 0],
        "validation_seeds": [100],
        "evaluation_seeds": [100],
        "architectures": [{"hidden_layers": 1, "neurons_per_layer": 16}],
        "observation": {
            "sensor_count": 11,
            "includes_speed": True,
            "includes_vehicle_dynamics": True,
            "dimension": 16,
            "normalized": True,
        },
    }
    config_path = tmp_path / "experiment.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="seeds"):
        load_experiment_config(config_path)


def test_experiment_config_rejects_overlapping_validation_and_test_seeds(
    tmp_path: Path,
) -> None:
    config = {
        "environment": "CarRacing-v3",
        "algorithm": "PPO",
        "seeds": [0],
        "validation_seeds": [100],
        "evaluation_seeds": [100],
        "ppo_hyperparameters": {},
        "architectures": [{"hidden_layers": 1, "neurons_per_layer": 16}],
        "observation": {
            "sensor_count": 11,
            "includes_speed": True,
            "includes_vehicle_dynamics": True,
            "dimension": 16,
            "normalized": True,
        },
    }
    config_path = tmp_path / "experiment.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="disjunkt"):
        load_experiment_config(config_path)


def test_evaluation_report_summarizes_and_writes_episode_rows(tmp_path: Path) -> None:
    results = [
        EpisodeResult(100, 10.0, 20, True, "terminated", 30),
        EpisodeResult(101, 2.0, 10, False, "time_limit", 10),
    ]

    summary = summarize_results(results)
    written_summary = write_evaluation_report(results, tmp_path)

    assert summary["mean_return"] == 6.0
    assert summary["lap_completion_rate"] == 0.5
    assert summary["mean_tiles_visited"] == 20.0
    assert written_summary == summary
    assert (tmp_path / "evaluation.json").exists()
    assert (tmp_path / "episodes.csv").exists()


def test_checkpoint_selection_prioritizes_laps_then_track_progress() -> None:
    good_return_without_lap = {
        "lap_completion_rate": 0.0,
        "mean_tiles_visited": 80.0,
        "mean_return": 1000.0,
    }
    one_lap_with_low_reward = {
        "lap_completion_rate": 0.25,
        "mean_tiles_visited": 20.0,
        "mean_return": -10.0,
    }
    better_progress = {
        "lap_completion_rate": 0.0,
        "mean_tiles_visited": 40.0,
        "mean_return": -10.0,
    }
    higher_reward = {
        "lap_completion_rate": 0.0,
        "mean_tiles_visited": 40.0,
        "mean_return": 50.0,
    }

    assert checkpoint_selection_score(one_lap_with_low_reward) > checkpoint_selection_score(
        good_return_without_lap
    )
    assert checkpoint_selection_score(better_progress) > checkpoint_selection_score(
        {"lap_completion_rate": 0.0, "mean_tiles_visited": 20.0, "mean_return": 1000.0}
    )
    assert checkpoint_selection_score(higher_reward) > checkpoint_selection_score(
        better_progress
    )
