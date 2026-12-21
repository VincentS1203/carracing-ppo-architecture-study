from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from stable_baselines3 import PPO

from car_racing.envs.environment import LaserCarRacingEnv
from car_racing.evaluation.metrics import evaluate_policy, write_evaluation_report
from car_racing.evaluation.plots import save_run_learning_plots
from car_racing.training.callbacks import create_training_callbacks
from car_racing.training.metadata import runtime_metadata
from car_racing.training.ppo_agent import PPOAgent, PPOTrainingConfig


def _validate_seeds(value: Any, name: str) -> list[int]:
    if (
        not isinstance(value, list)
        or not value
        or any(type(seed) is not int or seed < 0 for seed in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(f"{name} muss eine nicht-leere Liste eindeutiger Seeds >= 0 sein.")
    return value


def load_experiment_config(path: Path) -> dict[str, Any]:
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"Ungültiges JSON in {path}: {error}") from error
    if not isinstance(config, dict):
        raise TypeError("Die Experimentkonfiguration muss ein JSON-Objekt sein.")
    if config.get("environment") != "CarRacing-v3" or config.get("algorithm") != "PPO":
        raise ValueError("Unterstützt werden nur CarRacing-v3-Experimente mit PPO.")
    training_seeds = _validate_seeds(config.get("seeds"), "seeds")
    validation_seeds = _validate_seeds(config.get("validation_seeds"), "validation_seeds")
    evaluation_seeds = _validate_seeds(config.get("evaluation_seeds"), "evaluation_seeds")
    if (
        set(training_seeds) & set(validation_seeds)
        or set(training_seeds) & set(evaluation_seeds)
        or set(validation_seeds) & set(evaluation_seeds)
    ):
        raise ValueError("Trainings-, Validierungs- und Test-Seeds müssen disjunkt sein.")
    hyperparameters = config.get("ppo_hyperparameters")
    allowed_hyperparameters = {
        "learning_rate",
        "n_steps",
        "batch_size",
        "n_epochs",
        "gamma",
        "gae_lambda",
        "clip_range",
        "ent_coef",
        "target_kl",
    }
    if not isinstance(hyperparameters, dict) or set(hyperparameters) - allowed_hyperparameters:
        raise ValueError("ppo_hyperparameters enthält ungültige oder unbekannte Werte.")
    try:
        PPOTrainingConfig(**hyperparameters)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Ungültige PPO-Hyperparameter: {error}") from error

    observation = config.get("observation")
    if (
        not isinstance(observation, dict)
        or observation.get("sensor_count") != 11
        or observation.get("includes_speed") is not True
        or observation.get("includes_vehicle_dynamics") is not True
        or observation.get("dimension") != LaserCarRacingEnv.OBSERVATION_SIZE
        or observation.get("normalized") is not True
    ):
        raise ValueError(
            "Die aktuelle Laserumgebung benötigt elf Sensoren, Geschwindigkeit und "
            "normalisierte Fahrdynamik-Werte."
        )
    reward = config.get("reward")
    if not isinstance(reward, dict) or set(reward) != {"misalignment_speed_penalty"}:
        raise ValueError("reward muss genau misalignment_speed_penalty enthalten.")
    try:
        PPOTrainingConfig(misalignment_speed_penalty=reward["misalignment_speed_penalty"])
    except (TypeError, ValueError) as error:
        raise ValueError(f"Ungültige Reward-Konfiguration: {error}") from error
    architectures = config.get("architectures")
    if not isinstance(architectures, list) or not architectures:
        raise ValueError("architectures muss mindestens eine Architektur enthalten.")
    seen_architectures: set[tuple[int, int]] = set()
    for architecture in architectures:
        if not isinstance(architecture, dict):
            raise TypeError("Jeder Architektureintrag muss ein JSON-Objekt sein.")
        layers = architecture.get("hidden_layers")
        width = architecture.get("neurons_per_layer")
        if type(layers) is not int or type(width) is not int or layers < 1 or width < 1:
            raise ValueError("hidden_layers und neurons_per_layer müssen positive Ganzzahlen sein.")
        key = (layers, width)
        if key in seen_architectures:
            raise ValueError(f"Architektur ist doppelt eingetragen: {key}")
        seen_architectures.add(key)

    timesteps = config.get("timesteps", 100_000)
    if type(timesteps) is not int or timesteps < 1:
        raise ValueError("timesteps muss eine positive Ganzzahl sein.")
    return config


def _architecture_name(architecture: dict[str, int]) -> str:
    return f"layers_{architecture['hidden_layers']}_width_{architecture['neurons_per_layer']}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Alle konfigurierten PPO-Architekturen und Seeds trainieren."
    )
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.json"))
    parser.add_argument("--output-root", type=Path, default=Path("results/experiments"))
    parser.add_argument(
        "--run-id",
        default=datetime.now().strftime("%Y%m%d-%H%M%S"),
        help="Eindeutiger Name des Experimentlaufs.",
    )
    parser.add_argument("--timesteps", type=int)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--checkpoint-freq", type=int, default=10_000)
    parser.add_argument("--eval-freq", type=int, default=20_000)
    parser.add_argument("--max-runs", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    try:
        config = load_experiment_config(args.config)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    if args.envs < 1:
        parser.error("--envs muss mindestens 1 sein.")
    if args.checkpoint_freq < 1 or args.eval_freq < 1:
        parser.error("--checkpoint-freq und --eval-freq müssen mindestens 1 sein.")
    if args.max_runs is not None and args.max_runs < 1:
        parser.error("--max-runs muss mindestens 1 sein.")

    if Path(args.run_id).name != args.run_id or args.run_id in {".", ".."}:
        parser.error("--run-id darf nur ein einfacher Ordnername sein.")
    timesteps = config["timesteps"] if args.timesteps is None else args.timesteps
    if timesteps < 1:
        parser.error("--timesteps muss mindestens 1 sein.")

    plans = [
        (architecture, seed) for architecture in config["architectures"] for seed in config["seeds"]
    ]
    if args.max_runs is not None:
        plans = plans[: args.max_runs]

    experiment_dir = args.output_root / args.run_id
    if not args.dry_run and experiment_dir.exists():
        parser.error(f"Experimentordner existiert bereits: {experiment_dir}")
    print(
        f"{len(plans)} Läufe geplant; timesteps={timesteps}, envs={args.envs}, "
        f"validation_seeds={config['validation_seeds']}, "
        f"evaluation_seeds={config['evaluation_seeds']}"
    )
    if args.dry_run:
        for architecture, seed in plans:
            print(f"  {_architecture_name(architecture)} seed={seed}")
        return

    experiment_dir.mkdir(parents=True)
    (experiment_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    summary_rows: list[dict[str, Any]] = []
    summary_path = experiment_dir / "summary.csv"

    for architecture, seed in plans:
        net_arch = (architecture["neurons_per_layer"],) * architecture["hidden_layers"]
        run_dir = experiment_dir / f"{_architecture_name(architecture)}_seed_{seed}"
        run_dir.mkdir()
        training_dir = run_dir / "training"
        training_dir.mkdir()
        training_config = PPOTrainingConfig(
            seed=seed,
            n_envs=args.envs,
            net_arch=net_arch,
            tensorboard_log=str(training_dir / "tensorboard"),
            misalignment_speed_penalty=config["reward"]["misalignment_speed_penalty"],
            **config["ppo_hyperparameters"],
        )
        manifest = {
            "environment": config["environment"],
            "algorithm": config["algorithm"],
            "architecture": architecture,
            "net_arch": net_arch,
            "seed": seed,
            "timesteps": timesteps,
            "n_envs": args.envs,
            "validation_seeds": config["validation_seeds"],
            "evaluation_seeds": config["evaluation_seeds"],
            "observation": config["observation"],
            "reward": config["reward"],
            "training_config": asdict(training_config),
            **runtime_metadata(),
        }
        (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        agent = PPOAgent(training_config)
        try:
            callbacks, best_model_path = create_training_callbacks(
                training_dir,
                n_envs=args.envs,
                checkpoint_freq=args.checkpoint_freq,
                eval_freq=args.eval_freq,
                eval_seeds=config["validation_seeds"],
                misalignment_speed_penalty=training_config.misalignment_speed_penalty,
            )
            agent.train(timesteps, callback=callbacks)
            model_path = run_dir / "model.zip"
            agent.save(model_path)
            evaluation_model = (
                PPO.load(str(best_model_path)) if best_model_path.exists() else agent.model
            )
            manifest["actual_timesteps"] = agent.model.num_timesteps
            manifest["evaluated_model"] = (
                "best_model.zip" if best_model_path.exists() else "model.zip"
            )
            (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            results = evaluate_policy(
                evaluation_model,
                config["evaluation_seeds"],
                misalignment_speed_penalty=training_config.misalignment_speed_penalty,
            )
            metrics = write_evaluation_report(results, run_dir / "evaluation")
            save_run_learning_plots(
                training_dir / "evaluation_history.jsonl",
                run_dir / "plots",
                title_prefix=f"{_architecture_name(architecture)} (seed {seed})",
            )
        finally:
            agent.close()

        row = {
            **manifest,
            "mean_return": metrics["mean_return"],
            "std_return": metrics["std_return"],
            "lap_completion_rate": metrics["lap_completion_rate"],
            "mean_tiles_visited": metrics["mean_tiles_visited"],
            "model_path": str(model_path),
        }
        summary_rows.append(row)
        with summary_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(summary_rows[0]))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(
            f"Fertig: {_architecture_name(architecture)} seed={seed}; "
            f"mean_return={metrics['mean_return']:.2f}"
        )

    print(f"Ergebnisse gespeichert: {experiment_dir}")


if __name__ == "__main__":
    main()
