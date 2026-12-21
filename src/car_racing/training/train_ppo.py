from __future__ import annotations

import argparse
import json
import shutil
from dataclasses import asdict
from math import isfinite
from pathlib import Path

from stable_baselines3 import PPO
from torch.nn import Linear

from car_racing.envs.environment import LaserCarRacingEnv
from car_racing.evaluation.metrics import evaluate_policy, write_evaluation_report
from car_racing.training.callbacks import create_training_callbacks
from car_racing.training.metadata import runtime_metadata
from car_racing.training.ppo_agent import PPOAgent, PPOTrainingConfig


def _model_archive_path(path: Path) -> Path:
    return path if path.suffix == ".zip" else Path(f"{path}.zip")


def _saved_net_arch(model: PPO) -> tuple[int, ...]:
    saved_arch = model.policy_kwargs.get("net_arch")
    if isinstance(saved_arch, (list, tuple)) and all(
        type(width) is int and width > 0 for width in saved_arch
    ):
        return tuple(saved_arch)

    policy_net = model.policy.mlp_extractor.policy_net
    widths = tuple(layer.out_features for layer in policy_net if isinstance(layer, Linear))
    if not widths:
        raise ValueError("Die Layergrößen des Resume-Modells konnten nicht ermittelt werden.")
    return widths


def main() -> None:
    parser = argparse.ArgumentParser(description="PPO-CarRacing-Prototyp trainieren.")
    parser.add_argument("--timesteps", type=int, default=10_000)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--resume",
        type=Path,
        help="Bestehendes PPO-Modell laden und weitertrainieren.",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        help="Policy-Gewichte initialisieren, aber Optimizer und Timesteps neu starten.",
    )
    parser.add_argument(
        "--envs",
        type=int,
        help="Anzahl paralleler Umgebungen; bei --resume standardmäßig aus dem Modell gelesen.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--net-arch", type=int, nargs="+")
    parser.add_argument("--misalignment-speed-penalty", type=float, default=0.0)
    parser.add_argument("--action-repeat", type=int, default=2)
    parser.add_argument("--checkpoint-freq", type=int, default=10_000)
    parser.add_argument("--eval-freq", type=int, default=20_000)
    parser.add_argument("--validation-seeds", type=int, nargs="+", default=[100, 101, 102])
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[200, 201, 202])
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Vorhandenes Modell und zugehörige Trainingsdaten überschreiben.",
    )
    args = parser.parse_args()

    if (
        args.resume is not None
        and not args.resume.exists()
        and not Path(f"{args.resume}.zip").exists()
    ):
        parser.error(f"Resume-Modell nicht gefunden: {args.resume}")
    if args.resume is not None and args.init_from is not None:
        parser.error("--resume und --init-from können nicht kombiniert werden.")
    if (
        args.init_from is not None
        and not args.init_from.exists()
        and not Path(f"{args.init_from}.zip").exists()
    ):
        parser.error(f"Initialisierungsmodell nicht gefunden: {args.init_from}")
    if args.timesteps < 1:
        parser.error("--timesteps muss mindestens 1 sein.")
    if (
        args.seed < 0
        or any(seed < 0 for seed in args.eval_seeds)
        or len(set(args.eval_seeds)) != len(args.eval_seeds)
    ):
        parser.error("Seeds dürfen nicht negativ sein.")
    if any(seed < 0 for seed in args.validation_seeds):
        parser.error("Seeds dürfen nicht negativ sein.")
    if len(set(args.validation_seeds)) != len(args.validation_seeds) or len(
        set(args.eval_seeds)
    ) != len(args.eval_seeds):
        parser.error("Validierungs- und Evaluierungs-Seeds müssen eindeutig sein.")
    if (
        args.seed in args.validation_seeds
        or args.seed in args.eval_seeds
        or set(args.validation_seeds) & set(args.eval_seeds)
    ):
        parser.error("Trainings-, Validierungs- und Evaluierungs-Seeds müssen disjunkt sein.")
    if args.checkpoint_freq < 1 or args.eval_freq < 1:
        parser.error("--checkpoint-freq und --eval-freq müssen mindestens 1 sein.")
    if args.action_repeat < 1:
        parser.error("--action-repeat muss mindestens 1 sein.")
    if not isfinite(args.misalignment_speed_penalty) or args.misalignment_speed_penalty < 0:
        parser.error("--misalignment-speed-penalty muss endlich und nicht-negativ sein.")
    output = args.output or args.resume or Path("models/prototype_ppo")
    if args.resume is None:
        n_envs = 4 if args.envs is None else args.envs
        net_arch = tuple(args.net_arch or [64, 64])
    else:
        saved_model = PPO.load(str(args.resume))
        if saved_model.observation_space.shape != (LaserCarRacingEnv.OBSERVATION_SIZE,):
            parser.error(
                "Das Resume-Modell verwendet die alte Beobachtung mit 14 Werten. "
                "Für die neuen Fahrdynamik-Werte muss ein neues Modell trainiert werden."
            )
        n_envs = saved_model.n_envs if args.envs is None else args.envs
        saved_net_arch = _saved_net_arch(saved_model)
        if args.net_arch is not None and tuple(args.net_arch) != saved_net_arch:
            parser.error(
                f"--net-arch muss beim Fortsetzen der gespeicherten Architektur "
                f"{saved_net_arch} entsprechen."
            )
        net_arch = saved_net_arch
        if args.envs is not None and args.envs != saved_model.n_envs:
            parser.error(f"--envs muss beim Fortsetzen {saved_model.n_envs} entsprechen.")
    if n_envs < 1 or not net_arch or any(width < 1 for width in net_arch):
        parser.error("--envs und alle Werte in --net-arch müssen positiv sein.")

    archive_path = _model_archive_path(output)
    artifacts_dir = output.parent / f"{output.stem}_artifacts"
    resume_to_same_output = (
        args.resume is not None
        and _model_archive_path(args.resume).resolve() == archive_path.resolve()
    )
    if (
        not args.overwrite
        and not resume_to_same_output
        and (archive_path.exists() or artifacts_dir.exists())
    ):
        parser.error(
            f"Ausgabe existiert bereits: {archive_path} oder {artifacts_dir}. "
            "Wähle einen neuen --output-Pfad oder nutze --overwrite."
        )
    if args.overwrite and not resume_to_same_output and artifacts_dir.exists():
        shutil.rmtree(artifacts_dir)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    config = PPOTrainingConfig(
        seed=args.seed,
        n_envs=n_envs,
        net_arch=net_arch,
        tensorboard_log=str(artifacts_dir / "tensorboard"),
        misalignment_speed_penalty=args.misalignment_speed_penalty,
        action_repeat=args.action_repeat,
    )
    manifest_path = artifacts_dir / "manifest.json"
    manifest = {
        "timesteps": args.timesteps,
        "resume": str(args.resume) if args.resume is not None else None,
        "init_from": str(args.init_from) if args.init_from is not None else None,
        "output": str(output),
        "validation_seeds": args.validation_seeds,
        "evaluation_seeds": args.eval_seeds,
        "checkpoint_freq": args.checkpoint_freq,
        "eval_freq": args.eval_freq,
        "training_config": asdict(config),
        **runtime_metadata(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    agent = PPOAgent(
        config,
        resume_path=args.resume,
        init_from_path=args.init_from,
    )
    try:
        callbacks, best_model_path = create_training_callbacks(
            artifacts_dir,
            n_envs=n_envs,
            checkpoint_freq=args.checkpoint_freq,
            eval_freq=args.eval_freq,
            eval_seeds=args.validation_seeds,
            misalignment_speed_penalty=config.misalignment_speed_penalty,
        )
        agent.train(
            args.timesteps,
            reset_num_timesteps=args.resume is None,
            callback=callbacks,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        agent.save(output)
        selected_model = PPO.load(str(best_model_path)) if best_model_path.exists() else agent.model
        results = evaluate_policy(
            selected_model,
            args.eval_seeds,
            misalignment_speed_penalty=config.misalignment_speed_penalty,
        )
        summary = write_evaluation_report(results, artifacts_dir / "evaluation")
        manifest["actual_timesteps"] = agent.model.num_timesteps
        manifest["evaluated_model"] = (
            str(best_model_path) if best_model_path.exists() else str(archive_path)
        )
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"PPO-Modell gespeichert: {archive_path}")
        print(f"Auswertung: {summary}")
    finally:
        agent.close()


if __name__ == "__main__":
    main()
