from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path

from stable_baselines3 import PPO

from car_racing.evaluation.metrics import evaluate_policy, write_evaluation_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Ein PPO-Modell reproduzierbar auswerten.")
    parser.add_argument("model", type=Path, nargs="?", default=Path("models/prototype_ppo"))
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("results/evaluation"))
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--misalignment-speed-penalty", type=float, default=0.0)
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes muss mindestens 1 sein.")
    if args.seed < 0:
        parser.error("--seed darf nicht negativ sein.")
    if not isfinite(args.misalignment_speed_penalty) or args.misalignment_speed_penalty < 0:
        parser.error("--misalignment-speed-penalty muss endlich und nicht-negativ sein.")
    model_path = args.model
    if not model_path.exists() and Path(f"{model_path}.zip").exists():
        model_path = Path(f"{model_path}.zip")
    if not model_path.exists():
        parser.error(f"Modell nicht gefunden: {args.model}")

    model = PPO.load(str(model_path))
    seeds = list(range(args.seed, args.seed + args.episodes))
    results = evaluate_policy(
        model,
        seeds,
        render_mode="human" if args.render else None,
        misalignment_speed_penalty=args.misalignment_speed_penalty,
    )
    summary = write_evaluation_report(results, args.output)
    print(json.dumps(summary, indent=2))
    print(f"Einzelergebnisse gespeichert: {args.output}")


if __name__ == "__main__":
    main()
