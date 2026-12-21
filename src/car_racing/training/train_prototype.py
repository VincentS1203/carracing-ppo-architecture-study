from __future__ import annotations

import argparse
from pathlib import Path

from car_racing.training.car_agent import CarAgent, TrainingConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Kurzen DQN-CarRacing-Prototyp trainieren.")
    parser.add_argument("--timesteps", type=int, default=10_000)
    parser.add_argument("--output", type=Path, default=Path("models/prototype_dqn"))
    args = parser.parse_args()

    agent = CarAgent(TrainingConfig())
    try:
        agent.train(args.timesteps)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        agent.save(args.output)
        print(f"Modell gespeichert: {args.output}.zip")
    finally:
        agent.close()


if __name__ == "__main__":
    main()
