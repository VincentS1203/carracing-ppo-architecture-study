from __future__ import annotations

import argparse
from pathlib import Path

from car_racing.training.car_agent import load_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Gespeichertes DQN-Modell abspielen.")
    parser.add_argument("model", type=Path, nargs="?", default=Path("models/prototype_dqn"))
    parser.add_argument("--episodes", type=int, default=1)
    args = parser.parse_args()

    agent = load_agent(args.model, render_mode="human")
    try:
        for _ in range(args.episodes):
            observation, _ = agent.env.reset()
            terminated = truncated = False
            while not terminated and not truncated:
                action, _ = agent.model.predict(observation, deterministic=True)
                observation, _, terminated, truncated, _ = agent.env.step(int(action))
    finally:
        agent.close()


if __name__ == "__main__":
    main()
