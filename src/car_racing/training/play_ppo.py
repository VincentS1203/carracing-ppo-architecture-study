from __future__ import annotations

import argparse
from pathlib import Path

from car_racing.training.ppo_agent import load_ppo_agent


def main() -> None:
    parser = argparse.ArgumentParser(description="Gespeichertes PPO-Modell abspielen.")
    parser.add_argument("model", type=Path, nargs="?", default=Path("models/prototype_ppo"))
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("--episodes muss mindestens 1 sein.")
    if args.seed is not None and args.seed < 0:
        parser.error("--seed darf nicht negativ sein.")

    agent = load_ppo_agent(args.model, render_mode="human")
    try:
        for episode in range(args.episodes):
            if args.seed is None:
                observation, _ = agent.env.reset()
            else:
                observation, _ = agent.env.reset(seed=args.seed + episode)
            terminated = truncated = False
            episode_return = 0.0
            episode_length = 0
            lap_finished = False
            end_reason = "unknown"
            while not terminated and not truncated:
                action, _ = agent.model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = agent.env.step(action)
                episode_return += float(reward)
                episode_length += 1
                lap_finished = lap_finished or bool(info.get("lap_finished", False))
                if terminated:
                    end_reason = str(info.get("episode_end_reason", "terminated"))
                elif truncated:
                    end_reason = str(info.get("episode_end_reason", "truncated"))
            print(
                f"Episode {episode + 1}: return={episode_return:.2f}, "
                f"steps={episode_length}, lap_finished={lap_finished}, "
                f"tiles_visited={agent.env.env.unwrapped.tile_visited_count}, "
                f"end_reason={end_reason}"
            )
    finally:
        agent.close()


if __name__ == "__main__":
    main()
