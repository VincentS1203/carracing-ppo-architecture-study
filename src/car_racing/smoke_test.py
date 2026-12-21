"""Kleiner Starttest für die installierte CarRacing-Umgebung."""

import gymnasium as gym


def main() -> None:
    env = gym.make("CarRacing-v3", render_mode=None)
    try:
        observation, info = env.reset(seed=0)
        if observation is None or not isinstance(info, dict):
            raise RuntimeError("CarRacing-v3 lieferte eine ungültige Startbeobachtung.")
        env.step(env.action_space.sample())
    finally:
        env.close()
    print("CarRacing-v3: OK")


if __name__ == "__main__":
    main()
