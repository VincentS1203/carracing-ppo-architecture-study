import pytest


def test_package_imports() -> None:
    import gymnasium
    import stable_baselines3

    import car_racing

    assert car_racing is not None
    assert gymnasium is not None
    assert stable_baselines3 is not None


def test_prototype_environment_uses_discrete_actions() -> None:
    from car_racing.envs.environment import CarRacingEnv

    env = CarRacingEnv()
    try:
        observation, info = env.reset(seed=0)
        assert observation.shape == (96, 96, 3)
        assert env.action_space.n == 6
        assert isinstance(info, dict)

        result = env.step(0)
        assert len(result) == 5
    finally:
        env.close()


def test_ppo_environment_uses_continuous_actions() -> None:
    from car_racing.envs.environment import ContinuousCarRacingEnv

    env = ContinuousCarRacingEnv()
    try:
        assert env.action_space.shape == (3,)
        assert env.observation_space.shape == (96, 96, 3)
        observation, _ = env.reset(seed=0)
        _, _, terminated, truncated, _ = env.step(env.action_space.sample())
        assert observation.shape == (96, 96, 3)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
    finally:
        env.close()


def test_laser_environment_returns_normalized_vehicle_state_observation() -> None:
    import numpy as np

    from car_racing.envs.environment import LaserCarRacingEnv

    env = LaserCarRacingEnv()
    try:
        observation, _ = env.reset(seed=0)
        assert observation.shape == (17,)
        assert env.observation_space.shape == (17,)
        assert env.observation_space.contains(observation)
        assert np.all(observation >= env.observation_space.low)
        assert np.all(observation <= 1.0)
        next_observation, *_ = env.step(env.action_space.sample())
        assert next_observation.shape == (17,)
        assert env.observation_space.contains(next_observation)
    finally:
        env.close()


def test_laser_environment_preserves_legacy_observation_shape() -> None:
    from car_racing.envs.environment import LaserCarRacingEnv

    env = LaserCarRacingEnv(include_vehicle_dynamics=False)
    try:
        observation, _ = env.reset(seed=0)
        assert observation.shape == (14,)
        assert env.observation_space.shape == (14,)
    finally:
        env.close()


def test_laser_environment_penalizes_speed_while_misaligned() -> None:
    import numpy as np

    from car_racing.envs.environment import LaserCarRacingEnv

    baseline_env = LaserCarRacingEnv(misalignment_speed_penalty=0.0)
    stable_env = LaserCarRacingEnv(misalignment_speed_penalty=0.25)
    try:
        baseline_env.reset(seed=17)
        stable_env.reset(seed=17)

        for steering in (0.6, -0.6):
            action = np.asarray([steering, 0.5], dtype=np.float32)
            _, baseline_reward, *_ = baseline_env.step(action)
            observation, stable_reward, *_ = stable_env.step(action)

            misalignment = max(abs(float(observation[0])), abs(float(observation[1])))
            expected_penalty = (
                0.25
                * float(observation[LaserCarRacingEnv.SPEED_OBSERVATION_INDEX])
                * misalignment
            )
            assert expected_penalty > 0.0
            assert stable_reward == pytest.approx(baseline_reward - expected_penalty)
    finally:
        baseline_env.close()
        stable_env.close()


@pytest.mark.parametrize("penalty", [-0.1, float("nan"), True])
def test_laser_environment_rejects_invalid_misalignment_speed_penalty(penalty: float) -> None:
    from car_racing.envs.environment import LaserCarRacingEnv

    with pytest.raises(ValueError, match="misalignment_speed_penalty"):
        LaserCarRacingEnv(misalignment_speed_penalty=penalty)


def test_laser_ray_uses_nearest_forward_boundary() -> None:
    import numpy as np

    from car_racing.envs.environment import LaserCarRacingEnv

    env = LaserCarRacingEnv()
    try:
        env._boundary_starts = np.asarray(
            [[2.0, -1.0], [4.0, -1.0], [-2.0, -1.0]], dtype=np.float32
        )
        env._boundary_ends = np.asarray([[2.0, 1.0], [4.0, 1.0], [-2.0, 1.0]], dtype=np.float32)
        distance = env._ray_distance(
            np.asarray([0.0, 0.0], dtype=np.float32),
            np.asarray([1.0, 0.0], dtype=np.float32),
        )
        assert distance == 2.0
    finally:
        env.close()


def test_laser_environment_reset_is_reproducible() -> None:
    import numpy as np

    from car_racing.envs.environment import LaserCarRacingEnv

    env = LaserCarRacingEnv()
    try:
        first_observation, _ = env.reset(seed=17)
        second_observation, _ = env.reset(seed=17)
        np.testing.assert_allclose(first_observation, second_observation)
    finally:
        env.close()


def test_laser_environment_stops_after_no_progress() -> None:
    import numpy as np

    from car_racing.envs.environment import LaserCarRacingEnv

    env = LaserCarRacingEnv(
        no_progress_steps=2,
        no_progress_penalty_start=0,
        max_episode_steps=100,
    )
    try:
        env.reset(seed=0)
        action = np.asarray([0.0, 0.0], dtype=np.float32)
        _, _, terminated, truncated, info = env.step(action)
        assert not terminated
        assert not truncated
        _, reward, terminated, truncated, info = env.step(action)
        assert not terminated
        assert not truncated
        _, reward, terminated, truncated, info = env.step(action)
        assert terminated
        assert not truncated
        assert reward < 0.0
        assert info["episode_end_reason"] == "no_progress"
    finally:
        env.close()


def test_laser_environment_has_configurable_time_limit() -> None:
    from car_racing.envs.environment import LaserCarRacingEnv

    env = LaserCarRacingEnv(max_episode_steps=1, no_progress_steps=100)
    try:
        env.reset(seed=0)
        _, _, terminated, truncated, info = env.step(env.action_space.sample())
        assert not terminated
        assert truncated
        assert info["episode_end_reason"] == "time_limit"
    finally:
        env.close()
