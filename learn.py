"""Train bounded PPO leg-torque corrections on randomized MuJoCo stairs."""
import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from controller import Walker
from gait import Course


def observation(robot):
    d = robot.data
    ref, support, _ = robot.gait.sample(d.time)
    phase = max(0., d.time - robot.gait.settle) / robot.gait.period * 2*np.pi
    foot_error = ref[3:9] - d.xpos[robot.feet].ravel()
    return np.concatenate((d.qpos[3:7], d.qvel[:6], d.qpos[robot.qa[:12]],
                           d.qvel[robot.va[:12]], ref[:3]-d.subtree_com[robot.root],
                           foot_error, [np.sin(phase), np.cos(phase),
                                        float(support == 0), float(support == 1),
                                        robot.course.rise, robot.course.tread])).astype(np.float32)


def residual_torque(action):
    return 3. * np.clip(action, -1., 1.)


class ResidualEnv(gym.Env):
    """Apply one bounded PPO correction over four physics steps."""

    def __init__(self):
        self.action_space = spaces.Box(-1., 1., (12,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (49,), dtype=np.float32)
        self.robot = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        course = Course(rise=rng.uniform(.045, .12), tread=rng.uniform(.28, .32),
                        count=int(rng.integers(2, 6)), start=rng.uniform(.8, 1.5))
        self.robot = Walker(course, friction=rng.uniform(.8, 1.1), mass_scale=rng.uniform(.92, 1.08))
        return observation(self.robot), {}

    def step(self, action):
        r = self.robot
        before = r.data.qpos[0]
        correction = residual_torque(action)
        for _ in range(4):
            r.step(correction)
        obs = observation(r)
        reward = 10.*(r.data.qpos[0]-before) - .01*np.mean(np.square(action))
        reward -= .04*np.linalg.norm(obs[34:43])
        done = r.result is not None
        if done:
            reward += 25 if r.result == "complete" else -25
        return obs, float(reward), done, False, {"result": r.result}


def main():
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=250_000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--resume", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.steps < 1 or args.workers < 1:
        p.error("steps and workers must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    env = make_vec_env(ResidualEnv, n_envs=args.workers, seed=args.seed,
                       vec_env_cls=SubprocVecEnv if args.workers > 1 else None)
    try:
        if args.resume:
            model = PPO.load(args.resume, env=env, device="cpu")
        else:
            model = PPO("MlpPolicy", env, seed=args.seed, device="cpu", verbose=1,
                        n_steps=256, batch_size=64, learning_rate=.0002,
                        policy_kwargs=dict(net_arch=[64, 64], log_std_init=-1.5))
        callback = CheckpointCallback(max(1, 25000//args.workers), str(args.out))
        model.learn(args.steps, callback=callback, reset_num_timesteps=args.resume is None)
        model.save(args.out/"final_model")
    finally:
        env.close()


if __name__ == "__main__":
    main()
