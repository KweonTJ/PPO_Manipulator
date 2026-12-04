"""Smoke-test the environment shipped in this version, without loading the PPO trainer."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source/omx_train_ws"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=9000)
    parser.add_argument("--steps", type=int, default=5)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if (SOURCE/"OPENAI_GYM_VERSION").is_file():
        from openai_gym_env import gym as api, make_omx
        env = make_omx()
    else:
        import gymnasium as api
        sys.path.insert(0,str(SOURCE))
        from envs.omx_turtlebot3_v6_env import OmxTurtlebot3V6Env
        api.register("OMXShelf-v0", entry_point=OmxTurtlebot3V6Env)
        env = api.make("OMXShelf-v0", disable_env_checker=True)
    try:
        obs,info=env.reset(seed=args.seed)
        total=0.
        for step in range(1,args.steps+1):
            obs,r,terminated,truncated,info=env.step(np.zeros(4,np.float32))
            assert env.observation_space.contains(obs)
            total+=r
            if terminated or truncated:
                break
        print(json.dumps(dict(framework=api.__name__,version=api.__version__,environment=env.spec.id,
              class_module=type(env.unwrapped).__module__,goal_object=info["target_id"],observation=list(obs.shape),
              actions=list(env.action_space.shape),seed=args.seed,steps=step,seconds=float(env.unwrapped.data.time),
              test_action="zero",reward=total,gym_loaded="gym" in sys.modules,
              gymnasium_loaded="gymnasium" in sys.modules),ensure_ascii=False,indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    main()
