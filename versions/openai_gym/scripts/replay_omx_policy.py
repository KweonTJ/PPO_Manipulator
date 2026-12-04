"""Replay one archived OMX actor using only its own simulation API and PyTorch."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"source/omx_train_ws"


def actor_from_zip(path):
    # The 12 policies use SB3's FlattenExtractor, two 128-unit Tanh layers and a Gaussian mean.
    with ZipFile(path) as archive, archive.open("policy.pth") as stream:
        state = torch.load(stream, map_location="cpu", weights_only=True)
    actor = nn.Sequential(nn.Linear(69,128), nn.Tanh(), nn.Linear(128,128), nn.Tanh(), nn.Linear(128,4))
    for layer,key in ((actor[0],"mlp_extractor.policy_net.0"),(actor[2],"mlp_extractor.policy_net.2"),(actor[4],"action_net")):
        layer.load_state_dict({name:state[f"{key}.{name}"] for name in ("weight","bias")})
    return actor.eval()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition",default="gamma_low")
    parser.add_argument("--training-seed",type=int,default=642)
    parser.add_argument("--layout",type=int,default=9000)
    args=parser.parse_args()
    sweep=ROOT/json.loads((ROOT/"experiment.json").read_text())["sweep"]
    plan=json.loads((sweep/"plan.json").read_text())
    if args.condition not in plan["conditions"] or args.training_seed not in plan["training_seeds"] or args.layout not in plan["evaluation_seeds"]:
        parser.error("Choose a setting, training seed and evaluation layout in the archived plan.")
    directory=sweep/args.condition/str(args.training_seed)
    model=directory/"policy.zip"
    weight_file_hash=hashlib.sha256(model.read_bytes()).hexdigest()
    assert weight_file_hash==json.loads((directory/"training.json").read_text())["policy_zip_sha256"]
    with (directory/"evaluation.csv").open() as f:
        reference=next(row for row in csv.DictReader(f) if int(row["eval_seed"])==args.layout)
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    actor=actor_from_zip(model)
    if (SOURCE/"OPENAI_GYM_VERSION").is_file():
        from openai_gym_env import gym as api, make_omx
        env=make_omx(directory/"config.yaml")
    else:
        import gymnasium as api
        sys.path.insert(0,str(SOURCE))
        from envs.omx_turtlebot3_v6_env import OmxTurtlebot3V6Env
        env=OmxTurtlebot3V6Env(directory/"config.yaml")
    try:
        obs,_=env.reset(seed=args.layout)
        total=0.
        with torch.inference_mode():
            for calls in range(1,env.unwrapped.cfg["max_episode_steps"]+2):
                mean=actor(torch.as_tensor(obs).reshape(1,69)).numpy()[0]
                action=np.clip(mean,env.action_space.low,env.action_space.high)
                obs,reward,terminated,truncated,info=env.step(action)
                total+=reward
                if terminated or truncated:
                    break
        assert terminated or truncated
        assert bool(info["is_success"])==bool(int(reference["success"]))
        assert calls==int(reference["step_calls"]) and abs(total-float(reference["episode_return"]))<1e-5
        seconds=float(env.unwrapped.data.time)
        assert abs(seconds-float(reference["seconds"]))<1e-8
        print(json.dumps(dict(backend=api.__name__,version=api.__version__,condition=args.condition,
              training_seed=args.training_seed,layout=args.layout,model_sha256=weight_file_hash,steps=calls,
              success=bool(info["is_success"]),seconds=seconds,episode_return=total,matched_stored_evaluation=True,
              gym_loaded="gym" in sys.modules,gymnasium_loaded="gymnasium" in sys.modules,
              sb3_loaded="stable_baselines3" in sys.modules),ensure_ascii=False,indent=2))
    finally:
        env.close()


if __name__=="__main__":
    main()
