"""Evaluate the frozen 400k-step v5 starting policy directly in the unchanged v6 test environment."""

import argparse
import json
from pathlib import Path
import shutil
from ppo_sweep_common import (
    ROOT,
    PPO,
    torch,
    cv2,
    weights_hash,
    file_hash,
    save_json,
    test_policy,
    verify_ppo,
)


def main(run):
    plan = json.loads((run / "plan.json").read_text())
    out = run / "parent_reference"
    out.mkdir(exist_ok=True)
    parent = ROOT / plan["parent"]
    assert file_hash(parent) == plan["parent_sha256"]
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    model = PPO.load(parent, device="cpu")
    effective = {k: getattr(model, k) for k in plan["common_ppo"]}
    effective["learning_rate"] = float(model.lr_schedule(1))
    effective["clip_range"] = float(model.clip_range(1))
    verify_ppo(model, effective)
    shutil.copy2(parent, out / "policy.zip")
    shutil.copy2(ROOT / plan["environment"], out / "config.yaml")
    save_json(
        out / "training.json",
        dict(
            policy_zip_sha256=file_hash(parent),
            weights_sha256=weights_hash(model.policy),
            effective_ppo=effective,
            v5_steps=model.num_timesteps,
            v5_pretraining_seed=model.seed,
            v6_training_steps=0,
        ),
    )
    if run.name.startswith("openai_gym_omx_"):
        from openai_gym_env import make_omx
        test_policy(out, plan, "v5_parent_unadapted", model.seed, make_env=make_omx)
    else:
        test_policy(out, plan, "v5_parent_unadapted", model.seed)
    print(out)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("run", type=Path)
    main(a.parse_args().run.resolve())
