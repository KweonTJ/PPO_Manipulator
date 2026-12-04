"""Reproduce the OMX v6 parameter sweep with gym.make and the original MuJoCo scene."""
import argparse
import io
import pickle
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import importlib.metadata
import json
import multiprocessing
from pathlib import Path
import traceback

from ppo_sweep_common import (
    ROOT, BaseCallback, DummyVecEnv, Monitor, PPO, configure,
    cv2, file_hash, layout_hash, now, np, save_json, test_policy, torch, verify_ppo,
    weights_hash, yaml,
)
from openai_gym_env import CONFIG, OMX_ID, OMX_SOURCE, gym, make_omx
from ppo_optimizer_env import OptimizerEnv
from ppo_training_checkpoint import write_checkpoint, restore_training


class Progress(BaseCallback):
    def __init__(self, directory):
        super().__init__()
        self.directory = directory

    def _on_training_start(self):
        if self.model.num_timesteps:
            return
        layouts = [
            layout_hash(monitor.env.native.unwrapped, observation)
            for monitor, observation in zip(self.training_env.envs, self.model._last_obs, strict=True)
        ]
        save_json(self.directory / "initial_training_layouts.json", layouts)

    def _on_rollout_end(self):
        save_json(self.directory / "status.json", {"stage": "training", "steps": self.num_timesteps})

    def _on_rollout_start(self):
        if self.num_timesteps and self.num_timesteps % 8192 == 0:
            write_checkpoint(self.directory, self.model, self.training_env)

    def _on_step(self):
        return True


def backend_check(parent, seeds):
    """Replay the same actions to termination on both backends, before training."""
    import mujoco
    native = make_omx()
    policy = PPO.load(parent, device="cpu")
    import gymnasium
    if (OMX_SOURCE / "OPENAI_GYM_VERSION").is_file():
        native.close()
        # The single-backend release is intentionally usable without its sibling.
        env = make_omx()
        try:
            obs, _ = env.reset(seed=seeds[0])
            assert env.observation_space.contains(obs)
            assert isinstance(env.unwrapped, gym.Env) and not isinstance(env.unwrapped, gymnasium.Env)
            return dict(id=env.spec.id, gym_version=gym.__version__, engine_version=mujoco.mj_versionString(),
                        check="standalone_native_contract", comparison="see the preserved paired backend_check.json")
        finally:
            env.close()
    from envs.omx_turtlebot3_v6_env import OmxTurtlebot3V6Env
    reference = OmxTurtlebot3V6Env(CONFIG)
    assert isinstance(reference, gymnasium.Env) and not isinstance(native.unwrapped, gymnasium.Env)
    episodes = []
    try:
        for seed in seeds:
            obs, info = native.reset(seed=seed)
            other, _ = reference.reset(seed=seed)
            assert native.observation_space.contains(obs)
            assert layout_hash(native.unwrapped, obs) == layout_hash(reference, other)
            max_obs = float(np.max(np.abs(obs-other)))
            max_reward = max_qpos = 0.
            terminated = truncated = False
            for step in range(1, native.unwrapped.cfg["max_episode_steps"] + 2):
                action = policy.predict(obs, deterministic=True)[0]
                assert native.action_space.contains(action)
                obs, reward, terminated, truncated, info = native.step(action)
                other, other_reward, other_term, other_trunc, other_info = reference.step(action)
                assert native.observation_space.contains(obs) and np.isfinite(reward)
                assert all(isinstance(flag, (bool, np.bool_)) for flag in (terminated, truncated))
                assert (terminated, truncated) == (other_term, other_trunc)
                assert (info["phase"], info["failure_reason"], info["is_success"]) == (
                    other_info["phase"], other_info["failure_reason"], other_info["is_success"])
                max_obs = max(max_obs, float(np.max(np.abs(obs-other))))
                max_reward = max(max_reward, abs(float(reward-other_reward)))
                max_qpos = max(max_qpos, float(np.max(np.abs(native.unwrapped.data.qpos-reference.data.qpos))))
                if terminated or truncated:
                    break
            assert terminated or truncated
            assert max(max_obs, max_reward, max_qpos) < 1e-8
            episodes.append(dict(seed=seed, steps=step, max_abs_observation=max_obs,
                                 max_abs_reward=max_reward, max_abs_qpos=max_qpos,
                                 seconds=float(native.unwrapped.data.time), success=bool(info["is_success"])))
        return dict(id=native.spec.id, native_class=type(native.unwrapped).__module__,
                    env_mro=[f"{c.__module__}.{c.__name__}" for c in type(native.unwrapped).__mro__],
                    gym_version=gym.__version__, engine_version=mujoco.mj_versionString(),
                    observation_space=str(native.observation_space), action_space=str(native.action_space),
                    box_type=type(native.action_space).__module__, reset_values=2, step_values=5,
                    reference_model_sha256=file_hash(parent), episodes=episodes)
    finally:
        native.close()
        reference.close()


def train_native(directory, plan, condition, seed):
    params = plan["common_ppo"] | plan["conditions"][condition]["override"]
    cfg = yaml.safe_load((ROOT / plan["environment"]).read_text())
    cfg["seed"] = seed
    cfg["ppo"].update(params, total_timesteps=plan["timesteps_per_model"], device="cpu", n_envs=plan["n_envs"])
    config = directory / "config.yaml"
    config.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))

    def monitor(index):
        return Monitor(OptimizerEnv(make_omx(config)), str(directory / f"env_{index}.monitor.csv"),
                       info_keywords=("is_success", "failure_reason", "target_id", "max_phase"))

    vec = DummyVecEnv([lambda i=i: monitor(i) for i in range(plan["n_envs"])])
    try:
        saved = directory / "checkpoint.pkl"
        checkpoint = pickle.loads(saved.read_bytes()) if saved.exists() else None
        initial = io.BytesIO(checkpoint["model"]) if checkpoint else ROOT / plan["parent"]
        model = PPO.load(initial, env=vec, device="cpu", seed=seed, **params)
        assert model.num_timesteps == (checkpoint["steps"] if checkpoint else 400000)
        assert model.policy_kwargs["net_arch"] == [128, 128]
        meta = dict(condition=condition, training_seed=seed, parent_sha256=plan["parent_sha256"],
                    parent_steps=model.num_timesteps, initial_weights_sha256=weights_hash(model.policy),
                    effective_ppo=verify_ppo(model, params), n_envs=vec.num_envs, backend=OMX_ID,
                    optimizer_updates_at_start=model._n_updates, started_utc=now())
        if checkpoint:
            meta = json.loads((directory / "training.json").read_text())
            meta.setdefault("resumed_from_steps", []).append(checkpoint["steps"])
        save_json(directory / "training.json", meta)
        model.set_logger(configure(str(directory / "metrics"), ["csv"]))
        remaining = plan["timesteps_per_model"]
        if checkpoint:
            restore_training(checkpoint, model, vec)
            remaining -= checkpoint["steps"]
        model.learn(total_timesteps=remaining, callback=Progress(directory), reset_num_timesteps=not bool(checkpoint))
        assert model.num_timesteps == plan["timesteps_per_model"]
        model.save(directory / "policy.zip")
        model.logger.close()
        final_hash = weights_hash(model.policy)
        assert final_hash != meta["initial_weights_sha256"]
        meta["last_update_metrics"] = {k: float(v) for k,v in model.logger.name_to_value.items() if k.startswith("train/")}
        meta.update(steps=model.num_timesteps, optimizer_updates_at_end=model._n_updates,
                    weights_sha256=final_hash, policy_zip_sha256=file_hash(directory / "policy.zip"),
                    finished_utc=now())
        save_json(directory / "training.json", meta)
    finally:
        vec.close()


def worker(job):
    run, plan, condition, seed = job
    directory = run / condition / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    status = directory / "status.json"
    if status.exists() and json.loads(status.read_text()).get("stage") == "completed":
        return f"{condition}/{seed} already complete"
    with (directory / "worker.log").open("a", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            meta = directory / "training.json"
            if not meta.exists() or "policy_zip_sha256" not in json.loads(meta.read_text()):
                train_native(directory, plan, condition, seed)
            test_policy(directory, plan, condition, seed, make_env=make_omx, resume_partial=True)
        except Exception as exc:
            traceback.print_exc()
            save_json(status, {"stage": "failed", "error": repr(exc)})
            raise
    return f"{condition}/{seed}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    plan = json.loads((ROOT / "configs/v6_ppo_sweep.json").read_text())
    eval_plan = json.loads((ROOT / plan["evaluation_plan"]).read_text())
    plan["evaluation_seeds"] = eval_plan["evaluation_seeds"]
    assert not set(plan["training_seeds"]) & set(plan["evaluation_seeds"])
    parent = ROOT / plan["parent"]
    assert file_hash(parent) == plan["parent_sha256"]
    run = args.resume.resolve() if args.resume else ROOT / "data/runs" / datetime.now(
        timezone.utc).strftime("openai_gym_omx_%Y%m%dT%H%M%S_%fZ")
    if args.resume:
        if run.parent != ROOT / "data/runs" or not run.name.startswith("openai_gym_omx_"):
            parser.error("Use a prior OpenAI Gym experiment directory")
        assert plan == json.loads((run / "plan.json").read_text())
    else:
        run.mkdir()
        save_json(run / "plan.json", plan)
    print(run, flush=True)
    check = backend_check(parent, eval_plan["smoke_seeds"])
    save_json(run / "backend_check.json", check)
    jobs = [(run, plan, c, s) for s in plan["training_seeds"] for c in plan["conditions"]]
    if args.resume:
        jobs.sort(key=lambda j: (run / j[2] / str(j[3]) / "policy.zip").exists())
    manifest = dict(status="running", started_utc=now(), environment=OMX_ID,
                    model_count=len(jobs), total_new_steps=len(jobs)*plan["timesteps_per_model"],
                    source_sha256={p.name:file_hash(p) for p in sorted((OMX_SOURCE / "envs").glob("omx_turtlebot3_*_env.py"))},
                    scene_sha256=file_hash(OMX_SOURCE / yaml.safe_load(CONFIG.read_text())["scene"]),
                    config_sha256=file_hash(CONFIG), workers=args.workers,
                    packages={k:importlib.metadata.version(k) for k in
                              ("gym", "gymnasium", "mujoco", "stable-baselines3", "torch", "numpy", "opencv-python")})
    if args.resume and (run / "run.json").exists():
        previous = json.loads((run / "run.json").read_text())
        manifest["started_utc"] = previous["started_utc"]
        manifest["restarts_utc"] = [*previous.get("restarts_utc", []), now()]
    save_json(run / "run.json", manifest)
    try:
        with multiprocessing.get_context("fork").Pool(min(args.workers, len(jobs))) as pool:
            results = pool.imap_unordered(worker, jobs)
            finished = 0
            while finished < len(jobs):
                try:
                    print(results.next(timeout=30), flush=True)
                    finished += 1
                except multiprocessing.TimeoutError:
                    print(now(), "finished jobs", finished, "/", len(jobs), flush=True)
    except BaseException as exc:
        save_json(run / "run.json", manifest | {"status": "failed", "error": repr(exc)})
        raise
    save_json(run / "run.json", manifest | {"status": "completed", "finished_utc": now()})


if __name__ == "__main__":
    main()
