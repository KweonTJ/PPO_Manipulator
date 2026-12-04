"""Shared PPO measurements, layout fingerprints and deterministic shelf evaluation."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/omx_parameter_mpl")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/omx_train_ws"))
import cv2
import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv


def now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weights_hash(policy):
    digest = hashlib.sha256()
    for name, tensor in sorted(policy.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def layout_hash(env, obs):
    layout = dict(target_id=int(env.selected + 1), initial_positions=env.initial_positions.tolist(),
                  object_yaws=env.object_yaws.tolist(), support_heights=env.support_heights.tolist(),
                  initial_qpos=env.data.qpos.tolist(), initial_observation=obs.tolist())
    return hashlib.sha256(json.dumps(layout, sort_keys=True, allow_nan=False).encode()).hexdigest()


def verify_ppo(model, expected):
    effective = {k: getattr(model, k) for k in expected}
    effective['learning_rate'] = float(model.lr_schedule(1.0))
    effective['clip_range'] = float(model.clip_range(1.0))
    if effective != expected or model.rollout_buffer.gamma != expected['gamma'] or model.rollout_buffer.gae_lambda != expected['gae_lambda']:
        raise ValueError(f'Effective PPO settings differ: {effective}')
    return effective


def test_policy(directory, plan, condition, training_seed, make_env=None, resume_partial=False):
    meta = json.loads((directory / 'training.json').read_text())
    model = PPO.load(directory / 'policy.zip', device='cpu')
    assert file_hash(directory / 'policy.zip') == meta['policy_zip_sha256'] and weights_hash(model.policy) == meta['weights_sha256']
    verify_ppo(model, meta['effective_ppo'])
    if make_env is None:
        from envs.omx_turtlebot3_v6_env import OmxTurtlebot3V6Env as make_env
    env = make_env(directory / 'config.yaml')
    assert env.base_residual_scale == 0.12
    try:
        path = directory / 'evaluation.csv'
        previous_rows = []
        if resume_partial and path.exists() and path.stat().st_size:
            with path.open(newline='') as source:
                previous_rows = list(csv.DictReader(source))
            for expected_seed, row in zip(plan['evaluation_seeds'], previous_rows):
                assert all(v is not None for v in row.values()) and float(row['seconds']) >= 0
                assert (row['condition'],int(row['training_seed']),int(row['eval_seed'])) == (condition,training_seed,expected_seed)
            assert len(previous_rows) <= len(plan['evaluation_seeds'])
        with path.open('a' if previous_rows else 'w', newline='') as output:
            writer = None
            for count, seed in enumerate(plan['evaluation_seeds'][len(previous_rows):], len(previous_rows)+1):
                obs, initial = env.reset(seed=seed)
                fingerprint = layout_hash(env, obs)
                reward_sum, abs_sum, squares, differences, clipped = 0., 0., 0., 0., 0
                previous = np.zeros(4)
                for step in range(1, env.cfg['max_episode_steps'] + 2):
                    action = model.predict(obs, deterministic=True)[0]
                    abs_sum += np.abs(action).sum(dtype=np.float64)
                    squares += np.dot(action.astype(float), action)
                    differences += np.sum((action - previous) ** 2)
                    clipped += int((np.abs(action) >= 1.).sum())
                    previous = action
                    obs, reward, done, truncated, info = env.step(action)
                    reward_sum += reward
                    if done or truncated:
                        break
                else:
                    raise RuntimeError(f'No terminal flag at {seed}')
                row = dict(condition=condition, training_seed=training_seed, eval_seed=seed,
                           initial_condition_sha256=fingerprint, target_id=initial['target_id'],
                           target_x=initial['target_x'], target_y=initial['target_y'], target_z=initial['target_z'],
                           success=int(info['is_success']), failure_reason=info['failure_reason'], final_phase=info['phase'],
                           grasped=int(info['grasped']), placed=int(info['placed']), seconds=float(env.data.time),
                           episode_return=reward_sum, steps=info['steps'], step_calls=step,
                           mean_abs_action=abs_sum / (step * 4), action_rms=np.sqrt(squares / (step * 4)),
                           action_change_rms=np.sqrt(differences / (step * 4)), clip_fraction=clipped / (step * 4),
                           live_replans=info['live_rgb_replans'], close_rgb_updates=info['close_range_target_rgb_updates'],
                           max_rotation_object_height_error_m=info['max_rotation_object_height_error'])
                if writer is None:
                    writer = csv.DictWriter(output, fieldnames=list(row))
                    if not previous_rows:
                        writer.writeheader()
                writer.writerow(row)
                output.flush()
                if count % 5 == 0:
                    save_json(directory / 'status.json', dict(stage='evaluation', episodes=count, updated=now()))
    finally:
        env.close()
    save_json(directory / 'status.json', dict(stage='completed', episodes=len(plan['evaluation_seeds']), updated=now()))
