#!/usr/bin/env python3
"""Paired v6 residual-scale ablation. Default: six smoke episodes. --full: 150 episodes."""
import argparse
from collections import Counter
import copy
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def summarize(rows, scales, seeds):
    grouped = {s: {r['seed']: r for r in rows if r['residual_scale'] == s} for s in scales}
    if any(set(group) != set(seeds) for group in grouped.values()):
        raise ValueError('Incomplete or mismatched seed groups')
    common = sorted(seed for seed in seeds if all(grouped[s][seed]['cycle_success'] for s in scales))
    conditions = []
    for scale in scales:
        values = list(grouped[scale].values())
        times = [grouped[scale][seed]['cycle_time_s'] for seed in common]
        delta = [grouped[scale][seed]['cycle_time_s']-grouped[0.0][seed]['cycle_time_s'] for seed in common]
        conditions.append(dict(residual_scale=scale, episodes=len(values),
                               successes=sum(r['cycle_success'] for r in values),
                               success_rate=sum(r['cycle_success'] for r in values)/len(values),
                               mean_total_reward=sum(r['total_reward'] for r in values)/len(values),
                               outcomes=dict(Counter(r['failure_reason'] or 'success' for r in values)),
                               common_success_mean_time_s=sum(times)/len(times) if times else None,
                               common_success_mean_delta_s=sum(delta)/len(delta) if delta else None))
    return dict(conditions=conditions, common_success_n=len(common), common_success_seeds=common)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--check-env', action='store_true')
    parser.add_argument('--openai-gym', action='store_true',
                        default=(ROOT/'source/omx_train_ws/OPENAI_GYM_VERSION').is_file(),
                        help='Use the original Gym registration of the OMX v6 task')
    parser.add_argument('--resume', type=Path, help='Continue an interrupted run from its verified episode records')
    args = parser.parse_args()
    plan = json.loads((ROOT/'configs/v6_ablation.json').read_text())
    scales = plan['scales']
    seeds = plan['evaluation_seeds' if args.full else 'smoke_seeds']
    if len(set(scales)) != len(scales) or 0.0 not in scales or len(set(seeds)) != len(seeds):
        raise ValueError('Unique scales including 0.0 and unique seeds are required')
    kind = 'full' if args.full else 'smoke'
    prefix = 'openai_gym_scale_' if args.openai_gym else 'v6_'
    if args.resume:
        out = args.resume.resolve()
        if out.parent != ROOT/'data/runs' or not out.is_dir() or not out.name.startswith(prefix):
            raise ValueError('Expected an existing project run directory')
    else:
        run_id = f"{prefix}{kind}_"+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
        out = ROOT/'data/runs'/run_id
        out.mkdir(parents=True, exist_ok=False)
    run_id = out.name
    sys.path.insert(0, str(ROOT/plan['source_root']))
    import numpy as np
    import torch
    import yaml
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_checker import check_env
    if args.openai_gym:
        from openai_gym_env import make_omx as make_env
    else:
        from envs.omx_turtlebot3_v6_env import OmxTurtlebot3V6Env as make_env

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model_file = ROOT/plan['model']
    cfg = yaml.safe_load((ROOT/plan['config']).read_text())
    if any(not np.isfinite(s) or not 0 <= s <= cfg['residual_scale'] for s in scales):
        raise ValueError('Scale outside the v6 ablation range')
    policy = PPO.load(model_file, device=plan['device'])
    provenance = dict(run_id=run_id, kind=kind, status='running', seeds=seeds, scales=scales,
                      deterministic=plan['deterministic'], simulation_only=True,
                      model_sha256=hashlib.sha256(model_file.read_bytes()).hexdigest(),
                      script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      source_transfer_manifest_sha256=hashlib.sha256((ROOT/'data/transfer_manifest.json').read_bytes()).hexdigest(),
                      control_period_s=cfg['physics_timestep']*cfg['frame_skip'],
                      packages={n: importlib.metadata.version(n) for n in
                                ('gymnasium', 'mujoco', 'stable-baselines3', 'torch', 'numpy', 'opencv-python', 'scipy')})
    envs = {}
    if args.openai_gym:
        provenance.update(backend='OpenAI Gym', env_id='OMXShelf-v0')
        provenance['packages']['gym'] = importlib.metadata.version('gym')
    rows = []
    if args.resume:
        previous = json.loads((out/'metadata.json').read_text())
        for field in ('run_id','kind','seeds','scales','model_sha256','packages','control_period_s','deterministic','source_transfer_manifest_sha256'):
            if previous[field] != provenance[field]:
                raise ValueError(f'Cannot resume with different {field}')
        if previous['status'] == 'completed':
            raise ValueError('Run already completed')
        records = [json.loads(line) for line in (out/'episodes.jsonl').read_text().splitlines()]
        with (out/'episodes.csv').open(newline='') as source:
            csv_rows = list(csv.DictReader(source))
        if len(csv_rows) != len(records):
            raise ValueError('Incomplete CSV / JSONL pair')
        schedule = [(seed,scale) for seed in seeds for scale in scales]
        for csv_row, record, (seed,scale) in zip(csv_rows, records, schedule, strict=False):
            row = {k:record[k] for k in csv_row}
            if (row['seed'],row['residual_scale']) != (seed,scale) or any(str(row[k])!=v for k,v in csv_row.items()):
                raise ValueError('Existing episodes differ between files or from the planned order')
            rows.append(row)
        if len(rows) != len(records):
            raise ValueError('Extra records outside the schedule')
        provenance['resume_history'] = previous.get('resume_history', [])+[dict(completed_prefix=len(rows), previous_script_sha256=previous['script_sha256'], utc=datetime.now(timezone.utc).isoformat())]
    write_json(out/'metadata.json', provenance)
    seen = {(r['seed'],r['residual_scale']):r for r in rows}
    try:
        for scale in scales:
            condition = copy.deepcopy(cfg)
            condition['residual_scale'] = scale
            config_path = out/f'config_scale_{scale:.2f}.yaml'
            if args.resume:
                if yaml.safe_load(config_path.read_text()) != condition:
                    raise ValueError('Saved environment configuration differs')
            else:
                config_path.write_text(yaml.safe_dump(condition, allow_unicode=True, sort_keys=False))
            env = make_env(config_path)
            assert env.base_residual_scale == scale and env.cfg['residual_scale'] == scale
            assert env.observation_space.shape == policy.observation_space.shape == (69,)
            assert env.action_space.shape == policy.action_space.shape == (4,)
            envs[scale] = env
        if args.check_env:
            probe = envs[scales[-1]]
            if args.openai_gym:
                from ppo_optimizer_env import OptimizerEnv
                probe = OptimizerEnv(probe)
            check_env(probe, warn=True, skip_render_check=True)
        mode = 'a' if args.resume else 'x'
        with (out/'episodes.csv').open(mode, newline='') as csv_file, (out/'episodes.jsonl').open(mode) as json_file:
            writer = None
            for trial, seed in enumerate(seeds, 1):
                expected = None
                for scale in scales:
                    if (seed,scale) in seen:
                        fingerprint = seen[(seed,scale)]['initial_condition_sha256']
                        if expected is not None and fingerprint != expected:
                            raise ValueError(f'Saved initial condition differs for seed {seed}')
                        expected = fingerprint
                        continue
                    env = envs[scale]
                    obs, initial = env.reset(seed=seed)
                    layout = dict(target_id=initial['target_id'], initial_positions=env.initial_positions.tolist(),
                                  object_yaws=env.object_yaws.tolist(), support_heights=env.support_heights.tolist(),
                                  initial_qpos=env.data.qpos.tolist(), initial_observation=obs.tolist())
                    fingerprint = hashlib.sha256(json.dumps(layout, sort_keys=True, allow_nan=False).encode()).hexdigest()
                    if expected is not None and fingerprint != expected:
                        raise AssertionError(f'Initial conditions differ for seed {seed}')
                    expected = fingerprint
                    total_reward, phases = 0., Counter()
                    terminated = truncated = False
                    for calls in range(1, cfg['max_episode_steps']+2):
                        phases[env.phase.name] += 1
                        action = np.zeros(4, dtype=np.float32) if scale == 0. else policy.predict(obs, deterministic=True)[0]
                        obs, reward, terminated, truncated, info = env.step(action)
                        total_reward += reward
                        if terminated or truncated:
                            break
                    if not (terminated or truncated):
                        raise RuntimeError('Environment did not finish at its episode limit')
                    row = dict(trial=trial, seed=seed, residual_scale=scale,
                               controller='reference' if scale == 0. else 'ppo_residual',
                               target_id=info['target_id'], cycle_success=bool(info['is_success']),
                               grasped=bool(info['grasped']), placed=bool(info['placed']),
                               cycle_time_s=float(env.data.time), total_reward=float(total_reward),
                               failure_reason=info['failure_reason'], terminated=bool(terminated), truncated=bool(truncated),
                               steps=info['steps'], step_calls=calls, initial_condition_sha256=fingerprint,
                               target_x=info['target_x'], target_y=info['target_y'], target_z=info['target_z'],
                               max_rotation_height_error_m=info['max_rotation_object_height_error'])
                    if writer is None:
                        writer = csv.DictWriter(csv_file, fieldnames=list(row))
                        if csv_file.tell() == 0:
                            writer.writeheader()
                    writer.writerow(row)
                    csv_file.flush()
                    json_file.write(json.dumps(dict(**row, initial=layout, final_info=info, phase_step_calls=dict(phases)), allow_nan=False)+'\n')
                    json_file.flush()
                    rows.append(row)
                    print(f"{trial}/{len(seeds)} seed={seed} scale={scale:.2f} success={row['cycle_success']} time={row['cycle_time_s']:.2f}s {row['failure_reason']}", flush=True)
        summary = summarize(rows, scales, seeds)
        write_json(out/'summary.json', dict(run_id=run_id, kind=kind, **summary))
        provenance.update(status='completed', completed_episodes=len(rows), paired_initial_conditions_verified=True,
                          finished_utc=datetime.now(timezone.utc).isoformat())
        print(json.dumps(summary, indent=2))
    except BaseException as exc:
        provenance.update(status='incomplete', error=repr(exc), completed_episodes=len(rows))
        raise
    finally:
        for env in envs.values():
            env.close()
        write_json(out/'metadata.json', provenance)
    print(out)


if __name__ == '__main__':
    main()
