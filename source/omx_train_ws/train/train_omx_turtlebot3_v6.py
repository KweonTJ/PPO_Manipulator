#!/usr/bin/env python3
"""Adapt v5 weights to the v6 modestly faster travel profile."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train.train_omx_turtlebot3 import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/omx_turtlebot3_v6.yaml')
    parser.add_argument('--init-model', type=Path, help='Optional compatible v5 weights for speed adaptation')
    parser.add_argument('--timesteps', type=int)
    parser.add_argument('--n-envs', type=int)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    import yaml
    cfg = yaml.safe_load(args.config.read_text())
    if cfg['name'] != 'omx_turtlebot3_v6':
        raise ValueError('v6 configuration required')
    name = cfg['name']
    ppo = cfg['ppo']
    n_envs = args.n_envs if args.n_envs is not None else ppo['n_envs']
    timesteps = args.timesteps if args.timesteps is not None else ppo['total_timesteps']
    if min(n_envs, timesteps) < 1:
        raise ValueError('n-envs and timesteps must be positive')
    out = (args.output_dir or ROOT/'policies/latest'/name/datetime.now().strftime('%Y%m%d_%H%M%S_%f')).resolve()
    if args.background:
        out.mkdir(parents=True, exist_ok=False)
        command = [sys.executable, str(Path(__file__).resolve()), '--worker', '--config',
                   str(args.config.resolve()), '--output-dir', str(out), '--n-envs', str(n_envs),
                   '--timesteps', str(timesteps)]
        if args.init_model:
            command.extend(['--init-model', str(args.init_model.resolve())])
        if args.device:
            command.extend(['--device', args.device])
        with (out/'training.log').open('x') as log:
            proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, env={**os.environ, 'OMP_NUM_THREADS': '1',
                                                                'PYTHONUNBUFFERED': '1'})
        atomic_json(out/'launcher.json', dict(pid=proc.pid, command=command, run_directory=str(out)))
        print(json.dumps(dict(pid=proc.pid, run_directory=str(out)), indent=2))
        return
    if not args.worker:
        out.mkdir(parents=True, exist_ok=False)
    elif (out/'metadata.json').exists():
        raise FileExistsError('Refusing to overwrite an existing training run')

    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from envs.omx_turtlebot3_v6_env import OmxTurtlebot3V6Env

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = args.device or ppo['device']
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    files = [args.config.resolve(), ROOT/cfg['scene'], (ROOT/cfg['scene']).with_name('manifest.json'),
             ROOT/'envs/omx_turtlebot3_shelf_env.py', ROOT/'envs/omx_turtlebot3_v1_env.py',
             ROOT/'envs/omx_turtlebot3_v2_env.py', ROOT/'envs/omx_turtlebot3_v3_env.py', ROOT/'envs/omx_turtlebot3_v4_env.py', ROOT/'envs/omx_turtlebot3_v5_env.py', ROOT/'envs/omx_turtlebot3_v6_env.py', ROOT/'train/train_omx_turtlebot3.py',
             ROOT/'scripts/build_omx_turtlebot3_v6_scene.py',
             ROOT/'assets/mjcf/omx_turtlebot3_v6/source/alignment_core.py',
             ROOT/'assets/mjcf/omx_turtlebot3_v3/source/alignment_core.py', Path(__file__).resolve()]
    metadata = dict(name=name, status='initializing', pid=os.getpid(),
                    started_utc=datetime.now(timezone.utc).isoformat(), fresh_weights=args.init_model is None,
                    parent_checkpoint=None if args.init_model is None else str(args.init_model.resolve()),
                    parent_checkpoint_sha256=None if args.init_model is None else hashlib.sha256(args.init_model.read_bytes()).hexdigest(),
                    speed_profile=cfg['control_speed'], total_timesteps=timesteps, n_envs=n_envs, device=device,
                    cuda_device=torch.cuda.get_device_name(0) if device == 'cuda' else None,
                    observation_fields=OmxTurtlebot3V6Env.OBS_FIELDS,
                    observation_size=sum(size for _, size in OmxTurtlebot3V6Env.OBS_FIELDS), action_size=4,
                    action_semantics='4 arm residuals; fixed base; pitch joints masked during yaw transport',
                    base_fixed=True, object_count=2, marker_ids=[1, 2], active_shelf_levels=[2], depth_used=False,
                    base_odometry_used=False, placement_distribution='conditioned_random_xyz_and_upright_yaw',
                    observation_image_based=False, pixel_corner_pnp_surrogate=True,
                    fixture_mocap_only=True, object_attachment=False,
                    perception_mode=cfg['perception']['mode'], real_robot_deployable=False, config=cfg,
                    source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    atomic_json(out/'metadata.json', metadata)
    (out/'config.yaml').write_text(args.config.read_text())

    def factory(index):
        def create():
            return Monitor(OmxTurtlebot3V6Env(out/'config.yaml'), str(out/f'env_{index}.monitor.csv'),
                           info_keywords=('is_success', 'max_phase', 'target_id', 'target_level',
                                          'overview_confirmed', 'rotation_complete', 'failure_reason',
                                          'max_rotation_object_height_error', 'max_rotation_eef_height_error',
                                          'target_x', 'target_y', 'target_z', 'close_range_target_rgb_updates',
                                          'layout_attempts', 'live_rgb_replans'))
        return create

    vector = SubprocVecEnv([factory(i) for i in range(n_envs)], start_method='spawn') if n_envs > 1 else DummyVecEnv([factory(0)])
    vector.seed(cfg['seed'])

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.started = time.monotonic()
            self.last_save = self.last_heartbeat = 0
            self.episodes = self.successes = self.overviews = self.completed_rotations = 0
            self.max_rotation_height_error = 0.
            self.levels = {str(level): dict(episodes=0, successes=0) for level in (2,)}
            self.failures = {}
            self.last_model = None
            self.envelope = {axis: dict(min=None, max=None) for axis in ('x', 'y', 'z')}
            self.rgb_reobserved_episodes = 0

        def report(self, status='running'):
            return dict(status=status, pid=os.getpid(), steps=self.num_timesteps, planned_steps=timesteps,
                        episodes=self.episodes, training_successes=self.successes, by_level=self.levels,
                        confirmed_overviews=self.overviews, completed_rotations=self.completed_rotations,
                        base_fixed=True, object_count=2, active_shelf_levels=[2],
                        max_rotation_height_error_m=self.max_rotation_height_error,
                        target_xyz_envelope_m=self.envelope, rgb_reobserved_episodes=self.rgb_reobserved_episodes,
                        failures=self.failures, last_checkpoint=self.last_model,
                        elapsed_seconds=round(time.monotonic()-self.started, 1),
                        updated_utc=datetime.now(timezone.utc).isoformat())

        def _on_step(self):
            for done, info in zip(self.locals['dones'], self.locals['infos']):
                if done:
                    self.episodes += 1
                    self.rgb_reobserved_episodes += int(info['close_range_target_rgb_updates'] >= 3)
                    for axis, bounds in self.envelope.items():
                        value = info[f'target_{axis}']
                        bounds['min'] = value if bounds['min'] is None else min(bounds['min'], value)
                        bounds['max'] = value if bounds['max'] is None else max(bounds['max'], value)
                    success = int(info['is_success'])
                    self.successes += success
                    self.overviews += int(info['overview_confirmed'])
                    self.completed_rotations += int(info['rotation_complete'])
                    self.max_rotation_height_error = max(self.max_rotation_height_error, info['max_rotation_object_height_error'])
                    level = self.levels[str(info['target_level'])]
                    level['episodes'] += 1
                    level['successes'] += success
                    reason = info['failure_reason'] or 'success'
                    self.failures[reason] = self.failures.get(reason, 0)+1
            if self.num_timesteps-self.last_save >= ppo['checkpoint_steps']:
                checkpoint = f'{name}_{self.num_timesteps}_steps'
                self.model.save(out/checkpoint)
                self.last_model, self.last_save = checkpoint+'.zip', self.num_timesteps
            now = time.monotonic()
            if now-self.last_heartbeat >= 5 or self.num_timesteps == n_envs:
                atomic_json(out/'status.json', self.report())
                self.last_heartbeat = now
            return True

    callback = Progress()
    try:
        if args.init_model:
            model = PPO.load(args.init_model, env=vector, device=device, seed=cfg['seed'],
                             learning_rate=ppo['learning_rate'])
            metadata['parent_checkpoint_steps'] = int(model.num_timesteps)
        else:
            model = PPO('MlpPolicy', vector, device=device, seed=cfg['seed'], verbose=1,
                    learning_rate=ppo['learning_rate'], n_steps=ppo['n_steps'], batch_size=ppo['batch_size'],
                    n_epochs=ppo['n_epochs'], gamma=ppo['gamma'], gae_lambda=ppo['gae_lambda'],
                    ent_coef=ppo['ent_coef'], policy_kwargs={'net_arch': ppo['net_arch']})
        model.set_logger(configure(str(out/'metrics'), ['stdout', 'csv', 'tensorboard']))
        model.save(out/f'{name}_initial_transferred' if args.init_model else out/f'{name}_initial_untrained')
        metadata['status'] = 'running'
        atomic_json(out/'metadata.json', metadata)
        model.learn(total_timesteps=timesteps, callback=callback, progress_bar=False)
        model.save(out/name)
        callback.last_model = name+'.zip'
        metadata.update(status='training_completed_not_deployment_validated',
                        actual_timesteps=model.num_timesteps, by_level=callback.levels,
                        parent_plus_adaptation_steps=metadata.get('parent_checkpoint_steps', 0)+model.num_timesteps,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(out/'metadata.json', metadata)
        atomic_json(out/'status.json', callback.report(metadata['status']))
    except BaseException as exc:
        metadata.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=repr(exc))
        atomic_json(out/'metadata.json', metadata)
        atomic_json(out/'status.json', {**callback.report(metadata['status']), 'error': repr(exc)})
        raise
    finally:
        vector.close()


if __name__ == '__main__':
    main()
