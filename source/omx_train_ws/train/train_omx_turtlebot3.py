#!/usr/bin/env python3
"""Start fresh PPO for omx_turtlebot3; never load or overwrite legacy artifacts."""
from __future__ import annotations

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


def atomic_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/omx_turtlebot3.yaml')
    parser.add_argument('--timesteps', type=int)
    parser.add_argument('--n-envs', type=int)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--background', action='store_true')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    import yaml
    cfg = yaml.safe_load(args.config.read_text())
    run_id = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out = (args.output_dir or ROOT/'policies/latest/omx_turtlebot3'/run_id).resolve()
    if args.background:
        # Exclusive directory creation prevents accidental model replacement.
        out.mkdir(parents=True, exist_ok=False)
        command = [sys.executable, str(Path(__file__).resolve()), '--worker', '--config', str(args.config.resolve()), '--output-dir', str(out)]
        for flag, value in (('--timesteps', args.timesteps), ('--n-envs', args.n_envs), ('--device', args.device)):
            if value is not None:
                command.extend([flag, str(value)])
        with (out/'training.log').open('x') as log:
            proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    start_new_session=True, env={**os.environ, 'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '1'})
        atomic_json(out/'launcher.json', dict(pid=proc.pid, command=command, run_directory=str(out)))
        print(json.dumps(dict(pid=proc.pid, run_directory=str(out)), indent=2))
        return
    if not args.worker:
        out.mkdir(parents=True, exist_ok=False)
    elif (out/'metadata.json').exists():
        raise FileExistsError('Refusing to overwrite an existing training run')

    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
    from stable_baselines3.common.logger import configure
    from envs.omx_turtlebot3_shelf_env import OmxTurtlebot3ShelfEnv

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ppo = cfg['ppo']
    n_envs = args.n_envs or ppo['n_envs']
    timesteps = args.timesteps or ppo['total_timesteps']
    if n_envs < 1 or timesteps < 1:
        raise ValueError('n-envs and timesteps must be positive')
    device = args.device or ppo['device']
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; rerun with an explicit available device')
    scene = ROOT/cfg['scene']
    files = [args.config.resolve(), scene, ROOT/'envs/omx_turtlebot3_shelf_env.py', Path(__file__).resolve()]
    metadata = dict(name=cfg['name'], started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
                    status='initializing', fresh_weights=True, parent_checkpoint=None, device=device,
                    cuda_device=torch.cuda.get_device_name(0) if device == 'cuda' else None,
                    total_timesteps=timesteps, n_envs=n_envs, stay=cfg['stay'],
                    observation_fields=OmxTurtlebot3ShelfEnv.OBS_FIELDS, observation_size=62, action_size=4,
                    action_semantics='bounded joint-position residual on synchronized waypoint reference',
                    perception_mode=cfg['perception']['mode'], target_levels=cfg['curriculum']['target_levels'],
                    real_robot_deployable=False, config=cfg,
                    source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    atomic_json(out/'metadata.json', metadata)
    (out/'config.yaml').write_text(args.config.read_text())

    def factory(index):
        def create():
            env = OmxTurtlebot3ShelfEnv(args.config)
            return Monitor(env, str(out/f'env_{index}.monitor.csv'),
                           info_keywords=('is_success', 'max_phase', 'target_id', 'failure_reason'))
        return create

    factories = [factory(i) for i in range(n_envs)]
    vector = SubprocVecEnv(factories, start_method='spawn') if n_envs > 1 else DummyVecEnv(factories)
    vector.seed(cfg['seed'])

    class Progress(BaseCallback):
        def __init__(self):
            super().__init__()
            self.last_save = self.last_heartbeat = 0
            self.episodes = self.successes = 0
            self.phases = [0]*9
            self.failures = {}
            self.started = time.monotonic()
            self.last_model = None

        def _on_step(self):
            for done, info in zip(self.locals['dones'], self.locals['infos']):
                if done:
                    self.episodes += 1
                    self.successes += int(info.get('is_success', False))
                    self.phases[info.get('max_phase', 0)] += 1
                    reason = info.get('failure_reason') or 'success'
                    self.failures[reason] = self.failures.get(reason, 0)+1
            now = time.monotonic()
            if self.num_timesteps-self.last_save >= ppo['checkpoint_steps']:
                name = f'omx_turtlebot3_{self.num_timesteps}_steps'
                self.model.save(out/name)
                self.last_model, self.last_save = name+'.zip', self.num_timesteps
            if now-self.last_heartbeat >= 5 or self.num_timesteps == n_envs:
                atomic_json(out/'status.json', dict(status='running', pid=os.getpid(), steps=self.num_timesteps,
                            planned_steps=timesteps, episodes=self.episodes, training_successes=self.successes,
                            max_phase_histogram=self.phases, failures=self.failures, last_checkpoint=self.last_model,
                            elapsed_seconds=round(now-self.started, 1), updated_utc=datetime.now(timezone.utc).isoformat()))
                self.last_heartbeat = now
            return True

    callback = Progress()
    try:
        model = PPO('MlpPolicy', vector, device=device, seed=cfg['seed'], verbose=1,
                    learning_rate=ppo['learning_rate'], n_steps=ppo['n_steps'], batch_size=ppo['batch_size'],
                    n_epochs=ppo['n_epochs'], gamma=ppo['gamma'], gae_lambda=ppo['gae_lambda'],
                    ent_coef=ppo['ent_coef'], policy_kwargs={'net_arch': ppo['net_arch']})
        model.set_logger(configure(str(out/'metrics'), ['stdout', 'csv', 'tensorboard']))
        model.save(out/'omx_turtlebot3_initial_untrained')
        metadata['status'] = 'running'
        atomic_json(out/'metadata.json', metadata)
        model.learn(total_timesteps=timesteps, callback=callback, progress_bar=False)
        model.save(out/'omx_turtlebot3')
        metadata.update(status='training_completed_not_deployment_validated', actual_timesteps=model.num_timesteps,
                        training_episodes=callback.episodes, training_successes=callback.successes,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        atomic_json(out/'metadata.json', metadata)
        atomic_json(out/'status.json', dict(status=metadata['status'], steps=model.num_timesteps,
                    episodes=callback.episodes, training_successes=callback.successes,
                    max_phase_histogram=callback.phases, failures=callback.failures, last_checkpoint='omx_turtlebot3.zip'))
    except BaseException as exc:
        metadata.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=repr(exc))
        atomic_json(out/'metadata.json', metadata)
        atomic_json(out/'status.json', dict(status=metadata['status'], error=repr(exc), steps=callback.num_timesteps))
        raise
    finally:
        vector.close()


if __name__ == '__main__':
    main()
