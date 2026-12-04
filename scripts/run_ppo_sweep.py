"""Train paired PPO variants from the v5 checkpoint, then test the saved policies in MuJoCo."""
import argparse
import csv
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import io
import pickle
import time
import multiprocessing
import os
from pathlib import Path
import sys
import traceback

sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/omx_parameter_mpl')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'source/omx_train_ws'))
import cv2
import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from envs.omx_turtlebot3_v6_env import OmxTurtlebot3V6Env
from ppo_training_checkpoint import write_checkpoint, restore_training


from ppo_sweep_common import now, save_json, file_hash, weights_hash, layout_hash, verify_ppo, test_policy


class TrackTraining(BaseCallback):
    def __init__(self, directory, vector):
        super().__init__()
        self.directory = directory
        self.vector = vector

    def _on_training_start(self):
        if self.model.num_timesteps != 0:
            return
        initial = [layout_hash(m.env, obs) for m, obs in zip(self.vector.envs, self.model._last_obs, strict=True)]
        save_json(self.directory / 'initial_training_layouts.json', initial)

    def _on_rollout_start(self):
        if self.model.num_timesteps and self.model.num_timesteps % 8192 == 0:
            write_checkpoint(self.directory, self.model, self.vector)

    def _on_rollout_end(self):
        save_json(self.directory / 'status.json', dict(stage='training', steps=self.num_timesteps, updated=now()))

    def _on_step(self):
        return True


def train(directory, plan, condition, seed):
    expected = plan['common_ppo'] | plan['conditions'][condition]['override']
    cfg = yaml.safe_load((ROOT / plan['environment']).read_text())
    cfg['seed'] = seed
    cfg['ppo'].update(expected, total_timesteps=plan['timesteps_per_model'], device='cpu', n_envs=plan['n_envs'])
    config_file = directory / 'config.yaml'
    config_file.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    def monitored(index):
        return lambda: Monitor(OmxTurtlebot3V6Env(config_file), str(directory / f'env_{index}.monitor.csv'),
                               info_keywords=('is_success', 'failure_reason', 'target_id', 'max_phase'))
    vector = DummyVecEnv([monitored(i) for i in range(plan['n_envs'])])
    try:
        checkpoint_file = directory / 'checkpoint.pkl'
        checkpoint = pickle.loads(checkpoint_file.read_bytes()) if checkpoint_file.exists() else None
        initial_model = io.BytesIO(checkpoint['model']) if checkpoint else ROOT / plan['parent']
        model = PPO.load(initial_model, env=vector, device='cpu', seed=seed, **expected)
        assert model.num_timesteps == (checkpoint['steps'] if checkpoint else 400000) and model.n_envs == plan['n_envs']
        assert model.observation_space.shape == (69,) and model.action_space.shape == (4,)
        assert model.policy_kwargs['net_arch'] == [128, 128]
        metadata = dict(condition=condition, training_seed=seed, parent_steps=model.num_timesteps,
                        parent_sha256=plan['parent_sha256'], initial_weights_sha256=weights_hash(model.policy),
                        effective_ppo=verify_ppo(model, expected), n_envs=model.n_envs, started_utc=now(),
                        optimizer_updates_at_start=model._n_updates)
        if checkpoint:
            metadata = json.loads((directory / 'training.json').read_text())
            metadata.setdefault('resumed_at_steps', []).append(checkpoint['steps'])
        save_json(directory / 'training.json', metadata)
        model.set_logger(configure(str(directory / 'metrics'), ['csv']))
        remaining = plan['timesteps_per_model']
        if checkpoint:
            restore_training(checkpoint, model, vector)
            remaining -= checkpoint['steps']
        model.learn(remaining, callback=TrackTraining(directory, vector), reset_num_timesteps=not bool(checkpoint))
        assert model.num_timesteps == plan['timesteps_per_model']
        model.save(directory / 'policy.zip')
        model.logger.close()
        weights = weights_hash(model.policy)
        assert weights != metadata['initial_weights_sha256']
        final_metrics = {key: float(value) for key, value in model.logger.name_to_value.items() if key.startswith('train/')}
        metadata.update(steps=model.num_timesteps, optimizer_updates_at_end=model._n_updates,
                        policy_zip_sha256=file_hash(directory / 'policy.zip'), weights_sha256=weights,
                        last_update_metrics=final_metrics, finished_utc=now())
        save_json(directory / 'training.json', metadata)
    finally:
        vector.close()


def worker(job):
    run, plan, condition, seed = job
    directory = run / condition / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    if (directory/'status.json').exists() and json.loads((directory/'status.json').read_text()).get('stage') == 'completed':
        return f'{condition}/{seed} already completed'
    with (directory / 'worker.log').open('a', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            print('Training started', now())
            if not ((directory/'policy.zip').exists() and (directory/'training.json').exists() and 'policy_zip_sha256' in json.loads((directory/'training.json').read_text())):
                train(directory, plan, condition, seed)
            print('Evaluating saved model', now())
            test_policy(directory, plan, condition, seed)
            print('Completed', now())
        except BaseException as exc:
            traceback.print_exc()
            save_json(directory / 'status.json', dict(stage='failed', error=repr(exc), updated=now()))
            raise
    return f'{condition}/{seed}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--plan', type=Path, default=ROOT / 'configs/v6_ppo_sweep.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    plan = json.loads(args.plan.read_text())
    plan['evaluation_seeds'] = json.loads((ROOT / plan['evaluation_plan']).read_text())['evaluation_seeds']
    if file_hash(ROOT / plan['parent']) != plan['parent_sha256']:
        raise ValueError('Initial checkpoint SHA-256 mismatch')
    if set(plan['training_seeds']) & set(plan['evaluation_seeds']) or args.workers < 1:
        raise ValueError('Verify seeds and workers')
    run = args.resume.resolve() if args.resume else ROOT / 'data/runs' / ('ppo_sweep_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    if args.resume:
        if run.parent != ROOT/'data/runs' or json.loads((run/'plan.json').read_text()) != plan:
            raise ValueError('Requested resume directory has a different plan')
    else:
        run.mkdir(exist_ok=False)
        save_json(run / 'plan.json', plan)
    jobs = [(run, plan, condition, seed) for seed in plan['training_seeds'] for condition in plan['conditions']]
    manifest = dict(status='running', started_utc=now(), seed_pairs=len(plan['training_seeds']),
                    jobs=len(jobs), workers=args.workers, device='cpu', vec_env='DummyVecEnv',
                    forecast_steps=len(jobs)*plan['timesteps_per_model'], environment_sha256=file_hash(ROOT / plan['environment']),
                    script_sha256=file_hash(Path(__file__)),
                    packages={k: importlib.metadata.version(k) for k in ('stable-baselines3','torch','gymnasium','mujoco','numpy','scipy','opencv-python')})
    manifest['checkpoint_code_sha256'] = file_hash(Path(__file__).with_name('ppo_training_checkpoint.py'))
    if args.resume:
        previous = json.loads((run/'run.json').read_text())
        manifest['started_utc'] = previous['started_utc']
        manifest['restarts'] = previous.get('restarts',[]) + [dict(utc=now(), previous_script=previous['script_sha256'])]
    save_json(run / 'run.json', manifest)
    print(run, flush=True)
    try:
        with multiprocessing.get_context('fork').Pool(processes=min(args.workers, len(jobs))) as pool:
            iterator = pool.imap_unordered(worker, jobs, chunksize=1)
            completed = 0
            while completed < len(jobs):
                try:
                    print('Completed', iterator.next(timeout=20), flush=True)
                    completed += 1
                except multiprocessing.TimeoutError:
                    statuses = [json.loads(q.read_text()) for q in run.glob('*/*/status.json')]
                    print(now(), 'completed', completed, 'latest training steps', [v['steps'] for v in statuses if v['stage']=='training'], flush=True)
    except BaseException as exc:
        save_json(run / 'run.json', {**manifest, 'status': 'failed', 'error': repr(exc), 'ended_utc': now()})
        raise
    save_json(run / 'run.json', {**manifest, 'status': 'completed', 'ended_utc': now()})


if __name__ == '__main__':
    main()
