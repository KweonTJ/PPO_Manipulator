#!/usr/bin/env python3
"""Record the actual frozen PPO v6 policy in MuJoCo, with trace and provenance."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'data/cache/matplotlib'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--preview-only', action='store_true')
    args = parser.parse_args()
    cfg = json.loads((ROOT/'configs/comparison_video.json').read_text())['mujoco_demo']
    seed = cfg['seed'] if args.seed is None else args.seed
    run_id = 'v6_mujoco_demo_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    data_dir = ROOT/cfg['data_directory']/run_id
    image_dir = ROOT/cfg['image_directory']/run_id
    video_dir = ROOT/cfg['video_directory']/run_id
    for directory in (data_dir, image_dir, video_dir):
        directory.mkdir(parents=True, exist_ok=False)
    metadata = dict(run_id=run_id, status='initializing', simulation_only=True, seed=seed,
                    controller='mujoco_v6_ppo_residual', label=cfg['label'],
                    deterministic=cfg['deterministic'], episode_selection=cfg['episode_selection'],
                    actual_ros_mp_control_executed=False, gl_backend=os.environ['MUJOCO_GL'])
    write_json(data_dir/'metadata.json', metadata)
    env = encoder = None
    try:
        sys.path.insert(0, str(ROOT/cfg['source_root']))
        import cv2
        import mujoco
        import numpy as np
        import torch
        import yaml
        from stable_baselines3 import PPO
        from envs.omx_turtlebot3_v6_env import OmxTurtlebot3V6Env

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.manual_seed(seed)
        training = json.loads((ROOT/'data/existing/v6_training/metadata.json').read_text())
        source_hashes = {p: digest(ROOT/cfg['source_root']/p) for p in training['source_sha256']}
        if source_hashes != training['source_sha256']:
            raise ValueError('Frozen source differs from the training metadata')
        model_path, config_path = ROOT/cfg['model'], ROOT/cfg['config']
        (data_dir/'config.yaml').write_bytes(config_path.read_bytes())
        env = OmxTurtlebot3V6Env(data_dir/'config.yaml', render_mode='rgb_array')
        policy = PPO.load(model_path, device='cpu')
        assert policy.observation_space.shape == env.observation_space.shape == (69,)
        assert policy.action_space.shape == env.action_space.shape == (4,)
        obs, initial_info = env.reset(seed=seed)
        write_json(data_dir/'initial_info.json', initial_info)
        metadata.update(status='recording', model_sha256=digest(model_path), config_sha256=digest(config_path),
                        script_sha256=digest(Path(__file__)), source_sha256=source_hashes,
                        viewer_camera=cfg['viewer_camera'],
                        residual_scale=env.base_residual_scale,
                        control_period_s=env.cfg['physics_timestep']*env.cfg['frame_skip'], fps=cfg['fps'],
                        packages={n: importlib.metadata.version(n) for n in
                                  ('mujoco', 'gymnasium', 'stable-baselines3', 'torch', 'opencv-python', 'numpy')})
        stride = round(1/(cfg['fps']*metadata['control_period_s']))
        if abs(stride*metadata['control_period_s']-1/cfg['fps']) > 1e-8:
            raise ValueError('Video sampling is not an integer number of control steps')
        font = cv2.FONT_HERSHEY_SIMPLEX
        env.renderer = mujoco.Renderer(env.model, height=720, width=960)
        camera = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(camera)
        camera.lookat[:] = cfg['viewer_camera']['lookat']
        camera.distance = cfg['viewer_camera']['distance']
        camera.azimuth = cfg['viewer_camera']['azimuth']
        camera.elevation = cfg['viewer_camera']['elevation']

        def frame(info, terminal=False):
            env.renderer.update_scene(env.data, camera)
            rendered = env.renderer.render()
            canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
            canvas[:, :960] = rendered
            canvas[:, 960:] = [17, 29, 44]

            def label(text, y, size=.63, color=(220, 232, 241)):
                cv2.putText(canvas, text, (978, y), font, size, color, 1, cv2.LINE_AA)

            label('MuJoCo simulation', 42, .73, (91, 205, 219))
            label('PPO v6', 83, .94, (255, 255, 255))
            label('Trained residual policy', 120)
            label(f"Seed: {seed}", 181)
            label(f"Target ID: {info['target_id']}", 214)
            label('Time: %.2f s' % env.data.time, 247)
            label('Playback: 1x', 280)
            label('PHASE', 345, .52, (131, 158, 182))
            label(info['phase'], 379, .64, (255, 255, 255))
            label('Grasp: '+str(bool(info['grasped'])), 434)
            label('Placed: '+str(bool(info['placed'])), 467)
            label('Pose sensor surrogate', 573, .54)
            label('Selected demo episode', 604, .54)
            label('Model: '+metadata['model_sha256'][:12], 635, .49)
            if terminal:
                label('SUCCESS' if info['is_success'] else 'STOPPED', 690, .85,
                      (116, 232, 168) if info['is_success'] else (255, 163, 110))
            else:
                label('RUNNING', 690, .72)
            return canvas

        def save_image(name, pixels):
            if not cv2.imwrite(str(image_dir/name), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)):
                raise RuntimeError('Could not save image')

        pixels = frame(initial_info)
        save_image('00_START.png', pixels)
        if args.preview_only:
            metadata.update(status='preview_only', video_created=False)
            print(image_dir/'00_START.png')
            return
        ffmpeg = shutil.which('ffmpeg')
        if not ffmpeg:
            raise RuntimeError('ffmpeg is not available')
        video_path = video_dir/f'v6_ppo_seed{seed}.mp4'
        command = [ffmpeg, '-nostdin', '-n', '-loglevel', 'warning', '-f', 'rawvideo', '-pixel_format',
                   'rgb24', '-video_size', '1280x720', '-framerate', str(cfg['fps']), '-i', 'pipe:0',
                   '-an', '-c:v', 'libx264', '-preset', 'fast', '-crf', '20', '-pix_fmt', 'yuv420p',
                   '-movflags', '+faststart', str(video_path)]
        metadata['encoder_command'] = command
        write_json(data_dir/'metadata.json', metadata)
        with (data_dir/'ffmpeg.log').open('x') as encoder_log, (data_dir/'trace.csv').open('x', newline='') as trace, (data_dir/'frames.csv').open('x', newline='') as frame_log:
            encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=encoder_log)
            fields = ['step', 'simulated_seconds', 'phase', 'reward', 'total_reward', 'grasped', 'placed',
                      'is_success', 'failure_reason', *[f'action_{i}' for i in range(1, 5)],
                      *[f'joint_{i}_rad' for i in range(1, 5)]]
            writer = csv.DictWriter(trace, fieldnames=fields)
            writer.writeheader()
            frames = csv.writer(frame_log)
            frames.writerow(['frame_index', 'simulated_seconds', 'phase', 'terminal'])
            count = 0

            def encode(pixels, info, terminal=False):
                nonlocal count
                encoder.stdin.write(pixels.tobytes())
                frames.writerow([count, float(env.data.time), info['phase'], terminal])
                count += 1

            encode(pixels, initial_info)
            total_reward, last_phase = 0., initial_info['phase']
            phase_screenshots = 0
            for calls in range(1, env.cfg['max_episode_steps']+2):
                action, _ = policy.predict(obs, deterministic=cfg['deterministic'])
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += reward
                terminal = terminated or truncated
                row = dict(step=calls, simulated_seconds=float(env.data.time), phase=info['phase'],
                           reward=float(reward), total_reward=float(total_reward), grasped=bool(info['grasped']),
                           placed=bool(info['placed']), is_success=bool(info['is_success']), failure_reason=info['failure_reason'])
                row.update({f'action_{i+1}': float(a) for i, a in enumerate(action)})
                row.update({f'joint_{i+1}_rad': float(q) for i, q in enumerate(env.data.qpos[env.arm_q])})
                writer.writerow(row)
                changed = info['phase'] != last_phase
                if calls % stride == 0 or terminal or changed:
                    pixels = frame(info, terminal)
                    if calls % stride == 0 or terminal:
                        encode(pixels, info, terminal)
                    if changed:
                        phase_screenshots += 1
                        save_image(f'{phase_screenshots:02d}_{info["phase"]}.png', pixels)
                        print(f"step={calls} time={env.data.time:.2f} phase={info['phase']}", flush=True)
                        last_phase = info['phase']
                if terminal:
                    save_image('99_FINAL.png', pixels)
                    break
            else:
                raise RuntimeError('Episode did not terminate')
            encoder.stdin.close()
            if encoder.wait(timeout=60) != 0:
                raise RuntimeError('ffmpeg failed; see ffmpeg.log')
        write_json(data_dir/'final_info.json', info)
        probe = subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json',
                                str(video_path)], check=True, capture_output=True, text=True)
        (data_dir/'ffprobe.json').write_text(probe.stdout)
        stream = next(s for s in json.loads(probe.stdout)['streams'] if s['codec_type'] == 'video')
        if stream['width'] != 1280 or stream['height'] != 720 or int(stream['nb_frames']) != count:
            raise RuntimeError('Encoded video dimensions or frame count mismatch')
        duration = float(json.loads(probe.stdout)['format']['duration'])
        if abs(duration-float(env.data.time)) > 2/cfg['fps']+1e-6:
            raise RuntimeError('Encoded duration differs from physical simulation time')
        metadata.update(status='completed', video_created=True, video=str(video_path.relative_to(ROOT)),
                        image_directory=str(image_dir.relative_to(ROOT)), frames=count,
                        simulated_seconds=float(env.data.time), video_duration_s=duration,
                        cycle_success=bool(info['is_success']), failure_reason=info['failure_reason'],
                        total_reward=float(total_reward), step_calls=calls,
                        finished_utc=datetime.now(timezone.utc).isoformat())
        print(json.dumps({k: metadata[k] for k in ('video', 'cycle_success', 'simulated_seconds', 'video_duration_s', 'frames')}, indent=2))
    except BaseException as exc:
        metadata.update(status='incomplete', error=repr(exc))
        (data_dir/'error.log').write_text(traceback.format_exc())
        raise
    finally:
        if encoder is not None and encoder.poll() is None:
            encoder.terminate()
            encoder.wait(timeout=15)
        if env is not None:
            env.close()
        write_json(data_dir/'metadata.json', metadata)
        files = sorted(p for directory in (data_dir, video_dir, image_dir) for p in directory.rglob('*')
                       if p.is_file() and p.name != 'artifact_manifest.json')
        write_json(data_dir/'artifact_manifest.json', dict(run_id=run_id,
                   files=[dict(path=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256=digest(p)) for p in files]))


if __name__ == '__main__':
    main()
