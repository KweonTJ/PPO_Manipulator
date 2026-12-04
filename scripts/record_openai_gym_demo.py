"""Record the first evaluation layout for the native OMX gamma=0.98 policy at 1x."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")
from ppo_sweep_common import ROOT, PPO, cv2, file_hash, layout_hash, np, save_json, torch
from openai_gym_env import make_omx
import mujoco
from PIL import Image, ImageDraw, ImageFont

PHASE = {"RECOGNIZE": "목표 인식", "OPEN": "그리퍼 열기", "REACH": "물체 접근", "GRIP": "물체 파지",
         "RETRACT": "물체 들어 올리기", "ROTATE_RIGHT": "오른쪽 회전", "EXTEND_LOWER": "운반차로 하강",
         "PLACE": "물체 놓기", "RETURN_STAY": "시작 자세 복귀"}


def record(run):
    plan = json.loads((run / "plan.json").read_text())
    condition, seed, layout = "gamma_low", plan["training_seeds"][0], plan["evaluation_seeds"][0]
    directory = run / condition / str(seed)
    with (directory / "evaluation.csv").open() as f:
        row = next(r for r in csv.DictReader(f) if int(r["eval_seed"]) == layout)
    video_dir, image_dir = (ROOT / kind / "mujoco" / run.name for kind in ("video", "image"))
    for p in (video_dir, image_dir, run / "analysis"):
        p.mkdir(parents=True, exist_ok=True)
    video = video_dir / "openai_gym_omx.mp4"
    partial = video.with_suffix(".pending.mp4")
    poster = image_dir / "native_demo_poster.png"
    scene = image_dir / "scene_only.jpg"
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    policy = PPO.load(directory / "policy.zip", device="cpu")
    assert file_hash(directory / "policy.zip") == json.loads((directory / "training.json").read_text())["policy_zip_sha256"]
    env = make_omx(directory / "config.yaml", render_mode="rgb_array")
    raw = env.unwrapped
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    cfg = json.loads((ROOT / "configs/comparison_video.json").read_text())["mujoco_demo"]["viewer_camera"]
    camera.lookat[:] = cfg["lookat"]
    camera.distance, camera.azimuth, camera.elevation = cfg["distance"], cfg["azimuth"], cfg["elevation"]
    obs, info = env.reset(seed=layout)
    assert layout_hash(raw, obs) == row["initial_condition_sha256"]
    fonts = {n: ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-" + weight + ".ttc", n, index=1)
             for n, weight in ((21, "Regular"), (24, "Regular"), (30, "Bold"), (38, "Bold"))}
    total = 0.
    frames = steps = 0
    picked_poster = False
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720",
           "-r", "25", "-i", "-", "-an", "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "20",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(partial)]
    try:
        with mujoco.Renderer(raw.model, height=720, width=920) as renderer, subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            def frame(terminal=False):
                nonlocal frames, picked_poster
                renderer.update_scene(raw.data, camera)
                pixels = Image.fromarray(renderer.render())
                canvas = Image.new("RGB", (1280, 720), "#112A36")
                canvas.paste(pixels)
                draw = ImageDraw.Draw(canvas)
                for x, y, text, size, color in (
                    (945, 34, "OpenAI Gym 0.26.2", 30, "#A1E4D2"),
                    (945, 88, "MuJoCo · OMX v6", 24, "white"),
                    (945, 165, "PPO 할인율 0.98", 30, "white"),
                    (945, 220, f"학습 시드 {seed}  ·  배치 {layout}", 21, "#C7D8DC"),
                    (945, 262, f"지정 물체   {info['target_id']}번", 24, "white"),
                    (945, 379, PHASE.get(info["phase"], info["phase"]), 30, "#A1E4D2"),
                    (945, 433, f"{raw.data.time:05.2f}초", 38, "white"),
                    (945, 512, f"파지  {'완료' if info['grasped'] else '대기'}    배치  {'완료' if info['placed'] else '대기'}", 21, "white"),
                    (945, 636, ("작업 성공" if info["is_success"] else "작업 종료") if terminal else "물리 시간 1배속", 24, "#A1E4D2")):
                    draw.text((x, y), text, font=fonts[size], fill=color)
                if not picked_poster and (info["phase"] == "ROTATE_RIGHT" or terminal):
                    canvas.save(poster)
                    pixels.save(scene, quality=92)
                    picked_poster = True
                encoder.stdin.write(canvas.tobytes())
                frames += 1

            frame()
            for steps in range(1, raw.cfg["max_episode_steps"] + 2):
                obs, reward, terminated, truncated, info = env.step(policy.predict(obs, deterministic=True)[0])
                total += reward
                done = terminated or truncated
                if steps % 2 == 0 or done:
                    frame(done)
                if done:
                    break
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("ffmpeg failed")
        assert done and bool(info["is_success"]) == bool(int(row["success"]))
        assert abs(total - float(row["episode_return"])) < 1e-4 and abs(raw.data.time - float(row["seconds"])) < 1e-8
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-threads", "2", "-i", str(partial), "-f", "null", "-"], check=True)
        probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries",
            "stream=codec_name,width,height,nb_frames:format=duration", "-of", "json", str(partial)]))
        assert int(probe["streams"][0]["nb_frames"]) == frames
        assert abs(float(probe["format"]["duration"]) - raw.data.time) < .09
        partial.replace(video)
        record = dict(backend="OpenAI Gym 0.26.2", environment=env.spec.id, condition=condition, training_seed=seed,
                      layout=layout, success=bool(info["is_success"]), simulated_seconds=float(raw.data.time),
                      episode_return=total, steps=steps, frames=frames, fps=25, deterministic=True,
                      model_sha256=file_hash(directory/"policy.zip"), layout_sha256=row["initial_condition_sha256"],
                      video=str(video.relative_to(ROOT)), video_sha256=file_hash(video),
                      poster=str(poster.relative_to(ROOT)), scene=str(scene.relative_to(ROOT)), ffprobe=probe)
        save_json(run/"analysis/native_video.json",record)
        print(record["video"], frames, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    record(parser.parse_args().run.resolve())
