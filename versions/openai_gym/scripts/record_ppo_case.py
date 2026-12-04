"""Render the two stored PPO models from the measured observation-expiry case, in sync."""

import argparse
import csv
from contextlib import ExitStack
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")
from ppo_sweep_common import ROOT, PPO, file_hash, layout_hash, torch, cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FPS = 25
PHASE = dict(
    RECOGNIZE="물체 인식",
    OPEN="그리퍼 열기",
    REACH="물체 접근",
    GRIP="파지",
    RETRACT="들어 올리기",
    ROTATE_RIGHT="오른쪽 회전",
    EXTEND_LOWER="하강",
    PLACE="물체 놓기",
    RETURN_STAY="시작 자세 복귀",
)
FONT_DIR = Path("/usr/share/fonts/opentype/noto")


@lru_cache(maxsize=12)
def font(size, bold=False):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(str(FONT_DIR / f"NotoSansCJK-{weight}.ttc"), size, index=1)


class Replay:
    def __init__(self, stack, run, case, key, camera):
        directory = run / key / str(case["training_seed"])
        with (directory / "evaluation.csv").open(newline="") as f:
            self.row = next(
                row for row in csv.DictReader(f) if int(row["eval_seed"]) == case["eval_seed"]
            )
        self.reference = case["traces"][key]
        meta = json.loads((directory / "training.json").read_text())
        self.model_hash = file_hash(directory / "policy.zip")
        assert self.model_hash == meta["policy_zip_sha256"]
        self.policy = PPO.load(directory / "policy.zip", device="cpu")
        if run.name.startswith("openai_gym_omx_"):
            from openai_gym_env import make_omx as make_env
        else:
            from envs.omx_turtlebot3_v6_env import OmxTurtlebot3V6Env as make_env
        self.env = make_env(directory / "config.yaml", render_mode="rgb_array")
        stack.callback(self.env.close)
        self.obs, self.info = self.env.reset(seed=case["eval_seed"])
        self.fingerprint = layout_hash(self.env, self.obs)
        assert self.fingerprint == self.row["initial_condition_sha256"]
        self.env.unwrapped.renderer = mujoco.Renderer(self.env.model, height=392, width=592)
        self.camera = camera
        self.calls = 0
        self.done = False
        self.total = 0.0
        self.pixels = None

    def frame_at(self, t):
        # Some failure guards terminate on a call that consumes zero physics time.
        target_time = min(t, self.reference["time_s"])
        terminal_calls = int(self.row["step_calls"])
        while not self.done and (
            self.env.data.time < target_time - 1e-8
            or (t >= self.reference["time_s"] - 1e-8 and self.calls < terminal_calls)
        ):
            action, _ = self.policy.predict(self.obs, deterministic=True)
            self.obs, reward, terminated, truncated, self.info = self.env.step(action)
            self.done = terminated or truncated
            self.total += reward
            self.calls += 1
            self.pixels = None
            assert self.calls <= terminal_calls
        assert abs(float(self.env.data.time) - target_time) <= 0.020001
        if self.pixels is None:
            self.env.renderer.update_scene(self.env.data, self.camera)
            self.pixels = Image.fromarray(self.env.renderer.render())
        return self.pixels

    def verify(self):
        assert self.done and self.calls == int(self.row["step_calls"])
        assert bool(self.info["is_success"]) == self.reference["success"]
        assert self.info["failure_reason"] == self.reference["reason"]
        assert abs(float(self.env.data.time) - self.reference["time_s"]) < 1e-8
        assert abs(self.total - self.reference["return_sum"]) < 1e-8


def render(run):
    case = json.loads((run / "analysis/case_trace.json").read_text())
    plan = json.loads((run / "plan.json").read_text())
    cfg = json.loads((ROOT / "configs/comparison_video.json").read_text())["mujoco_demo"][
        "viewer_camera"
    ]
    video_dir = ROOT / "video/mujoco" / run.name
    image_dir = ROOT / "image/mujoco" / run.name
    for directory in (video_dir, image_dir):
        directory.mkdir(parents=True, exist_ok=True)
    video = video_dir / "ppo_setting_case.mp4"
    poster = image_dir / "ppo_setting_case.png"
    partial = video.with_suffix(".pending.mp4")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = cfg["lookat"]
    camera.distance, camera.azimuth, camera.elevation = (
        cfg["distance"],
        cfg["azimuth"],
        cfg["elevation"],
    )
    background = Image.new("RGB", (1280, 720), "#F9FBFA")
    painter = ImageDraw.Draw(background)
    ink, muted, teal, rust = "#19313F", "#526B75", "#09786C", "#A7472D"
    native = run.name.startswith("openai_gym_omx_")
    title = "OpenAI Gym에서 실행한 같은 선반 배치의 두 정책" if native else "같은 선반 배치에서 달라진 두 정책"
    painter.text((30, 10), title, font=font(36, True), fill=ink)
    painter.text(
        (32, 72),
        f'MuJoCo  ·  학습 시드 {case["training_seed"]}  ·  평가 배치 {case["eval_seed"]}  ·  보정 계수 0.12  ·  1배속',
        font=font(21),
        fill=muted,
    )
    painter.line((32, 116, 1248, 116), fill="#C5D5D6", width=2)
    keys = ["base", case["condition"]]
    xs = [32, 656]
    for x, key in zip(xs, keys):
        name = plan["conditions"][key]["label"]
        lr = plan["conditions"][key]["override"].get(
            "learning_rate", plan["common_ppo"]["learning_rate"]
        )
        painter.text(
            (x, 124),
            f"{name}   ·   학습률 {lr:.5f}",
            font=font(25, True),
            fill=ink if key == "base" else teal,
        )
    painter.text(
        (32, 670),
        "접근 단계에서는 마지막 목표 관측 뒤 15초가 지나면 정지한다. 종료된 쪽은 마지막 장면을 유지한다.",
        font=font(19),
        fill=muted,
    )
    duration = max(s["time_s"] for s in case["traces"].values())
    frames = math.ceil(duration * FPS - 1e-7) + 1 + FPS
    stopped_at = next(s["time_s"] for s in case["traces"].values() if not s["success"])
    poster_frame = min(frames - 1, math.ceil((stopped_at + 0.5) * FPS))
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x720",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(partial),
    ]
    with ExitStack() as stack:
        sides = [Replay(stack, run, case, key, camera) for key in keys]
        assert sides[0].fingerprint == sides[1].fingerprint
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for frame_id in range(frames):
                t = min(frame_id / FPS, duration)
                canvas = background.copy()
                draw = ImageDraw.Draw(canvas)
                for x, replay in zip(xs, sides):
                    canvas.paste(replay.frame_at(t), (x, 175))
                    clock = float(replay.env.data.time)
                    stage = PHASE[replay.info["phase"]]
                    color = ink
                    if replay.done:
                        success = replay.info["is_success"]
                        stage = "작업 성공" if success else "목표 관측 만료로 정지"
                        color = teal if success else rust
                    cache = float(replay.env.cache_time[replay.env.selected])
                    age = f"{clock - cache:.2f}초" if np.isfinite(cache) else "관측 대기"
                    draw.text((x, 574), f"{clock:.2f}초   {stage}", font=font(24, True), fill=color)
                    draw.text((x, 622), f"마지막 목표 관측 이후   {age}", font=font(19), fill=muted)
                proc.stdin.write(canvas.tobytes())
                if frame_id == poster_frame:
                    canvas.save(poster)
            proc.stdin.close()
            if proc.wait(timeout=45):
                raise RuntimeError("H.264 encoding failed")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=15)
        for replay in sides:
            replay.verify()
        source_hashes = {k: v.model_hash for k, v in zip(keys, sides)}
        fingerprint = sides[0].fingerprint
    # Decode all frames and check the bytes that will be published.
    subprocess.run(
        ["ffmpeg", "-v", "error", "-xerror", "-threads", "2", "-i", str(partial), "-f", "null", "-"],
        check=True,
    )
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,width,height,nb_frames:format=duration",
                "-of",
                "json",
                str(partial),
            ]
        )
    )
    stream = probe["streams"][0]
    assert (stream["codec_name"], stream["width"], stream["height"], int(stream["nb_frames"])) == (
        "h264",
        1280,
        720,
        frames,
    )
    partial.replace(video)
    record = dict(
        backend="OpenAI Gym 0.26.2" if native else "Gymnasium 1.3.0",
        training_seed=case["training_seed"],
        eval_seed=case["eval_seed"],
        conditions=keys,
        selection=case["selection"],
        simulation_only=True,
        same_initial_condition_sha256=fingerprint,
        model_sha256=source_hashes,
        matched_stored_success_time_return=True,
        outcomes=case["traces"],
        fps=FPS,
        frames=frames,
        final_hold_s=1,
        camera=cfg,
        probe=probe,
        video=str(video.relative_to(ROOT)),
        video_sha256=file_hash(video),
        poster=str(poster.relative_to(ROOT)),
        poster_sha256=file_hash(poster),
    )
    (run / "analysis/case_video.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n"
    )
    print(video, frames, probe["format"]["duration"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    render(parser.parse_args().run.resolve())
