"""Replay paired mp_control and PPO joint targets from the physical robot relay log."""

import bisect
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data/existing/robot_lift_verified/experiments/lift_near_id0_20261123_0320/mission/ros"
OUT = ROOT / "video/comparison"
PIC = ROOT / "image/robot"
LOG = next(RUN.glob("ros_policy_relay_cpp*.log"))
FPS = 24
COLORS = ["#087D77", "#C5582A", "#6264A8", "#387DB0"]
FG, MUTE, GRID = "#172D3B", "#506677", "#DCE5EA"


def font(size, bold=False, mono=False):
    if mono:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", size)
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc", size, index=1)


FONTS = {size: font(size) for size in (15, 17, 18, 20, 22)}
TITLE = font(36, True)
SUB = font(25, True)
NUMBER = font(22, mono=True)


def events():
    data = LOG.read_text()
    pattern = r"\[([\d.]+)\].*?POLICY_REFERENCE (\d+) action=\[(.*?)\] nominal=\[(.*?)\] command=\[(.*?)\] executed=([01])"
    rows = []
    for stamp, index, action, nominal, output, sent in re.findall(pattern, data):
        if not rows:
            start = float(stamp)
        rows.append(
            dict(
                index=int(index),
                elapsed_s=float(stamp) - start,
                executed=int(sent),
                action=list(map(float, action.split(","))),
                nominal=list(map(float, nominal.split(","))),
                command=list(map(float, output.split(","))),
            )
        )
    end = float(re.search(r"\[([\d.]+)\].*?MISSION_COMPLETED", data)[1]) - start
    assert [r["index"] for r in rows] == list(range(1, len(rows) + 1))
    return rows, end


def main():
    rows, end = events()
    OUT.mkdir(exist_ok=True, parents=True)
    records = [r for r in rows if r["executed"]]
    starts = [r["elapsed_s"] for r in records]
    count = math.ceil(end * FPS) + 1
    xstep = lambda left, t: int(left + min(t, end) / end * 490)
    ystep = lambda v: int(353 - (v + 3.0) / 5.0 * 153)
    background = Image.new("RGB", (1280, 720), "#F8FAFA")
    draw = ImageDraw.Draw(background)
    draw.text((57, 21), "실물 로봇의 관절 명령", font=TITLE, fill=FG)
    draw.text(
        (59, 82),
        "같은 성공 회차의 구간별 목표각  ·  보정 전후 명령을 같은 시간축에서 재생",
        font=FONTS[20],
        fill=MUTE,
    )
    draw.line((58, 126, 1222, 126), fill=GRID, width=2)
    for panel, label in enumerate(
        ("룰베이스  |  mp_control 기준 명령", "강화학습  |  mp_control + PPO v6")
    ):
        x = 58 + 610 * panel
        draw.text((x, 145), label, font=SUB, fill=FG)
        for tick in (2, 1, 0, -1, -2, -3):
            y = ystep(tick)
            draw.line((x + 44, y, x + 534, y), fill=GRID, width=1)
            draw.text((x + 35, y), str(tick), anchor="rm", font=FONTS[15], fill=MUTE)
        for t in (0, 10, 20, 30, end):
            draw.text((xstep(x + 44, t), 373), f"{t:.0f}", anchor="mm", font=FONTS[15], fill=MUTE)
        draw.text((x + 543, 375), "초", anchor="lm", font=FONTS[15], fill=MUTE)
        draw.text((x, 401), "구간 마지막 목표각  (rad)", font=FONTS[17], fill=MUTE)
        for j in range(4):
            xx = x + j * 137
            draw.ellipse((xx, 448, xx + 10, 458), fill=COLORS[j])
            draw.text((xx + 16, 438), f"J{j+1}", font=FONTS[18], fill=FG)
    draw.line((58, 523, 1222, 523), fill=GRID, width=2)
    draw.text((59, 538), "PPO가 더한 관절별 보정량  (mrad)", font=SUB, fill=FG)
    draw.text(
        (59, 653),
        "실물 로그 재생 · 전송된 구간의 목표값을 다음 전송까지 유지 · 왼쪽 기준값에는 릴레이의 좌표 변환이 반영됨",
        font=FONTS[17],
        fill=MUTE,
    )
    movie = OUT / "mp_control_vs_ppo_robot_commands.mp4"
    tmp = OUT / ".robot_commands.tmp.mp4"
    proc = subprocess.Popen(
        [
            "ffmpeg",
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
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-threads",
            "2",
            "-movflags",
            "+faststart",
            str(tmp),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        for frame in range(count):
            t = min(frame / FPS, end)
            k = bisect.bisect_right(starts, t) - 1
            row = records[k]
            scene = background.copy()
            pen = ImageDraw.Draw(scene)
            pen.text((1220, 57), f"{t:05.2f} s / {end:.2f} s", font=NUMBER, fill=FG, anchor="rm")
            for panel, key in enumerate(("nominal", "command")):
                left = 58 + 610 * panel
                x0 = left + 44
                for j, color in enumerate(COLORS):
                    points = [(x0, ystep(records[0][key][j]))]
                    for a, b in zip(records[:k], records[1 : k + 1]):
                        xx = xstep(x0, b["elapsed_s"])
                        points.extend([(xx, ystep(a[key][j])), (xx, ystep(b[key][j]))])
                    point = xstep(x0, t), ystep(row[key][j])
                    points.append(point)
                    pen.line(points, fill=color, width=3)
                    pen.ellipse((point[0] - 3, point[1] - 3, point[0] + 3, point[1] + 3), fill=color)
                    pen.text((left + j * 137, 466), f"{row[key][j]:+.4f}", font=NUMBER, fill=FG)
            for j, color in enumerate(COLORS):
                x = 60 + j * 304
                delta = 1000 * (row["command"][j] - row["nominal"][j])
                pen.text((x, 597), f"J{j+1}  {delta:+.3f}", font=NUMBER, fill=color)
            if frame == round(27 * FPS):
                scene.save(PIC / "mp_control_ppo_command_replay.png")
            proc.stdin.write(scene.tobytes())
    finally:
        proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg encode failed")
    tmp.replace(movie)
    out_csv = OUT / "robot_command_samples.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "sample",
                "elapsed_s",
                "executed",
                *[
                    f"{key}_j{j}"
                    for key in ("nominal_rad", "ppo_command_rad", "masked_action", "delta_mrad")
                    for j in range(1, 5)
                ],
            ]
        )
        for r in rows:
            writer.writerow(
                [
                    r["index"],
                    r["elapsed_s"],
                    r["executed"],
                    *r["nominal"],
                    *r["command"],
                    *r["action"],
                    *[1000 * (a - b) for a, b in zip(r["command"], r["nominal"])],
                ]
            )
    max_delta = max(abs(a - b) * 1000 for r in records for a, b in zip(r["command"], r["nominal"]))
    meta = dict(
        source=str(LOG.relative_to(ROOT)),
        source_sha256=hashlib.sha256(LOG.read_bytes()).hexdigest(),
        policy_inferences=len(rows),
        dispatched=len(records),
        source_duration_s=end,
        video_frames=count,
        fps=FPS,
        max_absolute_dispatched_correction_mrad=max_delta,
        separate_baseline_hardware_run=False,
        movie_sha256=hashlib.sha256(movie.read_bytes()).hexdigest(),
    )
    (OUT / "robot_commands.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
