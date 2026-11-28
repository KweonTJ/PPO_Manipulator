"""Build an offline, 1x side-by-side edit of the two operator-identified physical recordings."""

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "video/comparison"
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def main():
    cfg = json.loads((ROOT / "configs/physical_video_edit.json").read_text())
    left, right = cfg["left"], cfg["right"]
    clips = [left, right]
    sizes = [v["end"] - v["start"] for v in clips]
    duration = max(sizes) + cfg["last_hold_s"]
    fps = cfg["fps"]
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        background = Image.new("RGB", (1280, 720), "#F7F9FA")
        d = ImageDraw.Draw(background)

        def txt(x, y, s, size, bold=False, color="#192F40"):
            font = ImageFont.truetype(FONT.replace("Regular", "Bold") if bold else FONT, size, index=1)
            d.text((x, y), s, font=font, fill=color)

        txt(32, 17, "실물 로봇의 집기와 이송", 38, True)
        txt(1022, 31, "영상 경과", 20, color="#536974")
        txt(
            33,
            79,
            "각 촬영본에서 물체를 들어 올리는 장면을 맞춰 1배속으로 재생한다.",
            22,
            color="#536974",
        )
        txt(31, 139, left["label"], 27, True)
        txt(650, 139, right["label"], 27, True, color="#096E67")
        txt(33, 185, "6월 촬영  ·  세로로 긴 상자", 19)
        txt(652, 185, "11월 촬영  ·  시나리오 A의 파란 블록", 19)
        d.line((32, 123, 1248, 123), fill="#C8D4D8", width=2)
        txt(33, 597, "원본 구간   01:15 – 02:01", 17, color="#506571")
        txt(652, 597, "원본 구간   00:44 – 01:26", 17, color="#506571")
        txt(
            33,
            659,
            "물체·배치·카메라가 다른 시연이다. 두 영상의 길이로 제어기 성능을 계산할 수 없다.",
            19,
            color="#405968",
        )
        bg = Path(temp) / "caption.png"
        background.save(bg)
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-filter_complex_threads", "1"]
        for c, span in zip(clips, sizes):
            cmd += [
                "-threads",
                "2",
                "-ss",
                str(c["start"]),
                "-t",
                str(span),
                "-i",
                str(ROOT / c["file"]),
            ]
        cmd += ["-loop", "1", "-framerate", str(fps), "-i", str(bg)]
        filters = []
        for i, c in enumerate(clips):
            cropping = ""
            if "crop_xywh" in c:
                x, y, w, h = c["crop_xywh"]
                cropping = f"crop={w}:{h}:{x}:{y},"
            filters.append(
                f"[{i}:v]{cropping}fps={fps},scale=600:338:force_original_aspect_ratio=decrease,pad=600:338:(ow-iw)/2:(oh-ih)/2:color=0x152B38,setsar=1,setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration={duration-sizes[i]+1}[v{i}]"
            )
        filters.append("[2:v][v0]overlay=32:244[bg1]")
        current = "[bg1][v1]overlay=650:244"
        current += (
            ",drawtext=fontfile=/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf:text='%{eif\\:t\\:d\\:2} / "
            + str(duration)
            + " s':fontsize=23:fontcolor=0x192F40:x=1120:y=39"
        )
        for x, span in zip((33, 652), sizes):
            current += f",drawtext=fontfile={FONT}:text='선택 구간 종료':fontcolor=0x237366:fontsize=19:x={x+364}:y=606:enable='gte(t,{span})'"
        filters.append(current + ",format=yuv420p[video]")
        tmp = OUT / ".physical_comparison.tmp.mp4"
        movie = OUT / "mp_control_vs_ppo_hardware.mp4"
        cmd += [
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[video]",
            "-frames:v",
            str(duration * fps),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-threads",
            "2",
            "-crf",
            "19",
            "-movflags",
            "+faststart",
            str(tmp),
        ]
        subprocess.run(cmd, check=True)
        tmp.replace(movie)
    thumb = ROOT / "image/robot/mp_control_vs_ppo_hardware.png"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            "19",
            "-i",
            str(movie),
            "-frames:v",
            "1",
            "-threads",
            "1",
            str(thumb),
        ],
        check=True,
    )
    fields = "stream=codec_name,width,height,avg_frame_rate,nb_frames:format=duration,size"
    probe = json.loads(
        subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", fields, "-of", "json", str(movie)]
        )
    )
    assert int(probe["streams"][0]["nb_frames"]) == duration * fps
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-i",
            str(movie),
            "-f",
            "null",
            "-",
        ],
        check=True,
    )

    def sha(path):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(2**20), b""):
                h.update(block)
        return h.hexdigest()

    meta = dict(
        sources=[
            dict(**v, sha256=sha(ROOT / v["file"]), bytes=(ROOT / v["file"]).stat().st_size)
            for v in clips
        ],
        controller_identity="operator-confirmed",
        full_mission_start_synchronized=False,
        common_initial_state_verified=False,
        visual_anchor="approximately at output t=17s, payload lifted",
        original_playback_rate=1.0,
        source_duration_s=sizes,
        output_probe=probe,
        output_sha256=sha(movie),
        full_decode_verified=True,
        thumbnail=str(thumb.relative_to(ROOT)),
    )
    (OUT / "physical_comparison.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    print(movie)


if __name__ == "__main__":
    main()
