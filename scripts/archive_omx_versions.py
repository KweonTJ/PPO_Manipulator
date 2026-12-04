"""Build two local release folders with independent environments, robot sources and data."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ROOT / "versions"
GYMNASIUM_RUN = "ppo_sweep_20261128T103424_115948Z"
GYMNASIUM_SCALE = "v6_full_20261128T102433_207734Z"
SKIP = shutil.ignore_patterns(".git", ".vscode", ".codex", ".agents", "__pycache__", "*.pyc",
                             "presentation_build", ".pytest_cache", "build", "install", "log")


def copy(src, dest):
    if src.is_dir():
        shutil.copytree(src, dest, dirs_exist_ok=True, ignore=SKIP)
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)


def save_json(file, body):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n")


def snapshot(backend, robot):
    dest = VERSIONS / backend
    for sub in ("scripts", "data/runs", "reports", "ppt", "video", "image"):
        (dest / sub).mkdir(parents=True, exist_ok=True)
    for rel in ("configs/v6_ppo_sweep.json", "configs/v6_ablation.json", "configs/comparison_video.json",
                "configs/physical_video_edit.json", "data/transfer_manifest.json", "source/robot_packages",
                "data/training_history/checkpoints/omx_turtlebot3_v5_400000_steps.zip",
                "data/existing/v6_training/omx_turtlebot3_v6.zip", "reports/RL_TRAINING_GUIDE.md",
                "reports/SIM_TO_REAL_CONTROL.md", "reports/COMPARISON_VIDEO.md", "reference",
                "video/comparison", "video/original", "image/robot"):
        copy(ROOT / rel, dest / rel)
    # Keep the original project's four control packages; add the ROS workspace context.
    ros = dest / "source/robot_packages"
    archived = sorted(p.name for p in (ROOT / "source/robot_packages").iterdir() if p.is_dir())
    extras = []
    for p in sorted(robot.iterdir()):
        if not p.is_dir() or p.name.startswith(".") or p.name in (*archived, "docs"):
            continue
        if list(p.glob("package.xml")) or list(p.glob("*/package.xml")) or p.name == "DynamixelSDK":
            copy(p, ros / p.name)
            extras.append(p.name)
    save_json(dest / "source/robot_provenance.json", dict(local_workspace=str(robot.parent),
              source_commit=subprocess.check_output(["git","-C",str(robot),"rev-parse","HEAD"],text=True).strip(),
              frozen_control_packages=archived, supplementary_workspace_sources=extras,
              tracked_workspace_changes_at_capture=len(subprocess.check_output(
                  ["git","-C",str(robot),"status","--porcelain","--untracked-files=no"],text=True).splitlines()),
              snapshot_identity="Local worktree files; SHA256SUMS in the release identifies the archived bytes.",
              hardware_evidence="The same operator-labelled real recordings are included as reference in each release."))
    oldsource = ROOT / "source/omx_train_ws"
    target = dest / "source/omx_train_ws"
    if backend == "gymnasium":
        copy(oldsource, target)
        copy(ROOT / "source/gymnasium", dest/"source/gymnasium")
        copy(ROOT / "data/training_history", dest / "data/training_history")
        copy(ROOT / "data/existing", dest / "data/existing")
    else:
        for name in ("assets", "configs"):
            copy(oldsource / name, target / name)
        package = target / "envs"
        package.mkdir(exist_ok=True)
        (package / "__init__.py").write_text('"""OpenAI Gym implementation of the OMX v6 shelf task."""\n')
        for p in sorted((oldsource / "envs").glob("omx_turtlebot3_*_env.py")):
            text = p.read_text().replace("import gymnasium as gym\n", "import gym\n")
            (package / p.name).write_text(text.replace("from gymnasium import spaces\n", "from gym import spaces\n"))
        (target / "OPENAI_GYM_VERSION").write_text("0.26.2\n")
        copy(ROOT / "source/openai_gym", dest / "source/openai_gym")
        for rel in ("data/training_history/omx_turtlebot3_v5",
                    "reports/ppo_model_spec.json"):
            copy(ROOT / rel, dest / rel)
    # Explicit environment/optimizer dependency lists are portable across the two folders.
    env_pkg = "gym==0.26.2" if backend == "openai_gym" else "gymnasium==1.3.0"
    names = ["mujoco", "numpy", "scipy", "opencv-python", "PyYAML"]
    deps = [f"{n}=={importlib.metadata.version(n)}" for n in names]
    (target / "requirements-env.txt").write_text("\n".join([env_pkg, *deps])+"\n")
    training = ["stable-baselines3", "torch", "gymnasium", "matplotlib", "pillow"]
    (target / "requirements-train.txt").write_text("-r requirements-env.txt\n" +
        "\n".join(f"{n}=={importlib.metadata.version(n)}" for n in training)+"\n")
    runtime = dict(environment=env_pkg, python=platform.python_version(), platform=platform.platform(),
                   mujoco=importlib.metadata.version("mujoco"), training_device="cpu",
                   robot="OpenMANIPULATOR-X / TurtleBot3", physics_timestep_seconds=.002,
                   control_timestep_seconds=.02, scene="assets/mjcf/omx_turtlebot3_v6/scene.xml",
                   control_config="configs/omx_turtlebot3_v6.yaml")
    if Path("/proc/cpuinfo").exists():
        runtime["cpu_model"]=next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))
    if Path("/etc/os-release").exists():
        runtime["os"]=platform.freedesktop_os_release()["PRETTY_NAME"]
    runtime["local_ros_distributions"]=[p.name for p in sorted(Path("/opt/ros").glob("*")) if p.is_dir()]
    save_json(target/"runtime.json",runtime)
    packages = {d.metadata["Name"]:d.version for d in importlib.metadata.distributions() if d.metadata["Name"]}
    if backend=="openai_gym":
        packages.update({"gym":"0.26.2","gym-notices":"0.1.0"})
    (target/"python-packages.txt").write_text("".join(f"{k}=={v}\n" for k,v in sorted(packages.items(),key=lambda t:t[0].lower())))


def release(backend, run, scale, deck):
    dest = VERSIONS / backend
    for r in (run, scale):
        copy(r, dest / "data/runs" / r.name)
    if backend == "gymnasium":
        for rel in ("image/training", "image/explanations", "image/existing_simulation",
                    "image/parameter_study/"+run.name, "image/presentation",
                    "image/mujoco", "video/mujoco/"+run.name,
                    "video/mujoco/v6_mujoco_demo_20261128T100440_575507Z",
                    "video/final_demo_01.mp4", "video/final_demo_02.mp4",
                    "ppt/발표_구성.md", "reports/PPO_PARAMETER_ANALYSIS.md",
                    "data/runs/v6_mujoco_demo_20261128T100440_575507Z"):
            if (ROOT / rel).exists():
                if rel == "image/mujoco":
                    for name in (run.name, "v6_mujoco_demo_20261128T100440_575507Z"):
                        if (ROOT / rel / name).is_dir():
                            copy(ROOT / rel / name, dest / rel / name)
                else:
                    copy(ROOT / rel, dest / rel)
        # Restore the recorded Gymnasium experiment implementation and its analysis tools.
        for p in sorted((ROOT / "scripts").glob("*")):
            if p.suffix not in (".py", ".mjs"):
                continue
            recorded = subprocess.run(["git","-C",str(ROOT),"show","HEAD:scripts/"+p.name],
                                      capture_output=True)
            if recorded.returncode == 0:
                (dest / "scripts" / p.name).write_bytes(recorded.stdout)
        for p in (run / "experiment_source").glob("*.py"):
            copy(p, dest / "scripts" / p.name)
        for p in (ROOT/"reports").iterdir():
            if not p.name.startswith("OPENAI_GYM"):
                copy(p, dest/"reports"/p.name)
    else:
        for rel in ("image/parameter_study/"+run.name, "video/mujoco/"+run.name,
                    "image/mujoco/"+run.name, "image/openai_gym", "reports/OPENAI_GYM_OMX.md"):
            copy(ROOT / rel, dest / rel)
        for name in ("robot_success_artifacts", "robot_lift_verified", "final_robot_20261124", "v6_export"):
            copy(ROOT/"data/existing"/name, dest/"data/existing"/name)
        for name in ("openai_gym_env.py", "ppo_optimizer_env.py", "ppo_sweep_common.py", "ppo_training_checkpoint.py",
                     "run_openai_gym_omx.py", "evaluate_v6.py", "evaluate_parent_reference.py",
                     "analyze_ppo_sweep.py", "trace_ppo_case.py", "record_ppo_case.py",
                     "record_openai_gym_demo.py", "build_project_deck.mjs", "embed_presentation_videos.py",
                     "verify_native_final_updates.py"):
            copy(ROOT / "scripts" / name, dest / "scripts" / name)
        copy(ROOT/"reports/OPENAI_GYM_MODEL_GUIDE.md", dest/"reports/RL_TRAINING_GUIDE.md")
        control_text = (ROOT / "reports/SIM_TO_REAL_CONTROL.md").read_text()
        control_title, control_body = control_text.split("\n", 1)
        (dest / "reports/SIM_TO_REAL_CONTROL.md").write_text(
            control_title + "\n\n여기서 실물과 비교한 가중치는 촬영 때 배포한 기존 v6 체크포인트다. "
            "이번 OpenAI Gym 시연에는 할인율 0.98로 추가 학습한 정책을 사용했고, "
            "그 정책의 성공률과 소요 시간은 MuJoCo에서 측정했다. [새 정책의 평가 결과](OPENAI_GYM_OMX.md)\n"
            + control_body)
        result_report=dest/"reports/OPENAI_GYM_OMX.md"
        result_report.write_text(result_report.read_text().replace(
            "../versions/openai_gym/source/omx_train_ws/","../source/omx_train_ws/"))
        demo = json.loads((run/"analysis/native_video.json").read_text())
        media = json.loads((dest/"configs/comparison_video.json").read_text())
        media["mujoco_demo"].update(model=f"data/runs/{run.name}/{demo['condition']}/{demo['training_seed']}/policy.zip",
            config=f"data/runs/{run.name}/{demo['condition']}/{demo['training_seed']}/config.yaml",
            seed=demo["layout"], label="OpenAI Gym 0.26.2 / OMX v6 PPO",
            episode_selection="First of the 50 evaluation layouts; first training seed; gamma=0.98",
            video=demo["video"])
        save_json(dest/"configs/comparison_video.json",media)
        case=json.loads((run/"analysis/case_video.json").read_text())
        hardware="video/comparison/mp_control_vs_ppo_hardware.mp4"
        (dest/"reports/COMPARISON_VIDEO.md").write_text(
            "# OMX 로봇팔 비교 영상\n\n"
            f"[실물 mp_control 대 PPO 비교](../{hardware})에서 왼쪽은 6월 기본 mp_control 촬영본, "
            "오른쪽은 11월 mp_control에 기존 v6 PPO 보정을 켠 촬영본이다. 물체와 촬영일이 달라 두 영상은 각 제어기의 시연으로 해석한다. "
            "[촬영 원본](../video/original/) · [실물 명령 비교](../video/comparison/mp_control_vs_ppo_robot_commands.mp4) · "
            "[MuJoCo와 실물 팔 제어의 차이](SIM_TO_REAL_CONTROL.md)\n\n"
            f"[OpenAI Gym 성공 시연](../{demo['video']})은 할인율 0.98, 학습 시드 {demo['training_seed']}, "
            f"배치 {demo['layout']}의 재실행이다. 물체를 놓고 시작 자세로 돌아오는 데 {demo['simulated_seconds']:.2f}초가 걸렸다.\n\n"
            f"[OpenAI Gym 설정별 비교 영상](../{case['video']})은 학습·평가 시드와 카메라를 고정하고 두 PPO 정책을 실행했다. "
            f"[프레임·결과 대조 기록](../data/runs/{run.name}/analysis/case_video.json)에서 모델 해시, 성공, 물리 시간과 보상을 확인할 수 있다.\n")
    copy(ROOT / "scripts/inspect_omx_env.py", dest / "scripts/inspect_omx_env.py")
    copy(ROOT / "scripts/replay_omx_policy.py", dest / "scripts/replay_omx_policy.py")
    deckname = "OMX_Gymnasium_실험결과.pptx" if backend=="gymnasium" else deck.name
    copy(deck, dest / "ppt" / deckname)
    if backend=="gymnasium":
        guide=dest/"ppt/발표_구성.md"
        guide.write_text(guide.read_text().replace("(OMX_PPO_실험결과.pptx)",f"({deckname})"))
    save_json(dest / "experiment.json", dict(environment=backend, sweep="data/runs/"+run.name,
              residual_ablation="data/runs/"+scale.name, presentation="ppt/"+deckname,
              training=12, evaluation_episodes=600, residual_scale_episodes=150))


def checksum_tree(root):
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS"
                   and not any(x in (".venv","__pycache__") for x in p.parts))
    with (root / "SHA256SUMS").open("w") as log:
        for p in files:
            with p.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            log.write(f"{digest}  {p.relative_to(root).as_posix()}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["assets","results","checksums"])
    parser.add_argument("--robot-src", type=Path, default=Path("/home/ktj/omx_turtle_ws/src"))
    parser.add_argument("--native-run", type=Path)
    parser.add_argument("--native-scale", type=Path)
    parser.add_argument("--native-deck", type=Path)
    args = parser.parse_args()
    if args.stage == "assets":
        for backend in ("openai_gym","gymnasium"):
            snapshot(backend, args.robot_src)
    elif args.stage == "results":
        if not all((args.native_run,args.native_scale,args.native_deck)):
            parser.error("The results stage requires the three native artifact paths.")
        release("openai_gym", args.native_run, args.native_scale, args.native_deck)
        release("gymnasium", ROOT/"data/runs"/GYMNASIUM_RUN, ROOT/"data/runs"/GYMNASIUM_SCALE,
                ROOT/"ppt/OMX_PPO_실험결과.pptx")
    else:
        for backend in ("openai_gym","gymnasium"):
            checksum_tree(VERSIONS/backend)
