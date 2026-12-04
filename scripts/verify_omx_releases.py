"""Validate native sources, robot files, runtime identity, results and embedded media in both releases."""
import csv
import hashlib
import json
import posixpath
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = ROOT / "versions"
NS = {"p":"http://schemas.openxmlformats.org/presentationml/2006/main",
      "a":"http://schemas.openxmlformats.org/drawingml/2006/main",
      "r":"http://schemas.openxmlformats.org/officeDocument/2006/relationships"}


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def tree(path):
    return {str(p.relative_to(path)):sha(p) for p in path.rglob("*") if p.is_file()}


def read(p):
    return json.loads(p.read_text())


def check_links(file):
    for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)",file.read_text()):
        if target.startswith(("https://","http://","#","mailto:")):
            continue
        target=target.split("#",1)[0]
        assert (file.parent/target).exists(), f"{file} -> {target}"


def run():
    native,old=(VERSIONS/n for n in ("openai_gym","gymnasium"))
    src=Path("source/omx_train_ws")
    meshes=tree(native/src/"assets")
    robot=tree(native/"source/robot_packages")
    assert meshes==tree(old/src/"assets") and robot==tree(old/"source/robot_packages")
    assert tree(native/src/"configs")==tree(old/src/"configs")
    imports=[]
    for p in sorted((native/src/"envs").glob("omx_turtlebot3_*_env.py")):
        prev=(old/src/"envs"/p.name).read_text()
        expected=prev.replace("import gymnasium as gym\n","import gym\n").replace("from gymnasium import spaces\n","from gym import spaces\n")
        assert p.read_text()==expected and "import gymnasium" not in expected
        if expected!=prev:
            imports.append(p.name)
    checks=dict(identical_asset_files=len(meshes),identical_robot_files=len(robot),shared_robot_packages=sum(
                p.name=="package.xml" for p in (native/"source/robot_packages").rglob("package.xml")),
                native_modules_with_api_import_changes=imports, versions={})
    for base,backend,version in ((native,"gym","0.26.2"),(old,"gymnasium","1.3.0")):
        spec=read(base/"experiment.json");sweep=base/spec["sweep"];ablation=base/spec["residual_ablation"]
        smoke=read(base/"reports/environment_smoke.json")
        assert smoke["framework"]==backend and smoke["version"]==version and smoke["gym_loaded"]!=(smoke["gymnasium_loaded"])
        assert smoke["gym_loaded"]==(backend=="gym")
        replay=read(base/"reports/standalone_policy_replay.json")
        assert replay["backend"]==backend and replay["matched_stored_evaluation"] and not replay["sb3_loaded"]
        assert replay["gym_loaded"]==(backend=="gym") and replay["gymnasium_loaded"]==(backend=="gymnasium")
        assert (sweep.name.startswith("openai_gym_omx_"))==(backend=="gym")
        assert (ablation.name.startswith("openai_gym_scale_"))==(backend=="gym")
        with (sweep/"analysis/all_evaluations.csv").open() as f:
            assert len(list(csv.DictReader(f)))==600
        with (ablation/"episodes.csv").open() as f:
            assert len(list(csv.DictReader(f)))==150
        with (sweep/"parent_reference/evaluation.csv").open() as f:
            parent_episodes = list(csv.DictReader(f))
        assert len(parent_episodes)==50 and len({r["eval_seed"] for r in parent_episodes})==50
        with (sweep/"analysis/training_rollouts.csv").open() as f:
            rollouts = list(csv.DictReader(f))
        summary = read(sweep/"analysis/summary.json")
        assert len(rollouts)==1176 and len(summary["models"])==12
        last = [r for r in rollouts if int(r["time/total_timesteps"])==summary["training_steps_per_model"]]
        assert len({(r["condition"],r["training_seed"]) for r in last})==12
        assert all(r[k] for r in rollouts for k in ("train/value_loss","train/approx_kl","train/std"))
        for m in summary["models"]:
            assert sha(base/m["model"])==m["model_sha256"]
        if backend=="gym":
            single=base/read(sweep/"analysis/native_video.json")["video"]
            repeated = read(sweep/"optimizer_replay/verification.json")
            assert repeated["matched_weights_optimizer_and_all_logged_updates"] and repeated["models"]==8
            check_links(base/"reports/OPENAI_GYM_OMX.md");check_links(base/"reports/RL_TRAINING_GUIDE.md")
        else:
            single=base/"video/mujoco/v6_mujoco_demo_20261128T100440_575507Z/v6_ppo_seed8000.mp4"
        expected={11:single,13:base/"video/comparison/mp_control_vs_ppo_hardware.mp4",
                  16:base/read(sweep/"analysis/case_video.json")["video"]}
        ppt=base/spec["presentation"]
        with ZipFile(ppt) as z:
            assert z.testzip() is None
            slides=[name for name in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+.xml",name)]
            assert len(slides)==16
            cover=" ".join(x.text or "" for x in ET.fromstring(z.read("ppt/slides/slide1.xml")).findall(".//a:t",NS))
            assert ("OpenAI Gym 0.26.2" if backend=="gym" else "Gymnasium") in cover
            assert ("Gymnasium" if backend=="gym" else "OpenAI Gym 0.26.2") not in cover
            for n,path in expected.items():
                slide=ET.fromstring(z.read(f"ppt/slides/slide{n}.xml"))
                rid=slide.find(".//a:videoFile",NS).get("{"+NS["r"]+"}link")
                rel=next(x for x in ET.fromstring(z.read(f"ppt/slides/_rels/slide{n}.xml.rels")) if x.get("Id")==rid)
                target=posixpath.normpath(posixpath.join("ppt/slides",rel.get("Target")))
                assert hashlib.sha256(z.read(target)).hexdigest()==sha(path)
        check_links(base/"README.md")
        check_links(base/"reports/SIM_TO_REAL_CONTROL.md")
        checks["versions"][backend]=dict(version=version,models=12,rollouts=1176,paired_evaluations=600,
                models_with_final_update=len(last),ablation_episodes=150,starting_policy_episodes=len(parent_episodes),deck_slides=16,
                matched_embedded_videos={str(k):str(v.relative_to(base)) for k,v in expected.items()})
    check_links(VERSIONS/"comparison/README.md")
    (VERSIONS/"comparison/release_validation.json").write_text(json.dumps(checks,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(checks,ensure_ascii=False,indent=2))


if __name__=="__main__":
    run()
