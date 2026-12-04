"""Recover the last optimizer log by independently repeating identical native training runs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
from zipfile import ZipFile

from run_openai_gym_omx import train_native
from ppo_sweep_common import cv2, file_hash, now, save_json, torch
from analyze_ppo_sweep import read_csv


def verify(job):
    run,plan,setting,seed=job
    original=run/setting/str(seed)
    dest=run/"optimizer_replay"/setting/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    meta=json.loads((original/"training.json").read_text())
    if (dest/"verified.json").exists():
        return json.loads((dest/"verified.json").read_text())
    if not (dest/"policy.zip").exists():
        train_native(dest,plan,setting,seed)
    repeated=json.loads((dest/"training.json").read_text())
    assert meta["weights_sha256"]==repeated["weights_sha256"]
    with ZipFile(original/"policy.zip") as a,ZipFile(dest/"policy.zip") as b:
        assert a.read("policy.optimizer.pth")==b.read("policy.optimizer.pth")
    before=read_csv(original/"metrics/progress.csv");after=read_csv(dest/"metrics/progress.csv")
    assert len(before)==len(after)==98
    for a,b in zip(before,after,strict=True):
        assert {k:v for k,v in a.items() if k.startswith(("train/","rollout/"))} == {
               k:v for k,v in b.items() if k.startswith(("train/","rollout/"))}
    assert json.loads((original/"initial_training_layouts.json").read_text())==json.loads((dest/"initial_training_layouts.json").read_text())
    record=dict(condition=setting,training_seed=seed,steps_repeated=repeated["steps"],
                starting_model_sha256=repeated["parent_sha256"],weights_sha256=repeated["weights_sha256"],
                identical_final_optimizer_payload=True,matching_progress_rows=98,
                final_update_metrics=repeated["last_update_metrics"],replay_policy_zip_sha256=file_hash(dest/"policy.zip"))
    save_json(dest/"verified.json",record)
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    run=args.run.resolve();plan=json.loads((run/"plan.json").read_text())
    (run/"optimizer_replay").mkdir(exist_ok=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    jobs=[]
    for setting in plan["conditions"]:
        for seed in plan["training_seeds"]:
            meta=json.loads((run/setting/str(seed)/"training.json").read_text())
            if ("weights_sha256" in meta and "last_update_metrics" not in meta) or (run/"optimizer_replay"/setting/str(seed)/"verified.json").exists():
                jobs.append((run,plan,setting,seed))
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("fork")) as pool:
        completed=[]
        for future in as_completed([pool.submit(verify,j) for j in jobs]):
            record=future.result();completed.append(record)
            print(record["condition"],record["training_seed"],"verified",flush=True)
    for row in completed:
        original=run/row["condition"]/str(row["training_seed"])/"training.json"
        meta=json.loads(original.read_text())
        meta["last_update_metrics"]=row["final_update_metrics"]
        meta["final_update_metrics_source"]=f"optimizer_replay/{row['condition']}/{row['training_seed']}/verified.json"
        save_json(original,meta)
    save_json(run/"optimizer_replay/verification.json",dict(checked_utc=now(),models=len(completed),
        environment="OpenAI Gym 0.26.2",each_replay_started_from_v5=True,
        matched_weights_optimizer_and_all_logged_updates=True,records=completed))


if __name__=="__main__":
    main()
