"""Compare paired, completed OMX runs and write the native release's measured results."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from analyze_ppo_sweep import ROOT, read_json, read_csv, save_csv, dump, plt, np
from matplotlib import font_manager

OLD = ROOT / "data/runs/ppo_sweep_20261128T103424_115948Z"
OLD_SCALE = ROOT / "data/runs/v6_full_20261128T102433_207734Z"
LABELS = {"base":"기본 설정", "lr_high":"학습률 2배", "gamma_low":"할인율 0.98", "entropy_high":"엔트로피 계수 10배"}
FAMILY = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name()


def lineage(run):
    out = ROOT/"image/openai_gym"
    out.mkdir(parents=True, exist_ok=True)
    plan = read_json(run/"plan.json")
    ancestor = next((ROOT/"data/training_history/omx_turtlebot3_v5").glob("*/metrics/progress.csv"))
    raw = read_csv(ancestor)
    adapted = read_csv(run/"base"/str(plan["training_seeds"][0])/"metrics/progress.csv")
    rows = []
    for stage, data, offset in (("v5 from scratch",raw,0),("OpenAI Gym v6 PPO",adapted,400000)):
        for r in data:
            step = int(r["time/total_timesteps"])
            if not offset and step > 400000:
                break
            for metric in ("rollout/ep_rew_mean","rollout/success_rate"):
                if r.get(metric):
                    rows.append(dict(stage=stage, metric=metric, aggregate_lineage_steps=step+offset, value=float(r[metric])))
    assert max(r["aggregate_lineage_steps"] for r in rows) == 600704
    save_csv(out/"lineage.csv", rows)
    plt.rcParams["font.family"] = FAMILY
    fig,axes=plt.subplots(2,1,figsize=(10.4,6.6),sharex=True,layout="constrained")
    for ax,key,title in zip(axes,("rollout/ep_rew_mean","rollout/success_rate"),("학습 에피소드 평균 누적 보상","학습 에피소드 성공률 (%)")):
        for stage,label,color in (("v5 from scratch","공통 v5 사전학습 기록","#526D7D"),("OpenAI Gym v6 PPO","OpenAI Gym v6 재학습 · 기본 설정 · 시드 642","#05796D")):
            selected=[r for r in rows if r["stage"]==stage and r["metric"]==key]
            ax.plot([r["aggregate_lineage_steps"]/1000 for r in selected],
                    [r["value"]*(100 if key.endswith("rate") else 1) for r in selected],label=label,color=color,lw=2)
        ax.axvline(400,color="#A35D38",ls="--",lw=1)
        ax.set_ylabel(title)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
    axes[0].legend(frameon=False,loc="lower right")
    axes[-1].set_xlabel("체크포인트 계보의 누적 학습 스텝 (천)")
    fig.suptitle("같은 v5 체크포인트에서 시작한 OMX 로봇팔 학습",fontsize=18)
    for ext in ("png","svg"):
        fig.savefig(out/f"training_history.{ext}",dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,sharey=True,layout="constrained")
    for axis,(setting,label) in zip(axes.flat,LABELS.items(),strict=True):
        for seed,color in zip(plan["training_seeds"],("#216C9B","#CB6A39","#087D68"),strict=True):
            progress=read_csv(run/setting/str(seed)/"metrics/progress.csv")
            points=[(int(row["time/total_timesteps"])/1000,float(row["rollout/ep_rew_mean"]))
                    for row in progress if row.get("rollout/ep_rew_mean")]
            axis.plot(*zip(*points),color=color,lw=1.6,label=f"시드 {seed}")
        axis.set_title(label,loc="left",weight="bold")
        axis.spines[["right","top"]].set_visible(False)
        axis.grid(axis="y",alpha=.2)
    axes[0,0].legend(frameon=False,ncol=3,fontsize=9)
    fig.supxlabel("v6 추가 학습 스텝 (천)")
    fig.supylabel("최근 완료된 학습 에피소드의 평균 누적 보상")
    fig.suptitle("OpenAI Gym · 12개 OMX 정책의 전체 추가 학습 곡선",fontsize=18)
    for ext in ("png","svg"):
        fig.savefig(out/f"training_by_seed.{ext}",dpi=170)
    plt.close(fig)


def compare(run,scale):
    out=ROOT/"versions/comparison"
    out.mkdir(parents=True,exist_ok=True)
    plan=read_json(run/"plan.json")
    assert plan==read_json(OLD/"plan.json") and read_json(run/"run.json")["status"]=="completed"
    oldstats=read_json(OLD/"analysis/summary.json")["stats"]
    summary=read_json(run/"analysis/summary.json")
    stats=summary["stats"]
    native_source=ROOT/"versions/openai_gym/source/omx_train_ws"
    base_source=ROOT/"source/omx_train_ws"
    source_records=[]
    for f in sorted((native_source/"envs").glob("omx_turtlebot3_*_env.py")):
        original=(base_source/"envs"/f.name).read_bytes()
        native_bytes=f.read_bytes()
        assert original.replace(b"import gymnasium as gym\n",b"import gym\n").replace(
            b"from gymnasium import spaces\n",b"from gym import spaces\n")==native_bytes
        source_records.append(dict(module=f.name,
            original_task_sha256=hashlib.sha256(original).hexdigest(),
            native_gym_sha256=hashlib.sha256(native_bytes).hexdigest(),
            only_gym_imports_changed=original!=native_bytes))
    dump(run/"analysis/native_source_provenance.json",dict(
        native_environment="gym.make('OMXShelf-v0')",gym_release="0.26.2",engine="MuJoCo 3.10.0",
        run_json_source_sha256="Hashes of the frozen source used as port input in the paired experiment",
        files=source_records))
    paired=[]; models=[]
    for k in plan["conditions"]:
        for seed in plan["training_seeds"]:
            new=run/k/str(seed); prior=OLD/k/str(seed)
            a,b=(read_json(p/"training.json") for p in (new,prior))
            assert a["effective_ppo"]==b["effective_ppo"] and a["initial_weights_sha256"]==b["initial_weights_sha256"]
            assert read_json(new/"initial_training_layouts.json")==read_json(prior/"initial_training_layouts.json")
            nrows,orows=(read_csv(p/"evaluation.csv") for p in (new,prior))
            assert len(nrows)==len(orows)==50
            for n,o in zip(nrows,orows,strict=True):
                assert [n[key] for key in ("condition","training_seed","eval_seed","initial_condition_sha256")]==[
                       o[key] for key in ("condition","training_seed","eval_seed","initial_condition_sha256")]
                paired.append(dict(condition=k,training_seed=seed,eval_seed=int(n["eval_seed"]),
                    layout_sha256=n["initial_condition_sha256"],gym_success=int(n["success"]),gymnasium_success=int(o["success"]),
                    gym_reason=n["failure_reason"],gymnasium_reason=o["failure_reason"],
                    gym_return=float(n["episode_return"]),gymnasium_return=float(o["episode_return"]),
                    delta_return=float(n["episode_return"])-float(o["episode_return"]),
                    delta_seconds=float(n["seconds"])-float(o["seconds"]),delta_steps=int(n["steps"])-int(o["steps"])))
            with ZipFile(new/"policy.zip") as z,ZipFile(prior/"policy.zip") as oldzip:
                same_optimizer=z.read("policy.optimizer.pth")==oldzip.read("policy.optimizer.pth")
            models.append(dict(condition=k,training_seed=seed,gym_weights_sha256=a["weights_sha256"],
                gymnasium_weights_sha256=b["weights_sha256"],same_weights=a["weights_sha256"]==b["weights_sha256"],
                identical_optimizer_payload=same_optimizer))
    assert len(paired)==600 and len({(p["condition"],p["training_seed"],p["eval_seed"]) for p in paired})==600
    save_csv(out/"paired_episodes.csv",paired);save_csv(out/"paired_policies.csv",models)
    newscale=read_csv(scale/"episodes.csv");oldscale=read_csv(OLD_SCALE/"episodes.csv")
    assert len(newscale)==len(oldscale)==150
    for n,o in zip(newscale,oldscale,strict=True):
        assert all(n[k]==o[k] for k in ("seed","residual_scale","initial_condition_sha256"))
    checks=dict(same_success=sum(r["gym_success"]==r["gymnasium_success"] for r in paired),
        same_reason=sum(r["gym_reason"]==r["gymnasium_reason"] for r in paired),
        same_weights=sum(m["same_weights"] for m in models),same_optimizer=sum(m["identical_optimizer_payload"] for m in models),
        maximum_return_delta=max(abs(r["delta_return"]) for r in paired),
        maximum_seconds_delta=max(abs(r["delta_seconds"]) for r in paired),
        ablation_same_success=sum(n["cycle_success"]==o["cycle_success"] for n,o in zip(newscale,oldscale,strict=True)),
        old_run=OLD.name,new_run=run.name)
    dump(out/"comparison.json",checks)
    svgbase=out/"success_by_backend"
    plt.rcParams["font.family"]=FAMILY
    fig,ax=plt.subplots(figsize=(9.5,5.1),layout="constrained")
    keys=list(LABELS);x=np.arange(len(keys))
    for shift,values,title,color in ((-.18,[stats[k]["success_pct"] for k in keys],"OpenAI Gym 0.26.2","#087C6B"),
                                     (.18,[oldstats[k]["success_pct"] for k in keys],"Gymnasium 1.3.0","#6D8093")):
        bars=ax.bar(x+shift,values,.33,label=title,color=color)
        ax.bar_label(bars,labels=[f"{v:.1f}" for v in values],padding=4,fontsize=11)
    ax.set(xticks=x,xticklabels=list(LABELS.values()),ylim=(0,111),ylabel="평가 성공률 (%)",yticks=range(0,101,20))
    ax.set_title("같은 선반 배치에서 두 환경 API로 재현한 PPO 성능",fontsize=18,pad=16)
    ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.09),ncol=2)
    ax.spines[["top","right"]].set_visible(False)
    for ext in ("png","svg"):fig.savefig(svgbase.with_suffix("."+ext),dpi=170)
    plt.close(fig)
    table="\n".join(f"| {LABELS[k]} | {stats[k]['successes']}/150 ({stats[k]['success_pct']:.1f}%) | {oldstats[k]['successes']}/150 ({oldstats[k]['success_pct']:.1f}%) | {stats[k]['success_pct']-oldstats[k]['success_pct']:+.1f} |" for k in keys)
    (out/"README.md").write_text(f"""# 같은 OMX 로봇팔에서 환경 API만 바꾼 결과

[OpenAI Gym 실험](../openai_gym/README.md)과 [Gymnasium 실험](../gymnasium/README.md)은 각자 모델 12개를 학습했다. 로봇 모델, MuJoCo 3.10.0, v5 부모 가중치, PPO 설정, 4개 병렬 환경의 최초 배치와 평가 배치를 대조했다. 학습 시드 3개가 같은 50개 배치를 반복하므로 설정 하나의 분모 150에는 배치 반복이 들어간다.

| PPO 설정 | OpenAI Gym 0.26.2 | Gymnasium 1.3.0 | 성공률 차이 (%p) |
|---|---:|---:|---:|
{table}

![설정별 성공률](success_by_backend.png)

600쌍 중 성공 판정은 {checks['same_success']}쌍, 실패 사유는 {checks['same_reason']}쌍에서 일치했다. 에피소드 누적 보상의 최대 절대차는 {checks['maximum_return_delta']:.9g}, 시뮬레이션 시간의 최대 절대차는 {checks['maximum_seconds_delta']:.9g}초였다. 두 실행의 최종 정책 텐서 해시는 {checks['same_weights']}/12개, 저장된 옵티마이저 상태는 {checks['same_optimizer']}/12개가 일치했다. 보정 강도 실험에서도 성공 판정이 {checks['ablation_same_success']}/150쌍 일치했다. 결론의 범위는 이 로봇, 이 물리 설정과 시드다.

[에피소드 600쌍](paired_episodes.csv) · [정책 12쌍](paired_policies.csv) · [검증 수치](comparison.json)
""")
    return summary


def native_report(run,scale,info):
    s=info["stats"];g=s["gamma_low"];b=s["base"]; common=len(info["common_layouts_all_models"])
    r=run.name
    table="\n".join(f"| {klabel} | {' / '.join(map(str,s[k]['successes_by_training_seed']))} | {s[k]['successes']}/150 ({s[k]['success_pct']:.1f}%) | {s[k]['return_all']:.2f} | {s[k]['common_success_seconds']:.2f}초 |" for k,klabel in LABELS.items())
    sc=read_json(scale/"summary.json")["conditions"]
    scale_lines="\n".join(f"| {v['residual_scale']:.2f} | {v['successes']}/{v['episodes']} | {v['mean_total_reward']:.2f} | {v['common_success_mean_time_s']:.2f}초 |" for v in sc)
    paired=g["paired"]
    lr,entropy=s["lr_high"],s["entropy_high"]
    lr_delta=" / ".join(f"{i-j:+d}" for i,j in zip(lr["successes_by_training_seed"],b["successes_by_training_seed"],strict=True))
    check=read_json(run/"backend_check.json")
    captured = sum("last_update_metrics" in read_json(p) for p in run.glob("*/*/training.json"))
    repeats = sum("final_update_metrics_source" in read_json(p) for p in run.glob("*/*/training.json"))
    if captured == 12:
        telemetry = "보상·성공률과 정책·가치 함수의 진단 지표를 12개 모델의 98번 업데이트에 맞췄다."
        if repeats:
            telemetry += (f" 마지막 옵티마이저 로그가 필요했던 {repeats}개 모델은 같은 v5에서 같은 시드로 OpenAI Gym 학습을 재현했다. "
                          "98행의 기존 학습 기록, 최종 가중치와 옵티마이저 상태가 모두 일치한 뒤 마지막 업데이트를 기록했다. "
                          f"[재현 검증](../data/runs/{r}/optimizer_replay/verification.json)")
    else:
        telemetry = (f"손실·KL은 모든 모델에서 1~97번째 업데이트까지 기록했다. 마지막 손실 원자료가 있는 모델은 {captured}개다. "
                     f"나머지 {12-captured}개는 마지막 손실을 결측으로 두고 행동 표준편차는 저장한 정책의 log_std로 확인했다.")
    content=f"""# OpenAI Gym 0.26.2에서 측정한 OMX 로봇팔 PPO

TurtleBot3에 고정한 OpenMANIPULATOR-X가 선반의 두 물체 중 지정된 하나를 집어 운반차에 놓고 시작 자세로 돌아오는 과제다. 같은 v5 정책에서 다시 학습한 네 설정 가운데 할인율 0.98이 **{g['successes']}/150회({g['success_pct']:.1f}%)** 성공했다.

## 실험 환경과 학습 조건

원본 OpenAI Gym으로 등록한 `OMXShelf-v0`에서 초기화와 물리 스텝을 실행했다. reset은 관측과 info를, step은 관측·보상·terminated·truncated·info를 반환한다. MJCF, 관절과 그리퍼, 마커 투영·PnP, 센서 잡음, 보상식, 접촉·정지 판정은 프로젝트 v6 소스를 사용한다. 물리 적분 간격은 2 ms이고 정책은 20 ms마다 행동을 고른다. Stable-Baselines3 2.9.0이 받는 Box 형식만 옵티마이저 경계에서 변환했다. NumPy 2.4.6에서 원본 Gym의 자동 환경 검사기가 참조하는 np.bool8이 없어 해당 검사기를 끄고 배열 경계, 자료형, 반환값과 종결 플래그를 직접 검증했다.

공통 v5 400,000스텝 체크포인트에서 12회 별도로 시작했다. 모델당 추가 학습 200,704스텝(4환경 × 512스텝 × 98회), 총 2,408,448스텝이다. 학습 시드는 642·1642·2642, 평가 시드는 9000~9049다. 모든 정책은 같은 50개 배치에서 평균 행동으로 평가했다. [환경 설정](../source/omx_train_ws/configs/omx_turtlebot3_v6.yaml) · [PPO 설정과 시드](../configs/v6_ppo_sweep.json) · [실행 기록](../data/runs/{r}/run.json)

## 상태·행동·보상과 모델

관측은 69차원이다. 관절 위치·속도, 손가락과 손끝 위치, 관절 목표, 작업 단계, 마커 기반 물체 위치·자세·유효성, 이전 행동이 들어간다. Actor는 Tanh 은닉층 128·128을 거쳐 네 관절의 연속 보정 행동을 출력한다. 각 행동을 [−1, 1]로 제한해 기준 궤적에 반영한다. Critic은 같은 관측에서 할인된 미래 보상의 기댓값 하나를 예측한다. 보상은 관절 목표 오차 감소, 행동 크기·변화 비용, 단계 통과·임무 성공 보너스, 실패 비용으로 구성된다. [관측 항목과 보상 구현](../source/omx_train_ws/envs/omx_turtlebot3_v5_env.py) · [정책 구조](ppo_model_spec.json)

기본 학습률 0.00015, 할인율 0.995, 엔트로피 계수 0.002, 미니배치 256, epoch 5, GAE λ 0.95, PPO clip 0.20, 가치 손실 계수 0.5를 썼다. 기본 대비 학습률만 0.00030, 할인율만 0.98, 또는 엔트로피 계수만 0.020으로 변경했다. 재실험할 때는 위 JSON의 conditions 항목 하나를 바꾸면 된다.

## 평가 600회

| 설정 | 시드 642 / 1642 / 2642 성공 횟수 (각 50회) | 전체 성공 | 평균 누적 보상 | 공통 성공 배치의 평균 시간 |
|---|---:|---:|---:|---:|
{table}

할인율을 0.995에서 0.98로 내렸을 때 기본 정책의 실패 {paired['gained']}회가 성공으로 바뀌었고 성공에서 실패로 바뀐 경우는 {paired['lost']}회였다. 성공률 차이는 {paired['delta_success_pp']:+.1f}%p다. 목표 마커 관측 만료는 기본 {b['outcomes'].get('stale_rgb_target',0)}회, 할인율 0.98에서 {g['outcomes'].get('stale_rgb_target',0)}회였다. 시간은 12개 정책이 모두 성공한 {common}개 배치에서 계산했다. 빠르게 실패한 에피소드가 평균 소요 시간을 낮추는 효과를 제외했다. 추가 학습 전 v5 부모는 같은 평가에서 {info['frozen_parent_reference']['successes']}/50회 성공했다. 세 학습 시드는 같은 배치를 반복하므로 150회는 고유 선반 배치 50개에 대한 결과다.

학습률을 2배로 높이면 기본 대비 시드별 성공 횟수가 {lr_delta}회 변했다. 전체 성공률 차이는 {lr['paired']['delta_success_pp']:+.1f}%p로, 시드에 따라 변화 방향이 달랐다. 엔트로피 계수를 10배로 높인 모델은 {entropy['successes']}/150회 성공했다. 학습 종료 시 행동 분포의 평균 표준편차는 기본 {b['mean_final_std']:.3f}, 엔트로피 10배 {entropy['mean_final_std']:.3f}였다. 평균 행동으로 실행한 성공률은 기본 대비 {entropy['paired']['delta_success_pp']:+.1f}%p였다.

할인율 0.98과 기본 설정 사이 성공률 차이의 배치 부트스트랩 95% 구간은 {paired['success_pp_ci95'][0]:+.1f}~{paired['success_pp_ci95'][1]:+.1f}%p다. 같은 배치에 속한 학습 시드 세 개를 묶어 배치 50개를 20,000회 재표집했다. 이 구간은 학습 시드 세 개를 고정한 비교에 해당한다. [설정별 쌍대 비교](../data/runs/{r}/analysis/paired_contrasts.csv)

[학습·평가 그래프](../image/parameter_study/{r}/) · [사전학습과 전체 추가 학습 그래프](../image/openai_gym/training_history.png) · [설정·시드별 12개 학습 곡선](../image/openai_gym/training_by_seed.png) · [12개 모델별 결과](../data/runs/{r}/analysis/model_results.csv) · [에피소드별 측정값](../data/runs/{r}/analysis/all_evaluations.csv) · [전체 1,176개 학습 구간](../data/runs/{r}/analysis/training_rollouts.csv)

학습 보상·성공률은 최근 완료된 최대 100개의 학습 에피소드에서 계산한다. {telemetry}

## 보정 강도 실험 150회

기존 고정 v6 체크포인트에 같은 배치 50개를 제공하고 보정 계수만 바꿨다. 0.00은 MuJoCo 내부 기준 경로를 따르는 0 행동이다. 실물 mp_control 시연은 ROS 제어기에서 별도로 촬영했다.

| 보정 계수 | 성공 | 전체 평균 보상 | 세 조건 공통 성공 배치의 평균 시간 |
|---:|---:|---:|---:|
{scale_lines}

[보정 강도 평가 150행](../data/runs/{scale.name}/episodes.csv) · [실물 제어 경로 설명](SIM_TO_REAL_CONTROL.md) · [운영자가 확인한 실물 비교 영상](../video/comparison/mp_control_vs_ppo_hardware.mp4)

## 시뮬레이션 영상과 검증

할인율 0.98, 학습 시드 642의 저장 정책을 첫 평가 배치 9000에서 다시 실행했다. 영상은 MuJoCo 물리 시간과 같은 속도로 재생된다. 실물 촬영은 보관된 배포 정책의 시연이며 이번 12개 정책의 성능 수치는 시뮬레이션에서 측정했다. [OpenAI Gym 동영상](../video/mujoco/{r}/openai_gym_omx.mp4) · [같은 배치에서 두 정책 비교](../video/mujoco/{r}/ppo_setting_case.mp4)

환경 전환 검증은 같은 행동을 {sum(e['steps'] for e in check['episodes']):,}스텝 입력해 수행했다. 두 확인 에피소드의 관측·관절 위치·보상 차이는 기록된 최대 절대차로 대조할 수 있다. [API와 궤적 확인 기록](../data/runs/{r}/backend_check.json) · [공식 OpenAI Gym 배포 정보](https://pypi.org/project/gym/0.26.2/)
"""
    (ROOT/"reports/OPENAI_GYM_OMX.md").write_text(content.replace(
        "../source/omx_train_ws/", "../versions/openai_gym/source/omx_train_ws/"))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("scale",type=Path)
    args=parser.parse_args()
    native,scale=args.run.resolve(),args.scale.resolve()
    lineage(native)
    native_report(native,scale,compare(native,scale))
