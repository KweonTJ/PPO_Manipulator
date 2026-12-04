#!/usr/bin/env python3
"""Export the source-backed control comparison and Actor/Critic explanation figures."""
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'data/cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Rectangle, FancyArrowPatch

FONT=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
INK='#183342';MUTED='#526674';BLUE='#176f86';ORANGE='#b76024'


def text(ax,x,y,label,size=20,color=INK,ha='left',weight='normal',va='center'):
    ax.text(x,y,label,fontproperties=FONT,fontsize=size,color=color,ha=ha,va=va,
            weight=weight,linespacing=1.5)


def box(ax,x,y,w,h,label,color=BLUE,size=19):
    ax.add_patch(Rectangle((x,y),w,h,facecolor='#f2f6f8',edgecolor=color,linewidth=1.6))
    text(ax,x+w/2,y+h/2,label,size=size,ha='center')


def arrow(ax,start,end):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle='-|>',mutation_scale=18,color=MUTED,linewidth=1.6))


def canvas(title):
    fig,ax=plt.subplots(figsize=(16,9))
    fig.subplots_adjust(left=.025,right=.975,top=.97,bottom=.035)
    ax.set(xlim=(0,16),ylim=(0,9));ax.axis('off')
    text(ax,.4,8.5,title,size=30,weight='bold')
    return fig,ax


def save(fig,name):
    out=ROOT/'image/explanations';out.mkdir(parents=True,exist_ok=True)
    for ext in ('png','svg'):fig.savefig(out/f'{name}.{ext}',dpi=160,facecolor='white')
    plt.close(fig)
    print(out/f'{name}.png')


def main():
    fig,ax=canvas('MuJoCo와 실물의 팔 제어 차이')
    text(ax,.4,7.85,'같은 v6 정책을 서로 다른 기준 경로와 명령 실행 방식에 연결',size=20,color=MUTED)
    for x,title,color,labels in [(.4,'MuJoCo 학습·시연',BLUE,
      ['IK 기준 경로\n집기·후퇴·높이 유지 경유점',
       '20 ms마다 PPO 보정\n다음 관절 목표를 증분으로 갱신',
       'MuJoCo 위치 서보와 물리 적분\n접촉·배치·복귀 상태 판정']),
      (8.4,'실물 ROS 배포',ORANGE,
      ['mp_control 기준 경로\n실측 집기 자세·들기·회전·복원',
       '경로 구간을 받을 때 PPO 보정\n목표에 오프셋, 유사 명령 전송 제한',
       '실제 관절 제어기와 모터\n관절 피드백·카메라·상태 관측'])]:
        text(ax,x,7.14,title,size=25,color=color,weight='bold')
        for y,label in zip([5.35,3.35,1.35],labels):box(ax,x,y,7.2,1.45,label,color)
        arrow(ax,(x+3.6,5.3),(x+3.6,4.85));arrow(ax,(x+3.6,3.3),(x+3.6,2.85))
    text(ax,.4,.71,'경로·보정 적용 시점·관측이 달라 동작도 달라질 수 있음',size=20,weight='bold')
    text(ax,.4,.25,'모터·마찰·지연의 차이도 가능하지만, 요인별 기여도는 별도 계측이 필요함',size=16,color=MUTED)
    save(fig,'sim_real_control_comparison')

    fig,ax=canvas('PPO에서 State, Policy, Value, Reward의 역할')
    text(ax,.4,7.85,'저장된 v6 ActorCriticPolicy의 실제 구조',size=20,color=MUTED)
    box(ax,.4,3.75,3.5,2.7,'관측 69차원\n관절·목표·물체·단계\n접촉·이전 행동 등',BLUE,19)
    box(ax,5.0,5.45,6.0,1.4,'Actor: 69 → 128 → 128 → 4\nTanh 은닉층, Gaussian 행동 평균',BLUE,19)
    box(ax,5.0,2.65,6.0,1.4,'Critic: 69 → 128 → 128 → 1\n할인 미래 보상의 기대값 V(o)',ORANGE,19)
    ax.plot([3.9,4.35,4.35],[5.1,5.1,6.15],color=MUTED,linewidth=1.6)
    ax.plot([4.35,4.35],[5.1,3.35],color=MUTED,linewidth=1.6)
    arrow(ax,(4.35,6.15),(4.98,6.15));arrow(ax,(4.35,3.35),(4.98,3.35))
    arrow(ax,(11.02,6.15),(11.65,6.15));arrow(ax,(11.02,3.35),(11.65,3.35))
    box(ax,11.7,5.45,3.85,1.4,'보정 행동 4개\n기준 경로에 반영',BLUE,19)
    box(ax,11.7,2.65,3.85,1.4,'가치 예측 1개\n학습의 기준으로 사용',ORANGE,19)
    text(ax,.4,1.75,'학습: 관측·행동·보상·다음 관측 수집 → GAE / return target → PPO 갱신',size=19,weight='bold')
    text(ax,.4,1.1,'Reward는 환경이 계산하는 점수. Policy와 Value의 가중치는 경험으로 학습.',size=19)
    text(ax,.4,.4,'관측·행동·보상은 문제 설계, 학습률·batch·epoch 등은 하이퍼파라미터',size=17,color=MUTED)
    save(fig,'ppo_state_policy_value')


if __name__=='__main__':main()
