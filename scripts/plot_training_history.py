#!/usr/bin/env python3
"""Plot full recorded runs and the checkpoint-verified v5-to-v6 lineage."""
import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'data/cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

OUT = ROOT/'image/training/full_history'
COLORS = ['#176f86', '#d77735']


def load(run):
    with (ROOT/run['directory']/'metrics/progress.csv').open() as stream:
        return list(csv.DictReader(stream))


def series(rows, key, offset=0, maximum=None):
    filtered = [r for r in rows if r.get(key) and
                (maximum is None or float(r['time/total_timesteps']) <= maximum)]
    return ([float(r['time/total_timesteps'])+offset for r in filtered], [float(r[key]) for r in filtered])


def setup(axis, title, ylabel):
    axis.set(title=title, xlabel='Aggregate environment steps', ylabel=ylabel)
    axis.grid(alpha=.2)
    axis.ticklabel_format(axis='x', style='sci', scilimits=(3, 3))


def save(fig, name, caption):
    fig.text(.5, .014, caption, ha='center', fontsize=10)
    for extension in ('png', 'svg'):
        fig.savefig(OUT/f'{name}.{extension}', dpi=160, bbox_inches='tight')
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    index = json.loads((ROOT/'reports/training_history_index.json').read_text())
    runs = index['runs']
    lineage = index['lineage']
    parent = next(r for r in runs if r['run_id'] == lineage['parent_run_id'])
    adaptation = next(r for r in runs if r['run_id'] == lineage['adaptation_run_id'])
    parent_rows, adaptation_rows = load(parent), load(adaptation)
    branch = lineage['parent_steps']

    keys = [('rollout/ep_rew_mean', 'Mean episode return', 'Return'),
            ('rollout/success_rate', 'Training success rate', 'Fraction'),
            ('rollout/ep_len_mean', 'Mean episode length', 'Control steps')]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.1))
    fig.subplots_adjust(left=.055, right=.98, top=.78, bottom=.22, wspace=.30)
    combined = []
    for axis, (key, title, ylabel) in zip(axes, keys):
        for stage, rows, offset, maximum, color in [('v5 from scratch', parent_rows, 0, branch, COLORS[0]),
                                                   ('v6 adaptation', adaptation_rows, branch, None, COLORS[1])]:
            x, y = series(rows, key, offset, maximum)
            axis.plot(x, y, label=stage, color=color, linewidth=1.8)
            combined.extend(dict(stage=stage, metric=key, aggregate_lineage_steps=int(a), value=b) for a,b in zip(x,y))
        axis.axvline(branch, color='#5f6872', linestyle='--', linewidth=1)
        axis.set_xlim(0, lineage['lineage_steps'])
        if key.endswith('success_rate'):
            axis.set_ylim(-.03, 1.05)
        setup(axis, title, ylabel)
    axes[0].legend(loc='best', fontsize=9)
    fig.suptitle('Final v6 policy lineage: v5 checkpoint at 400,000 + 200,704 v6 steps', y=.97, fontsize=16)
    save(fig, 'v6_full_lineage', 'Dashed line: checkpoint branch and speed-profile change. Curves stay separate at the boundary. Training statistics only.')
    with (OUT/'v6_full_lineage_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['stage','metric','aggregate_lineage_steps','value'])
        writer.writeheader(); writer.writerows(combined)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.1))
    fig.subplots_adjust(left=.055, right=.98, top=.78, bottom=.22, wspace=.30)
    for axis, (key,title,ylabel) in zip(axes,keys):
        x,y=series(parent_rows,key)
        axis.plot(x,y,color=COLORS[0],linewidth=1.7)
        axis.axvline(branch,color=COLORS[1],linestyle='--',label='v6 parent checkpoint')
        if key.endswith('success_rate'):axis.set_ylim(-.03,1.05)
        setup(axis,title,ylabel)
    axes[0].legend(fontsize=9)
    fig.suptitle('Full v5 run: 1,001,472 steps; v6 branched at 400,000',y=.97,fontsize=16)
    save(fig,'v5_full_training','The later v5 training continued independently and is not part of the final v6 policy lineage.')

    for key, stem, ylabel in [('rollout/ep_rew_mean','all_versions_returns','Mean episode return'),
                              ('rollout/success_rate','all_versions_success_rates','Training success fraction')]:
        fig, axes = plt.subplots(4,2,figsize=(14,16))
        fig.subplots_adjust(left=.08,right=.98,top=.93,bottom=.07,hspace=.65,wspace=.25)
        for axis,run in zip(axes.flat,runs):
            x,y=series(load(run),key)
            axis.plot(x,y,color=COLORS[0],linewidth=1.5)
            version=run['version'].replace('omx_turtlebot3','v0')
            if version.startswith('v0_'):version=version[3:]
            state='INTERRUPTED' if run['status']=='interrupted' else 'completed'
            axis.set_title(f"{version}  {run['run_id']}\n{state}, obs={run['observation_size']}, action={run['action_size']}",fontsize=11)
            axis.set(xlabel='Local training steps',ylabel=ylabel)
            axis.ticklabel_format(axis='x',style='sci',scilimits=(3,3));axis.grid(alpha=.2)
            if key.endswith('success_rate'):axis.set_ylim(-.03,1.05)
        fig.suptitle('All recorded training runs: '+ylabel,y=.985,fontsize=17)
        save(fig,stem,'Eight separate runs. Reward definitions and tasks differ across versions. Panels do not establish algorithm rankings.')

    diagnostics=[('train/policy_gradient_loss','Policy gradient loss'),('train/value_loss','Value loss'),
                 ('train/entropy_loss','Entropy loss'),('train/explained_variance','Explained variance'),
                 ('train/approx_kl','Approximate KL'),('train/clip_fraction','Clip fraction')]
    fig, axes=plt.subplots(3,2,figsize=(14,12))
    fig.subplots_adjust(left=.08,right=.98,top=.91,bottom=.08,hspace=.55,wspace=.23)
    for axis,(key,title) in zip(axes.flat,diagnostics):
        for label,rows,offset,maximum,color in [('v5 to parent',parent_rows,0,branch,COLORS[0]),
                                              ('v6 adaptation',adaptation_rows,branch,None,COLORS[1])]:
            x,y=series(rows,key,offset,maximum)
            axis.plot(x,y,color=color,label=label,linewidth=1.5)
        axis.axvline(branch,color='#5f6872',linestyle='--',linewidth=1)
        setup(axis,title,'Logged value')
    axes[0,0].legend(fontsize=9)
    fig.suptitle('Actor, critic and PPO update diagnostics along the v6 lineage',y=.97,fontsize=16)
    save(fig,'ppo_optimization_metrics','Losses are training diagnostics, not success rates. Value loss depends on reward scale; policy loss is not an accuracy score.')

    coverage=dict(runs=len(runs),lineage_steps=lineage['lineage_steps'],parent_curve_last_step=max(series(parent_rows,'rollout/ep_rew_mean',maximum=branch)[0]),
                  adaptation_curve_last_step=max(series(adaptation_rows,'rollout/ep_rew_mean',offset=branch)[0]),
                  parent_run_full_steps=parent['last_logged_steps'],adaptation_steps=adaptation['last_logged_steps'],
                  csv_points=len(combined),missing_rows_interpolated=False,separate_stages_connected=False)
    (ROOT/'reports/training_graph_coverage.json').write_text(json.dumps(coverage,indent=2)+'\n')
    print(json.dumps(coverage,indent=2))
    print(OUT)


if __name__=='__main__':
    main()
