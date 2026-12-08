"""Plot the phase response and the frozen real ladder observation."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from phase_paths import OUT, bound_run, csv_rows, digest, experiment, load, relative, stage


INK = '#233946'
BLUE = '#256d82'
RUST = '#a45137'
GRAY = '#73858f'
GRID = '#e2eaee'
RESPONSES = -3, -1, 0, 3, 7


def evidence_panel(ax, domains):
    rows = [domains[key]['rod']['phase_metrics'] for key in ('synthetic', 'stereo')]
    positions = np.arange(2)
    keys = ('same_phase_log_points', 'adjacent_phase_log_points', 'fill_log_points')
    labels = ('14 px，同相位', '13 / 15 px，跨相位', '换填边，同位移')
    for i, (color, key, label) in enumerate(zip((GRAY, BLUE, RUST), keys, labels, strict=True)):
        values = [row[key] for row in rows]
        bars = ax.bar(positions+(i-1)*.235, values, width=.21, color=color, label=label)
        ax.bar_label(bars, labels=[f'{v:.2f}' for v in values], padding=3, fontsize=9)
    ax.set_xticks(positions, ('合成窄前景', '实拍窄前景'))
    ax.set(ylim=(0., 4.13), ylabel='前景响应的平均差（对数点）')
    ax.set_title('靠近同一个位移量时\n跨相位的深度响应更大', loc='left')
    ax.grid(axis='y', color=GRID)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.18), fontsize=9)


def ladder_panel(ax, evidence):
    lookup = {(r['fill'], int(r['cycle']), int(r['phase'])): float(r['continuity03']) for r in evidence
              if r['method'] == 'known' and r['axis'] == r['normal_axis']}
    for fill, color, label in (('reflect', BLUE, '镜像填边'), ('edge', RUST, '边缘复制')):
        values = np.array([[100.*lookup[fill, drift, shift] for shift in RESPONSES] for drift in (-14,0,14)])
        for row in values:
            ax.plot(RESPONSES, row, alpha=.35, color=color, lw=1.4)
        ax.plot(RESPONSES, np.median(values, axis=0), marker='o', ms=4, color=color, lw=2.2, label=label)
    ax.axhline(70., color=GRAY, linestyle='--', lw=1.0, label='完整检出门槛')
    ax.set_xticks(RESPONSES)
    ax.set_yticks((0, 25, 50, 75, 100), ('0%', '25%', '50%', '75%', '100%'))
    ax.set(xlim=(-4., 8.), ylim=(-4., 108.), xlabel='相位偏移（模型输入像素）', ylabel='两条边最长连续部分')
    ax.set_title('Ladder 实拍 · 同一段窄前景\n三次周期重复和两种填边', loc='left')
    ax.grid(axis='y', color=GRID)
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.18), fontsize=9)


def budget_panel(ax, domains, timing):
    rods, false = [domains['stereo'][kind]['thresholds']['3'] for kind in ('rod','print')]
    order = ('base', 'baseline_plus7_union', 'high')
    label = ('标准分辨率一次', '标准分辨率＋一次移位', '高分辨率一次')
    times = [timing[k] for k in ('typical_seconds','pair_seconds','high_seconds')]
    values = [rods[key] for key in order]
    bars = ax.barh(range(3), values, color=(GRAY, BLUE, BLUE), height=.48)
    for y, (value, method) in enumerate(zip(values, order, strict=True)):
        ax.text(value+.18, y, f'{value}/10', va='center', color=INK, fontsize=10)
        ax.text(.22, y, f'平面误报 {false[method]}/27', va='center', color='white', fontsize=8.9)
    ax.set_yticks(range(3), [f'{name}\n{t:.1f} ms' for name,t in zip(label, times, strict=True)])
    ax.set(xlim=(0., 11.5), ylim=(2.56, -.57), xlabel='完整检出的实拍窄前景（段）')
    ax.set_xticks((0,2,4,6,8,10))
    ax.set_title('同一批实拍窄前景\n移位与高分辨率找回同一段', loc='left')
    ax.grid(axis='x', color=GRID)


def render_detail(output, freeze, inference, name, site_id):
    selected = next(row for row in load(freeze/'sites.json') if row['scene'] == name)['sites'][site_id]
    lo, hi, rows = (np.asarray(selected[k]) for k in ('lo','hi','line'))
    axis = selected['axis']
    assert axis == 'y'
    with (np.load(freeze/f'{name}.npz', allow_pickle=False) as source,
          np.load(inference/f'{name}.npz', allow_pickle=False) as maps):
        rgb = source['rgb']
        base, shifted = (maps['depth'][1,0,1,id] for id in (2,4))
    x, y = int(np.median(rows)), int(np.median((lo+hi)/2.))
    left, right, top, bottom = x-23, x+24, y-19, y+20
    size = (left-.5, right-.5, bottom-.5, top-.5)
    region = np.s_[top:bottom, left:right]
    low, high = np.percentile(np.r_[base[region].ravel(),shifted[region].ravel()], (2,98))
    fig, ax = plt.subplots(1,4,figsize=(12.9,3.35),width_ratios=(1,1,1,1.25),layout='constrained')
    for a, image, heading in zip(ax[:3], (rgb, base, shifted), ('实拍 RGB', '原相位', '平移 7 px 后移回'), strict=True):
        opts = dict(cmap='viridis_r', vmin=low, vmax=high) if image.ndim == 2 else {}
        displayed = a.imshow(image[region], extent=size, interpolation='nearest', **opts)
        a.plot(rows, lo-.5, color='#fff4d7', lw=.85)
        a.plot(rows, hi+.5, color='#fff4d7', lw=.85)
        a.set_title(heading,loc='left')
        a.set_axis_off()
    bar = fig.colorbar(displayed, ax=ax[1:3], location='bottom', shrink=.78, pad=.07, label='共同深度色标（m）')
    bar.ax.tick_params(labelsize=8.5)
    offsets = np.arange(-7,11)
    for field, color, label in ((base,GRAY,'原相位'),(shifted,BLUE,'平移后')):
        profile = -np.log(field[lo[:,None]+offsets, rows[:,None]].astype(np.float64))
        profile -= np.median(profile[:, :4], axis=1)[:, None]
        ax[3].plot(offsets, 100.*np.median(profile, axis=0), color=color, lw=2, label=label)
    ax[3].axvspan(-.5, np.median(hi-lo)+.5, color='#edc477', alpha=.24, label='参考前景宽度')
    ax[3].set(xlabel='相对参考前景边的像素位置', ylabel='逆深度抬升（对数点）')
    ax[3].set_title('沿窄条法向的深度剖面', loc='left')
    ax[3].grid(color=GRID)
    ax[3].legend(frameon=False, loc='upper right', fontsize=8.5)
    fig.savefig(output/'ladder-detail.png',dpi=165,facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--qa-attempt', type=int, default=1)
    parser.add_argument('--freeze-attempt', type=int, default=2)
    parser.add_argument('--score-attempt', type=int, default=1)
    parser.add_argument('--inference-attempt', type=int, default=1)
    args = parser.parse_args()
    frozen, inferred, score = [stage(task,getattr(args,f'{task}_attempt')) for task in ('freeze','inference','score')]
    qa = OUT/f'DELIVERY_QA-{args.qa_attempt:03}.json'
    record = load(qa)
    assert record['status'] == 'passed'
    assets = [qa]
    for folder in (frozen,inferred,score):
        stamp = folder/'run.json'
        assert digest(stamp) == record['sha256'][relative(stamp)]
        assets.extend(bound_run(folder))
    font = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(), 'font.size': 10.2,
                         'text.color': INK, 'axes.labelcolor': INK, 'axes.titlecolor': INK, 'axes.titleweight': 'bold',
                         'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#aab6bb', 'xtick.color': INK, 'ytick.color': INK})
    output = stage('figure',args.attempt)
    with experiment(output,[Path(__file__)],assets,dict(matplotlib=matplotlib.__version__)):
        summary = load(score/'summary.json')
        case = next(row for row in csv_rows(score/'per_site.csv') if row['domain']=='stereo' and row['kind']=='rod'
                    and row['stable_alt3']=='True')
        rows = [row for row in csv_rows(score/'profiles.csv') if row['scene']==case['scene'] and row['site']==case['site']]
        fig, axs = plt.subplots(1,3,figsize=(14.25,4.45),width_ratios=(1.,1.03,1.08),layout='constrained')
        evidence_panel(axs[0],summary['groups'])
        ladder_panel(axs[1],rows)
        budget_panel(axs[2],summary['groups'],summary['timing_ms'])
        fig.savefig(output/'phase-evidence.png',dpi=165,facecolor='white')
        plt.close(fig)
        render_detail(output,frozen,inferred,case['scene'],int(case['site']))


if __name__ == '__main__':
    main()
