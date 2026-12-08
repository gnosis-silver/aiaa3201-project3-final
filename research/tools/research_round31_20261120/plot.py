"""Plot the paired real measurements and the shared-image counterexample."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from PIL import Image

from paths31 import HERE, OUT, bound_run, digest, experiment, load, relative, stage


INK = '#233846'
BLUE = '#256c83'
RUST = '#a44e35'
GOLD = '#d9aa55'
PALE = '#dae2e5'
GRAY = '#74838a'
GRID = '#e7edef'


def matched_panel(ax, data):
    row = data['groups']['all']['contrasts']['matched_same_vs_matched_parallel']
    cases = sorted(row['by_scene'], key=lambda item: item['baseline_cm'][0])
    for i, values in enumerate(cases):
        p = [values[key][0] for key in ('baseline_cm', 'tested_cm')]
        ax.plot(p, [i, i], color='#a6b5ba', lw=1.5, zorder=2)
        ax.scatter(p, [i, i], color=(RUST, BLUE), s=31, zorder=3)
    handles = [Line2D([], [], color=c, marker='o', lw=0, label=label) for c, label in (
        (RUST, '邻近平行面'), (BLUE, '目标表面'))]
    ax.set_yticks(range(len(cases)), [case['scene'].removesuffix('1') for case in cases], fontsize=9.5)
    maximum = max(max(c['tested_cm'][0], c['baseline_cm'][0]) for c in cases)
    ax.set(xlim=(0., maximum*1.10), ylim=(len(cases)-.4, -.55), xlabel='逐景平均长度误差（cm）')
    ax.grid(axis='x', color=GRID)
    ax.set_title(f'实拍 · 锚点按投影距离配对\n{row["count"]} 条线段，{row["scenes"]} 个场景', loc='left')
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.17), ncols=2, frameon=False)


def shape_panel(ax, data):
    pairs = [data['groups'][kind]['contrasts']['same_vs_equal_depth'] for kind in ('small_axial', 'large_axial')]
    grid = np.arange(len(pairs))
    for shift, name, color, label in ((-.17, 'baseline_cm', GRAY, '假设两端等深'),
                                       (.17, 'tested_cm', BLUE, '保留单目形状')):
        values = [row[name][0] for row in pairs]
        rects = ax.bar(grid+shift, values, width=.29, color=color, label=label)
        ax.bar_label(rects, labels=[f'{value:.2f}' for value in values], padding=4, color=INK)
    ax.set_xticks(grid, ('近等深线段', '轴向分量大的线段'))
    ax.set(ylim=(0., 14.6), ylabel='平均长度误差（cm）')
    ax.grid(axis='y', color=GRID)
    ax.set_title('实拍 · 同一个目标面锚点\n等深公式与单目倍率', loc='left')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.17), ncols=2, frameon=False)


def coverage_panel(ax, data):
    names = ('planar', 'cross')
    stats = [data['groups'][name]['policies']['gated'] for name in names]
    counts = np.array([[row['declined'], row['no_reference'], row['scored']-row['large_error'], row['large_error']]
                       for row in stats])
    portions = 100. * counts / counts.sum(axis=1, keepdims=True)
    palette = (PALE, GOLD, BLUE, RUST)
    categories = ('暂缓', '放行但无参考读数', '可评且误差 ≤5 cm', '可评但误差 >5 cm')
    start = np.zeros(2)
    for column, color in zip(portions.T, palette, strict=True):
        bars = ax.barh([0, 1], column, left=start, height=.47, color=color)
        labels = [f'{value:.1f}%' if value >= 9. else '' for value in column]
        ax.bar_label(bars, labels=labels, label_type='center', color='white' if color in (BLUE, RUST) else INK,
                     fontsize=9.5)
        start += column
    ax.set_yticks(range(2), [f'{label}\n{row["offered"]:,} 条' for label, row in zip(('同平面', '明确跨面'), stats)])
    ax.set(xlim=(0, 100), ylim=(1.65, -.65), xlabel='在该组线段中的占比（%）')
    ax.grid(axis='x', color=GRID)
    ax.set_title('实拍 · RGB 颜色门槛\n覆盖与大误差同时计算', loc='left')
    ax.legend(handles=[Patch(color=color, label=label) for color, label in zip(palette, categories, strict=True)],
              loc='upper center', bbox_to_anchor=(.5, -.17), ncols=2, frameon=False, fontsize=9)


def witness_chart(folder, target):
    row = load(folder / 'summary.json')
    pos = np.asarray(row['endpoint_and_anchor_uv'])
    rgb = np.array(Image.open(folder/'shared-rgb.png').convert('RGB'))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.3, 3.8), layout='constrained')
    left.imshow(rgb)
    left.plot(*pos[:2].T, color='white', lw=2)
    left.scatter(*pos[:2].T, color='white', edgecolor=INK, s=54, zorder=5)
    left.scatter(*pos[2], color='#7ce2ff', edgecolor=INK, s=65, zorder=5)
    left.annotate('一次读数 3.20 m', pos[2], xytext=(-12, 22), textcoords='offset points', ha='center',
                  arrowprops=dict(arrowstyle='-', color='#82e9ff'), color=INK,
                  bbox=dict(facecolor='white', edgecolor='none', alpha=.95, pad=4))
    left.set_title('三种几何共用同一个输入', loc='left')
    left.axis('off')
    with np.load(folder / 'geometry.npz', allow_pickle=False) as data:
        for key, name, color in (('flat', '等深面', BLUE), ('tilted', '倾斜面', GRAY), ('split', '两段平行面', RUST)):
            line = data[f'{key}_z'][pos[0, 1]]
            index = np.arange(pos[0, 0], pos[1, 0]+1)
            right.plot(index, line[index], color=color, lw=2.25, label=f'{name} · {row["length_m"][key]:.2f} m')
            right.scatter(pos[:2, 0], line[pos[:2, 0]], color=color, s=23)
    right.axvline(pos[2, 0], lw=1., color='#9eabb0', linestyle='--')
    right.set(xlabel='沿线段的横坐标（px）', ylabel='沿线的真实轴深（m）', ylim=(2.43, 4.37))
    right.set_title('读数相同，真实长度仍然不同', loc='left')
    right.grid(color=GRID)
    right.legend(loc='lower left', ncols=1, fontsize=9, frameon=False)
    fig.savefig(target/'same-image.png', dpi=165, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    for name in ('qa', 'measure', 'ambiguity'):
        parser.add_argument(f'--{name}-attempt', type=int, default=1)
    args = parser.parse_args()
    measure = stage('measure', args.measure_attempt)
    witness = stage('ambiguity', args.ambiguity_attempt)
    qa = OUT / f'DELIVERY_QA-{args.qa_attempt:03}.json'
    outcome = load(qa)
    assert outcome['status'] == 'passed'
    files = [qa, *bound_run(measure), *bound_run(witness)]
    for folder in (measure, witness):
        receipt = folder / 'run.json'
        assert digest(receipt) == outcome['sha256'][relative(receipt)]
    font = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(), 'font.size': 10.5,
                         'text.color': INK, 'axes.labelcolor': INK, 'axes.titlecolor': INK, 'axes.titleweight': 'bold',
                         'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#abb7bc', 'xtick.color': INK, 'ytick.color': INK})
    target = stage('figure', args.attempt)
    with experiment(target, [Path(__file__), HERE/'paths31.py'], files, {'matplotlib': matplotlib.__version__}):
        real = load(measure / 'summary.json')['domains']['stereo']
        fig, graphs = plt.subplots(1, 3, figsize=(14.75, 4.8), width_ratios=(1., .92, 1.17), layout='constrained')
        matched_panel(graphs[0], real)
        shape_panel(graphs[1], real)
        coverage_panel(graphs[2], real)
        fig.savefig(target / 'one-reading.png', dpi=165, facecolor='white')
        plt.close(fig)
        witness_chart(witness, target)


if __name__ == '__main__':
    main()
