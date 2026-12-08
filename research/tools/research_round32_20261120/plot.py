"""Plot paired real results and the two-reading geometric counterexample."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from paths32 import OUT, bound, digest, experiment, load, relative, stage


INK = '#223742'
REPEAT = '#778991'
SEPARATE = '#206b83'
RUST = '#a85138'
GRID = '#e5ebee'


def paired_panel(ax, lookup):
    bands = ('near_equal', 'sloped', 'cross')
    labels = ('近等深', '轴向分量较大', '明确跨面')
    positions = np.arange(len(bands))
    for y, method, color, name in ((-.17, 'repeat', REPEAT, '复测原位'), (.17, 'opposite', SEPARATE, '补测另一端')):
        values = [lookup['sigma2', band, method]['mae_cm'] for band in bands]
        bars = ax.barh(positions+y, values, height=.28, color=color, label=name)
        ax.bar_label(bars, labels=[f'{v:.2f}' for v in values], padding=4, color=INK, fontsize=9.5)
    ax.set_yticks(positions, [f'{label}\n{lookup["sigma2", band, "repeat"]["lines"]:,} 条' for label, band in zip(labels, bands)])
    ax.set(xlim=(0., 38.), ylim=(2.55, -.55), xlabel='平均长度误差（cm）')
    ax.grid(axis='x', color=GRID)
    ax.set_title('同样两次读数 · 11 景实拍\n每次读数的模拟标准差 2 cm', loc='left')
    ax.legend(frameon=False, ncols=2, loc='upper center', bbox_to_anchor=(.5, -.19), fontsize=9.5)


def tail_panel(ax, lookup):
    cases = list(zip((0., .5, 2., 5.), ('exact', 'sigma05', 'sigma2', 'sigma5'), strict=True))
    for key, color, marker, label in (('repeat', REPEAT, 'o', '复测原位'), ('opposite', SEPARATE, 'D', '补测另一端')):
        values = [lookup[mode, 'all', key]['over5_pct'] for _, mode in cases]
        axis = [sigma for sigma, _ in cases]
        ax.plot(axis, values, color=color, label=label, marker=marker, lw=2, markersize=5.3)
        for i in (2, 3):
            high = (i == 2 and key == 'repeat') or (i == 3 and key != 'repeat')
            ax.annotate(f'{values[i]:.1f}%', (axis[i], values[i]), xytext=(3, 9 if high else -14),
                        textcoords='offset points', color=color, fontsize=9.5)
    ax.set(xlim=(-.35, 5.68), ylim=(15., 34.2), xlabel='每次读数的标准差（cm）', ylabel='长度误差超过 5 cm 的比例')
    ax.set_xticks([0, .5, 2, 5], ('0', '0.5', '2', '5'))
    ax.set_yticks((15, 20, 25, 30), ('15%', '20%', '25%', '30%'))
    ax.grid(axis='y', color=GRID)
    ax.set_title('读数越噪 · 大误差可能增多\n10,348 条线段，按场景等权', loc='left')


def request_panel(ax, records):
    info = sorted(records, key=lambda r: r['fraction'])
    start, end = info[0]['one_mae_cm'], info[0]['always_second_mae_cm']
    shares = [0, *(100.*row['fraction'] for row in info), 100]
    for name, color, marker, label in (('random_expected_mae_cm', REPEAT, 'o', '同额随机'),
                                       ('ranked_mae_cm', SEPARATE, 'D', '按预测深度差及颜色排序')):
        values = [start, *(row[name] for row in info), end]
        ax.plot(shares, values, marker=marker, lw=2, markersize=5.3, color=color, label=label)
        ax.annotate(f'{values[2]:.2f}', (50, values[2]), xytext=(0, 9 if name.startswith('random') else -17),
                    textcoords='offset points', ha='center', color=color, fontsize=9.5)
    ax.set(xlim=(-5, 105), ylim=(4.85, 7.47), xlabel='有第二次读数的预算（每景占比）', ylabel='平均长度误差（cm）')
    ax.set_xticks(shares, tuple(f'{x:.0f}%' for x in shares))
    ax.grid(axis='y', color=GRID)
    ax.set_title('有限预算 · 哪些线段先补测\n第一、二次都可核对的实拍线段', loc='left')
    ax.legend(frameon=False, loc='upper center', bbox_to_anchor=(.5, -.19), fontsize=9.5, ncols=1)


def witness_figure(witness, destination):
    doc = load(witness/'summary.json')
    rows = {row['scene']: row for row in doc['cases']}
    first, ends = (np.asarray(doc[name]) for name in ('anchor_xy', 'endpoints'))
    far_index = doc['second_endpoint_index']
    second = ends[far_index]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 3.76), layout='constrained')
    with np.load(witness/'witness.npz', allow_pickle=False) as data:
        left.imshow(data['rgb'])
        left.plot(*ends.T, color='white', lw=1.7)
        left.scatter(*ends.T, color='white', edgecolor=INK, linewidth=1.35, s=65, zorder=5)
        measured = np.stack((first, second))
        left.scatter(*measured.T, color='#81d9f1', edgecolor=INK, linewidth=1.35, s=77, zorder=6)
        for uv, offset, label in ((first, (-55, 23), '第一次 3.20 m'), (second, (19, -29), '第二次 3.20 m')):
            left.annotate(label, uv, xytext=offset, textcoords='offset points', ha='center', color=INK,
                          arrowprops={'arrowstyle': '-', 'color': '#80e3ff'},
                          bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .97, 'pad': 4})
        indices = np.arange(ends[:, 0].min(), ends[:, 0].max()+1)
        assert len(np.unique(ends[:, 1])) == 1
        for name, color, title in (('flat', SEPARATE, '等深面'), ('rotated_plane', RUST, '绕两个测点倾斜的面')):
            z = data[f'{name}_z'][ends[0, 1], indices]
            right.plot(indices, z, color=color, lw=2.25,
                       label=f'{title} · 线段长 {rows[name]["reference_length_m"]:.2f} m')
            right.scatter(indices[[0, -1]], z[[0, -1]], color=color, s=30, zorder=4)
    left.set_title('两种几何共用照片和两次读数', loc='left')
    left.axis('off')
    xmax = ends[:, 0].max()
    right.set(xlim=(ends[:, 0].min()-10, xmax+10), ylim=(3.07, 3.83),
              xlabel='沿待测线段的图像横坐标（px）', ylabel='真实轴深（m）')
    right.set_title('未测端点的深度仍然可以变化', loc='left')
    right.grid(color=GRID)
    right.legend(frameon=False, loc='upper right', fontsize=9.5)
    fig.savefig(destination, facecolor='white', dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--qa-attempt', type=int, default=2)
    parser.add_argument('--score-attempt', type=int, default=1)
    parser.add_argument('--witness-attempt', type=int, default=1)
    args = parser.parse_args()
    score, witness = stage('score', args.score_attempt), stage('witness', args.witness_attempt)
    qa = OUT/f'DELIVERY_QA-{args.qa_attempt:03}.json'
    results = load(qa)
    assert results['status'] == 'passed'
    paths = [qa, *bound(score, ('summary.json',)), *bound(witness)]
    for stage_dir in (score, witness):
        stamp = stage_dir/'run.json'
        assert digest(stamp) == results['sha256'][relative(stamp)]
    font = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(), 'font.size': 10.2,
                         'text.color': INK, 'axes.labelcolor': INK, 'axes.titlecolor': INK, 'axes.titleweight': 'bold',
                         'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#aab6bd', 'xtick.color': INK, 'ytick.color': INK})
    target = stage('figure', args.attempt)
    with experiment(target, [Path(__file__)], paths, dict(matplotlib=matplotlib.__version__)):
        summary = load(score/'summary.json')
        lookup = {(row['scenario'], row['group'], row['method']): row for row in summary['pairing'] if row['domain']=='stereo'}
        records = [row for row in summary['request_budgets'] if row['domain']=='stereo']
        fig, (a, b, c) = plt.subplots(1, 3, figsize=(14.1, 4.55), width_ratios=(1.06, .94, 1.), layout='constrained')
        paired_panel(a, lookup)
        tail_panel(b, lookup)
        request_panel(c, records)
        fig.savefig(target/'measurement-budget.png', dpi=165, facecolor='white')
        plt.close(fig)
        witness_figure(witness, target/'shared-two-readings.png')


if __name__ == '__main__':
    main()
