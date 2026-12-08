"""Show the effects of yaw, measured camera motion, and scale-only alignment."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

from records import OUT, PROJECT, csv_rows, digest, dump, load, stage_folder

INK = '#203744'
BLUE = '#176982'
RUST = '#a55235'
GRAY = '#638077'
GRID = '#dfe7ea'


def synthetic_panel(ax, summary):
    cases = {row['variant']: row for row in summary['synthetic']
             if (row['axis'], row['abs_deg'], row['mode']) == ('yaw', 16, 'auto')}
    labels = ('直接渲染', '单应重采样', '偏心取景')
    order = ('direct', 'warp', 'off_axis')
    for index, key in enumerate(order):
        before, after = (cases[key][field] for field in ('median_pct', 'fitted_pct'))
        ax.plot((after, before), (index, index), color='#8db5c1', lw=2.5)
        ax.scatter(before, index, color=BLUE, s=48, zorder=3)
        ax.scatter(after, index, facecolor='white', edgecolor=BLUE, s=48, linewidth=1.6, zorder=3)
        ax.annotate(f'{before:.2f}', (before, index), xytext=(5, 0), textcoords='offset points', va='center')
    ax.scatter([], [], color=BLUE, s=40, label='原始预测')
    ax.scatter([], [], facecolor='white', edgecolor=BLUE, s=40, label='对齐倍率后')
    ax.set_yticks(range(3), labels)
    ax.set_ylim(2.65, -.44)
    ax.set_xlim(0., 20.)
    ax.set_xlabel('预测间的三维点位差（%）')
    ax.set_title('固定光心 · 合成偏航 ±16°', loc='left')
    ax.grid(axis='x', color=GRID)
    ax.legend(loc='lower right', frameon=False, fontsize=9)


def actual_panel(ax, rows):
    methods = ('rgbd', 'auto', 'given')
    groups = {}
    for row in rows:
        if row['support'] == '2px' and row['scoreable'] == 'True':
            group = groups.setdefault((row['clip'], row['endpoint']), {})
            group[row['mode']] = float(row['median_pct'])
    values = np.array([[row[name] for name in methods] for row in groups.values()])
    assert values.shape == (14, 3)
    for row in values:
        ax.plot(range(3), row, color='#9daeb5', alpha=.58, lw=1, marker='o', markersize=2.9)
    positions = np.median(values, axis=0)
    ax.scatter(range(3), positions, s=54, zorder=4, color=(GRAY, BLUE, RUST))
    for i, value in enumerate(positions):
        ax.annotate(f'{value:.2f}', (i, value), xytext=(8, 0), textcoords='offset points',
                    va='center', color=INK, zorder=6, bbox=dict(facecolor='white', edgecolor='none', pad=1))
    ax.set_xlim(-.22, 2.43)
    ax.set_ylim(0., 24.3)
    ax.set_xticks(range(3), ('实测 RGB-D', '自动内参', '已知内参'))
    ax.set_title('手持转动 · 14 组实拍帧对', loc='left')
    ax.set_ylabel('两帧点位差（%）')
    ax.grid(axis='y', color=GRID)


def digital_panel(ax, summary):
    row = next(row for row in summary if row['mode'] == 'auto')
    fields = ('median_pct', 'fitted_pct', 'aligned_reference_pct')
    labels = ('原预测差', '对齐后预测差', '对齐后参考误差')
    values = [row[name] for name in fields]
    bars = ax.barh(range(3), values, color=(BLUE, '#8db5c1', RUST), height=.49)
    ax.bar_label(bars, labels=[f'{value:.2f}' for value in values], padding=5)
    ax.set_yticks(range(3), labels)
    ax.set_ylim(2.65, -.44)
    ax.set_xlim(0., 18.)
    ax.set_xlabel('三维距离归一化（%）')
    ax.set_title('同一实拍首帧 · 虚拟偏航 ±8°', loc='left')
    ax.grid(axis='x', color=GRID)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--qa-attempt', type=int, default=1)
    parser.add_argument('--score-attempt', type=int, default=1)
    parser.add_argument('--virtual-score-attempt', type=int, default=2)
    args = parser.parse_args()
    score = stage_folder('score', args.score_attempt)
    virtual = stage_folder('virtual-score', args.virtual_score_attempt)
    qa_file = OUT / f'DELIVERY_QA-{args.qa_attempt:03}.json'
    qa = load(qa_file)
    assert qa['status'] == 'passed'
    for folder in (score, virtual):
        run = folder / 'run.json'
        assert qa['sha256'][run.relative_to(PROJECT).as_posix()] == digest(run)
    image = OUT / f'rotation-consistency-{args.attempt:03}.png'
    assert not image.exists() and not image.with_suffix('.json').exists()
    font = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(), 'font.size': 10.5,
                         'text.color': INK, 'axes.labelcolor': INK, 'axes.titlecolor': INK, 'axes.titleweight': 'bold',
                         'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, panels = plt.subplots(1, 3, figsize=(13.9, 3.95), layout='constrained', width_ratios=(1.03, 1., 1.15))
    synthetic = score / 'summary.json'
    real = score / 'capture.csv'
    simulated = virtual / 'summary.json'
    synthetic_panel(panels[0], load(synthetic))
    actual_panel(panels[1], csv_rows(real))
    digital_panel(panels[2], load(simulated))
    fig.savefig(image, dpi=170, facecolor='white')
    plt.close(fig)
    files = (Path(__file__), qa_file, synthetic, real, simulated)
    dump(image.with_suffix('.json'), dict(inputs={p.relative_to(PROJECT).as_posix(): digest(p) for p in files},
                                          png_sha256=digest(image)))


if __name__ == '__main__':
    main()
