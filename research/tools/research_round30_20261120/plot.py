"""Show the equal-budget surface result, real measurements, and refusal tradeoff."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from workspace import CAPTURE, OUT, PROJECT, checked, csv_rows, digest, experiment, load, stage_folder


INK = '#243945'
BLUE = '#246c81'
RUST = '#aa5039'
GREEN = '#55795e'
GRAY = '#81919a'
GRID = '#dfe7e9'
NAMES = {'freiburg1_desk': 'F1 Desk', 'freiburg1_xyz': 'F1 XYZ',
         'freiburg3_long_office_household': 'F3 Office', 'freiburg3_structure_texture_near': 'F3 Structure'}


def local_panel(ax, result):
    methods = ('raw', 'outside', 'on_surface')
    values = [result['metrics'][method] for method in methods]
    bars = ax.barh(range(3), values, color=(GRAY, RUST, BLUE), height=.50)
    ax.bar_label(bars, labels=[f'{value:.2f}' for value in values], padding=5, fontsize=11, color=INK)
    ax.set_yticks(range(3), ('原始预测', '其他表面取点', '目标表面取点'))
    ax.set(xlim=(0, 56), ylim=(2.56, -.56), xlabel='目标面留出点 AbsRel（%）')
    ax.grid(axis='x', color=GRID)
    ax.set_title(f'合成 · 同样 8 个准确锚点\n{result["surfaces"]} 个表面，逐面更换锚点来源', loc='left')


def capture_panel(ax, capture):
    methods = ('all_scale', 'spread_scale', 'spread_curve')
    colors = (BLUE, GREEN, RUST)
    markers = ('o', 's', 'D')
    for i, (sequence, label) in enumerate(NAMES.items()):
        row = capture['recordings'][sequence]['errors']['all']
        values = [row[f'{key}_absrel0'] for key in methods]
        offsets = np.array([-.105, 0., .105]) + i
        ax.plot(values, offsets, color='#a0adb3', linewidth=1.3)
        for value, y, marker, color in zip(values, offsets, markers, colors, strict=True):
            ax.scatter(value, y, color=color, marker=marker, s=43, zorder=4)
    symbols = [Line2D([], [], color=color, marker=marker, lw=0, label=label)
               for color, marker, label in zip(colors, markers, ('全锚点单倍率', '8 点近远单倍率', '8 点近远两组校正'), strict=True)]
    ax.set_yticks(range(4), NAMES.values())
    ax.set(xlim=(0, 13), ylim=(4.48, -.48), xlabel='首帧留出面 AbsRel（%）')
    ax.grid(axis='x', color=GRID)
    ax.legend(handles=symbols, loc='upper center', bbox_to_anchor=(.5, -.18), frameon=False, fontsize=9)
    ax.set_title(f'TUM · 四段录制\n{capture["view_blocks"]} 个可评帧对', loc='left')


def weak_panel(ax, summary):
    lookup = {(row['motion'], row['baseline_m'], row['method']): row for row in summary}
    labels = ('横移\n2.5 cm', '横移\n5 cm', '前移\n5 cm', '前移\n10 cm')
    modes = (('lateral', .025), ('lateral', .05), ('forward', .05), ('forward', .1))
    positions = np.arange(len(modes))
    for method, shift, color in (('same', -.16, GRAY), ('confirm_then_estimate', .16, BLUE)):
        values = [lookup[(*case, method)]['accepted'] for case in modes]
        bars = ax.bar(positions + shift, values, width=.27, color=color)
        ax.bar_label(bars, labels=[str(n) for n in values], padding=4, fontsize=9, color=INK)
    handles = [Patch(color=GRAY, label='同一观测筛点与估深'), Patch(color=BLUE, label='另一次观测整批确认')]
    ax.set_xticks(positions, labels)
    ax.set(ylim=(0, 165), ylabel='通过校准的试次（满额 144）')
    ax.set_yticks((0, 36, 72, 108, 144))
    ax.grid(axis='y', color=GRID)
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, -.18), frameon=False, fontsize=9)
    ax.set_title('弱视差 · 每轴 1 px 定位噪声\n独立确认后再估深', loc='left')


def reference_examples(target, split, rows):
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.25), layout='constrained')
    for (sequence, name), ax in zip(NAMES.items(), axes, strict=True):
        available = (row for row in rows if row['sequence'] == sequence and row['anchor_count'] == '8')
        row = max(available, key=lambda candidate: int(candidate['test_points']))
        case, plane = row['case'], row['surface']
        with (np.load(CAPTURE / f'{case}.npz', allow_pickle=False) as data,
              np.load(split / f'{case}.npz', allow_pickle=False) as reference):
            rgb = data['rgb'][0]
            anchors = data['xy'][0, list(map(int, row['spread_indices'].split()))]
            region = reference[f'{plane}_region']
        tinted = rgb.copy()
        tinted[region] = .67 * rgb[region] + .33 * np.array([247, 178, 82])
        ax.imshow(tinted)
        ax.contour(region, levels=[.5], colors=['#ffbf68'], linewidths=.8)
        ax.scatter(*anchors.T, c='#53d8fa', s=25, linewidths=.7, edgecolors='#1b3440')
        ax.set_title(f'{name} · {row["test_points"]} 个配对点', loc='left')
        ax.axis('off')
    fig.legend(handles=[Patch(facecolor='#ffbf68', label='留出平面区域'),
                        Line2D([], [], marker='o', color='#53d8fa', markeredgecolor='#1b3440', lw=0,
                               label='近远分散的拟合锚点')],
               loc='outside lower center', ncols=2, frameon=False)
    fig.savefig(target / 'reference-planes.png', dpi=165, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--qa-attempt', type=int, default=1)
    for name in ('split', 'score', 'weak', 'same-surface'):
        parser.add_argument(f'--{name}-attempt', type=int, default=1)
    args = parser.parse_args()
    names = ('split', 'score', 'weak', 'same-surface')
    split, score, weak, local = [stage_folder(name, getattr(args, name.replace('-', '_')+'_attempt')) for name in names]
    qa_path = OUT / f'DELIVERY_QA-{args.qa_attempt:03}.json'
    qa = load(qa_path)
    assert qa['status'] == 'passed'
    rows_path = score / 'capture_scores.csv'
    summaries = (score / 'summary.json', weak / 'summary.json', local / 'summary.json')
    rows = csv_rows(rows_path)
    files = [qa_path, rows_path, *summaries]
    for folder in (split, score, weak, local):
        receipt = folder / 'run.json'
        record = checked(folder)
        assert qa['sha256'][receipt.relative_to(PROJECT).as_posix()] == digest(receipt)
        files.append(receipt)
        if folder == split:
            files.extend(PROJECT / relative for relative in record['output_sha256'] if relative.endswith('.npz'))
    files.extend(CAPTURE.glob('*.npz'))

    font = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(), 'font.size': 10.5,
                         'text.color': INK, 'axes.labelcolor': INK, 'axes.titlecolor': INK, 'axes.titleweight': 'bold',
                         'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#a2aeb3', 'xtick.color': INK, 'ytick.color': INK})
    target = stage_folder('figure', args.attempt)
    with experiment(target, [Path(__file__)], files, {'matplotlib': matplotlib.__version__}):
        score_summary, weak_summary, local_summary = (load(path) for path in summaries)
        capture = next(row for row in score_summary['capture'] if row['anchor_count'] == 8)
        fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6), width_ratios=(.99, 1., 1.05), layout='constrained')
        local_panel(axes[0], local_summary)
        capture_panel(axes[1], capture)
        weak_panel(axes[2], weak_summary)
        fig.savefig(target / 'surface-transfer.png', dpi=165, facecolor='white')
        plt.close(fig)
        reference_examples(target, split, rows)


if __name__ == '__main__':
    main()
