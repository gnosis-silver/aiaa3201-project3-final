"""Plot held-out metric depth and agreement from the verified experiment."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, ScalarFormatter
import numpy as np

from records import OUT, PROJECT, csv_rows, digest, load, running, stage_folder, verify_hashes


INK = '#253843'
RAW = '#276781'
ALIGN = '#768a98'
TRI = '#a84c33'
REFERENCE = '#50745b'
GRID = '#e2e8eb'
METHODS = ('raw', 'pred_alignment', 'triangulated', 'oracle_same')


def synthetic_case(rows, baseline, noise):
    return {row['method']: row for row in rows if (
        row['motion'], row['baseline_m'], row['noise_px'], row['gate_px']
    ) == ('lateral', baseline, noise, 4.)}


def compare_bars(ax, labels, before, after, xmax, xlabel):
    positions = np.arange(len(labels))
    for offset, values, color in ((-.16, before, RAW), (.16, after, TRI)):
        bars = ax.barh(positions + offset, values, height=.26, color=color)
        ax.bar_label(bars, fmt='%.2f', padding=5, fontsize=10, color=INK)
    ax.set(xlim=(0., xmax), ylim=(1.52, -.52), xlabel=xlabel)
    ax.set_yticks(positions, labels)
    ax.grid(axis='x', color=GRID)


def capture_panel(ax, rows, summary):
    pairs = defaultdict(dict)
    for row in rows:
        if float(row['gate_px']) == 4. and row['scoreable'] == 'True':
            pairs[row['clip'], row['endpoint']][row['method']] = float(row['absrel1'])
    values = np.array([[pair[name] for name in METHODS] for pair in pairs.values()
                       if 'triangulated' in pair])
    medians = np.median(values, axis=0)
    assert values.shape == (summary['pairs'], len(METHODS))
    np.testing.assert_allclose(medians, [summary['measurements'][method]['absrel1'] for method in METHODS])

    x = np.arange(len(METHODS))
    for pair in values:
        ax.plot(x, pair, color='#a0aeb5', lw=.85, alpha=.62, marker='o', markersize=2.5)
    colors = (RAW, ALIGN, TRI, REFERENCE)
    ax.scatter(x, medians, c=colors, edgecolors='white', linewidths=.7, s=58, zorder=4)
    for position, value, color in zip(x, medians, colors, strict=True):
        ax.annotate(f'{value:.2f}', (position, value), xytext=(8, 1), textcoords='offset points',
                    va='center', color=color, weight='bold', zorder=5,
                    bbox=dict(facecolor='white', edgecolor='none', pad=1.5, alpha=.9))
    minimum, maximum = values.min() / 1.25, values.max() * 1.2
    ax.set(yscale='log', ylim=(minimum, maximum), xlim=(-.22, 3.57), ylabel='第二帧 AbsRel（%，对数刻度）')
    ax.set_yticks([tick for tick in (.2, .5, 1, 2, 5, 10, 20, 50, 100) if minimum <= tick <= maximum])
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks(x, ('原始\n预测', '预测\n对齐', '三角\n测量', '参考\n锚点'))
    ax.grid(axis='y', color=GRID)
    ax.set_title(f'TUM 实拍\n{summary["pairs"]} 个帧对 · 同一批留出点', loc='left')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--qa-attempt', type=int, default=1)
    parser.add_argument('--score-attempt', type=int, default=1)
    parser.add_argument('--gate-check-attempt', type=int, default=1)
    args = parser.parse_args()

    score = stage_folder('score', args.score_attempt)
    gate = stage_folder('gate-check', args.gate_check_attempt)
    qa_file = OUT / f'DELIVERY_QA-{args.qa_attempt:03}.json'
    score_summary, capture = score / 'summary.json', score / 'capture.csv'
    gate_summary = gate / 'summary.json'
    qa = load(qa_file)
    assert qa['status'] == 'passed'
    for folder, paths in ((score, (score_summary, capture)), (gate, (gate_summary,))):
        receipt = folder / 'run.json'
        assert qa['sha256'][receipt.relative_to(PROJECT).as_posix()] == digest(receipt)
        run = load(receipt)
        assert run['status'] == 'completed'
        verify_hashes({p.relative_to(PROJECT).as_posix(): run['output_sha256'][p.relative_to(PROJECT).as_posix()]
                       for p in paths})

    summary = load(score_summary)
    short = synthetic_case(summary['synthetic'], .025, 1.)
    clean = synthetic_case(summary['synthetic'], .20, 0.)['triangulated']
    threshold = next(row for row in load(gate_summary)['conditions'] if (
        row['motion'], row['baseline_m'], row['method']) == ('lateral', .025, 'observed4'))
    real = next(row for row in summary['real'] if (row['gate_px'], row['group']) == (4., 'all'))

    font = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(), 'font.size': 11,
                         'text.color': INK, 'axes.labelcolor': INK, 'axes.titlecolor': INK, 'axes.titleweight': 'bold',
                         'axes.titlesize': 12, 'axes.axisbelow': True, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.edgecolor': '#a2b0b6', 'xtick.color': INK, 'ytick.color': INK})

    target = stage_folder('figure', args.attempt)
    inputs = (qa_file, score / 'run.json', score_summary, capture, gate / 'run.json', gate_summary)
    with running(target, (Path(__file__),), inputs, dict(gate_px=4., matplotlib=matplotlib.__version__)):
        fig, (a, b, c) = plt.subplots(1, 3, figsize=(14.2, 4.25), width_ratios=(1., .96, 1.16),
                                      layout='constrained')
        compare_bars(a, ('跨帧\n点位差', '首帧\nAbsRel'),
                     [short['raw'][metric] for metric in ('cross_pct', 'absrel0')],
                     [short['triangulated'][metric] for metric in ('cross_pct', 'absrel0')], 65., '留出点误差（%）')
        a.set_title(f'2.5 cm 横移\n1 px 噪声 · {threshold["scored"]}/{threshold["total"]} 次过筛', loc='left')

        compare_bars(b, ('最近\n四分位', '最远\n四分位'),
                     [clean[f'{band}_raw_absrel0'] for band in ('near', 'far')],
                     [clean[f'{band}_tri_absrel0'] for band in ('near', 'far')], 86., '首帧 AbsRel（%）')
        b.set_title('20 cm 横移\n无噪声 · 锚点深度准确', loc='left')
        capture_panel(c, csv_rows(capture), real)
        handles = [Line2D([], [], color=color, lw=5, label=label) for color, label in (
            (RAW, '原始预测'), (TRI, '用三角测量定尺度'))]
        fig.legend(handles=handles, loc='outside lower center', ncols=2, frameon=False)
        fig.savefig(target / 'metric-scale.png', dpi=165, facecolor='white')
        plt.close(fig)


if __name__ == '__main__':
    main()
