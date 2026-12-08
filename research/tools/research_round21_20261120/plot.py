"""Render publication-size comparisons from the archived linear-RGB arrays."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
import numpy as np

from optics import srgb
from run import OUT, check_run, dev_core, doc, fingerprints, rows

TEAL, GOLD, PURPLE, STEEL = '#176F6B', '#B7592A', '#65488E', '#3D6D96'
CROP = np.s_[22:48, 40:88]


def sample(ax, img, title):
    ax.imshow(np.clip(srgb(img[CROP]), 0, 1), interpolation='nearest')
    ax.set_title(title, loc='left', fontsize=11.9, pad=7)
    ax.set_axis_off()


def article_figure(folder):
    with np.load(folder / 'main_example.npz', allow_pickle=False) as data:
        data = {k: data[k] for k in data.files}
    fig = plt.figure(figsize=(11.5, 7.2), layout='constrained')
    grid = fig.add_gridspec(3, 4, height_ratios=(1., 1., 1.55))
    for row, (focus, label) in enumerate((('near_focus', '前景对焦'), ('between_focus', '两层之间对焦'))):
        for col, (name, heading) in enumerate((('hard_single_kernel', f'{label}\n按深度选核'),
                                              ('layerwise', '各层模糊后合成'),
                                              ('visibility_with_fill', '逐孔径遮挡与颜色外推'),
                                              ('reference', '有限孔径参考'))):
            sample(fig.add_subplot(grid[row, col]), data[f'{focus}_{name}'], heading)

    stats = {(r['focus'], r['method']): float(r['mean_mae_pct']) for r in rows(folder / 'summary.csv') if r['region'] == 'mixed'}
    methods = ('hard_single_kernel', 'oracle_single_kernel', 'layerwise', 'visibility_with_fill')
    labels = ('按深度选核', '事后选最佳单核', '分层模糊合成', '逐孔径遮挡与外推')
    ax = fig.add_subplot(grid[2, :])
    groups = (('near_focus', '对焦在细杆'), ('far_focus', '对焦在背景'), ('between_focus', '对焦在两层之间'))
    tick = np.arange(len(groups))
    for i, (method, label, color) in enumerate(zip(methods, labels, (GOLD, PURPLE, STEEL, TEAL), strict=True)):
        heights = [stats[focus, method] for focus, _ in groups]
        bars = ax.bar(tick + .18*(i-1.5), heights, width=.17, label=label, color=color)
        ax.bar_label(bars, labels=[f'{v:.2f}' for v in heights], fontsize=9, padding=3)
    ax.set_xticks(tick, [label for _, label in groups])
    ax.set_ylim(0, 5.75)
    ax.set_ylabel('混合像素误差（百分点）', fontsize=10)
    ax.legend(loc='upper right', ncols=4, fontsize=9, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('细栏杆的散焦取决于哪一层颜色进入孔径', fontsize=17, fontweight='bold')
    return fig


def hidden_figure(folder):
    with np.load(folder / 'hidden_example.npz', allow_pickle=False) as data:
        center = data['pinhole']
        a, b = data['between_focus_green'], data['between_focus_violet']
        alpha = data['alpha']
    fig = plt.figure(figsize=(11.2, 6.4), layout='constrained')
    grid = fig.add_gridspec(2, 3, height_ratios=(1., 1.1))
    for i, (img, title) in enumerate(((center, '两场景共用的中心 RGB'), (a, '杆后为绿色时的散焦'), (b, '杆后为紫色时的散焦'))):
        sample(fig.add_subplot(grid[0, i]), img, title)
    ax = fig.add_subplot(grid[1, :2])
    line = 33
    lo, hi = 43, 79
    x = np.arange(lo, hi)
    diff = abs(a[line, lo:hi] - b[line, lo:hi]).mean(axis=-1) * 100
    ax.fill_between(x, 0, diff, color='#BB6E38', alpha=.21)
    ax.plot(x, diff, color=GOLD, linewidth=2, label='两份散焦参考的颜色差')
    for col in x[alpha[line, lo:hi] > 0]:
        ax.axvspan(col - .5, col + .5, color=TEAL, alpha=.13)
    ax.set_xlabel(f'图像第 {line} 行的横向像素坐标')
    ax.set_ylabel('平均线性 RGB 差（百分点）')
    ax.set_title('两份散焦参考的差异集中在杆附近', loc='left', fontsize=12.2)
    ax.spines[['top', 'right']].set_visible(False)

    ax = fig.add_subplot(grid[1, 2])
    scores = [r for r in rows(folder / 'hidden_pairs.csv') if r['focus'] == 'between_focus' and r['region'] == 'mixed']
    values = [float(r['any_method_lower_bound_pct']) for r in scores]
    tags = [f"{float(r['width_px']):.2f} px" for r in scores]
    labels = ax.bar(tags, values, color=TEAL, width=.56)
    ax.bar_label(labels, labels=[f'{v:.2f}' for v in values], padding=3)
    ax.set_ylim(0, max(values)*1.24)
    ax.set_xlabel('细杆宽度')
    ax.set_ylabel('两场景平均误差下界（百分点）')
    ax.set_title('只给中心图与深度时的误差下界', loc='left', fontsize=12.2)
    ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('RGB、可见深度和覆盖率一样，换焦后的颜色仍会不同', fontsize=16.6, fontweight='bold')
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/msyh.ttc'))
    args = parser.parse_args()
    qa = OUT / 'DELIVERY_QA.json'
    metadata = doc(qa)
    assert metadata['status'] == 'passed'
    folder = OUT / metadata['run']
    check_run(folder)
    suffix = folder.name.split('-')[-1]
    project_baseline = OUT / f'project-renderer-{suffix}' / 'result.json'
    extra = doc(project_baseline)
    assert extra['status'] == 'completed' and extra['source_run'] == folder.name
    font_manager.fontManager.addfont(args.font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=args.font).get_name(), 'axes.unicode_minus': False,
                         'font.size': 10, 'text.color': '#15363A', 'axes.labelcolor': '#465E62', 'axes.edgecolor': '#9AACAF'})
    outputs = []
    for name, fig in (('methods', article_figure(folder)), ('hidden-color', hidden_figure(folder))):
        target = OUT / f'{name}-{suffix}.png'
        fig.savefig(target, dpi=165, facecolor='white')
        plt.close(fig)
        outputs.append(target)
    inputs = [folder / f for f in ('main_example.npz', 'hidden_example.npz', 'summary.csv', 'hidden_pairs.csv')]
    dev_core.dump(OUT / f'figures-{suffix}.json', dict(run=folder.name,
                  sha256=fingerprints([qa, project_baseline, *inputs, *outputs, Path(__file__).resolve()])))
    print(*outputs, sep='\n')


if __name__ == '__main__':
    main()
