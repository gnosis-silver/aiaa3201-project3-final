"""Show the exact RGB pair, tracked groups, and calibrated operating results."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
import numpy as np

from run import OUTPUT, dev_core, doc, fingerprints, rows

TEAL, AMBER, PURPLE = '#33D8C0', '#FFD360', '#614388'


def overlay(ax, image, points, labels, title):
    ax.imshow(image)
    for group, color, label in ((1, TEAL, '放大较慢'), (2, AMBER, '放大较快')):
        picked = labels == group
        ax.scatter(*points[picked].T, s=12, c=color, label=label, edgecolor='#18282A', linewidth=.34)
    ax.set_title(title, loc='left', fontsize=12)
    ax.set_axis_off()


def charts(ax, summary):
    labels = ('纯变焦', '标准前推', '微小层差', '近板弱纹理', '物体独自靠近', '变焦与物体靠近', '变焦与物体斜移')
    rgb = np.array([int(r['push_compatible']) for r in summary])
    focal = np.array([int(r['with_focal_support']) for r in summary])
    y = np.arange(len(labels))
    for counts, offset, color, label in ((rgb, -.16, PURPLE, '仅 RGB，与前推相容'),
                                         (focal, .16, '#187A67', '加入准确焦距后，有前推证据')):
        bars = ax.barh(y + offset, counts, height=.28, color=color, label=label)
        ax.bar_label(bars, padding=3, fontsize=8)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 27)
    ax.set_xlabel('在 24 个留出布局中触发的数量')
    ax.set_title('提供实际焦距变化，能区分两段相同 RGB 的运动', loc='left', fontsize=12)
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.18), ncols=2, frameon=False, fontsize=9)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/msyh.ttc'))
    args = parser.parse_args()
    qa_file = OUTPUT / 'DELIVERY_QA.json'
    qa = doc(qa_file)
    assert qa['status'] == 'passed'
    held = OUTPUT / qa['holdout']
    a, b = [held / 'example' / f'{condition}.npz' for condition in ('push', 'zoom_object')]
    summary_path = held / 'summary.csv'
    track_path = held / 'tracks.csv'
    summary = [r for r in rows(summary_path) if r['method'] == 'automatic']
    points = [r for r in rows(track_path) if (r['layout'], r['condition']) == ('holdout-00', 'push')]
    labels = np.array([int(r['auto_group']) for r in points])
    xy = np.array([[float(r['u31']), float(r['v31'])] for r in points])
    with np.load(a, allow_pickle=False) as camera, np.load(b, allow_pickle=False) as board:
        np.testing.assert_array_equal(camera['rgb'], board['rgb'])
        frame = camera['rgb'][-1]
        titles = (f"相机前推 {camera['camera_z_m'][-1] * 100:.1f} cm，焦距固定",
                  f"相机静止，焦距增 {100 * (board['focal_px'][-1] / board['focal_px'][0] - 1):.1f}%，近板前移 {100 * board['board_z_m'][-1]:.1f} cm")

    font_manager.fontManager.addfont(args.font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=args.font).get_name(),
                         'axes.unicode_minus': False, 'font.size': 10,
                         'text.color': '#1C3439', 'axes.edgecolor': '#9DAEB2', 'axes.labelcolor': '#3B555C'})
    fig = plt.figure(figsize=(11.1, 7.5), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=(1.06, 1))
    for i, title in enumerate(titles):
        ax = fig.add_subplot(grid[0, i])
        overlay(ax, frame, xy, labels, title)
        if i == 0:
            ax.legend(loc='lower right', facecolor='white', framealpha=.90, fontsize=8)
    charts(fig.add_subplot(grid[1, :]), summary)
    fig.suptitle('自动分出的两组轨迹相同，相机的运动却不同', fontsize=17, fontweight='bold')
    target = OUTPUT / f"comparison-{held.name.split('-')[-1]}.png"
    fig.savefig(target, facecolor='white', dpi=160)
    plt.close(fig)
    dev_core.dump(target.with_suffix('.json'), dict(holdout=held.name, layout='holdout-00',
                  sha256=fingerprints([qa_file, a, b, summary_path, track_path, Path(__file__).resolve(), target])))
    print(target)


if __name__ == '__main__':
    main()
