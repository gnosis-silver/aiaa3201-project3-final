"""Plot the identical-RGB control and the real card placement example."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np

from junction import half_rgb
from records import ASSETS, OUT, PROJECT, csv_rows, digest, dump, load, stage_folder

BAR = '#176f80'
STEM = '#90558c'
CARD = '#a45231'
INK = '#1f303a'


def draw_crop(axis, rgb, row, points):
    x, y = (float(row[key]) for key in ('x', 'y'))
    center = np.array([x, y])
    t = np.array([float(row[key]) for key in ('tx', 'ty')])
    x0, y0 = round(x) - 38, round(y) - 38
    x1, y1 = x0 + 77, y0 + 77
    axis.imshow(rgb[y0:y1, x0:x1], interpolation='antialiased', extent=(x0-.5, x1-.5, y1-.5, y0-.5))
    edge = np.stack((center - 15 * t, center + 15 * t))
    axis.plot(edge[:, 0], edge[:, 1], color='white', linestyle='--', linewidth=1.3)
    samples = (points + .5) / 2. - .5
    for color, group in zip((BAR, STEM), samples, strict=True):
        axis.scatter(group[..., 0], group[..., 1], s=8, color=color, edgecolors='white', linewidths=.25)
    axis.set_axis_off()
    axis.set_title('实拍候选 Octogons · 两侧采样', loc='left', fontsize=10)


def draw_distance(axis, record):
    d0, d1, r0, r1, card = [float(record[key]) for key in ('depth_bar', 'depth_stem', 'ref_bar_m', 'ref_stem_m', 'card_z_m')]
    axis.axvline(card, color=CARD, linestyle='--', linewidth=1.45)
    axis.axvspan(r0, r1, color='#e1f0ee', zorder=0)
    axis.plot((d0, d1), (1, 1), color=INK, linewidth=2)
    axis.plot((r0, r1), (0, 0), color=INK, linewidth=2)
    axis.plot((d0, r0), (1, 0), 'o', color=BAR, label='横杆侧', zorder=4)
    axis.plot((d1, r1), (1, 0), 's', color=STEM, label='竖杆侧', zorder=4)
    axis.text(4.19, 1, f'{d0:.2f} / {d1:.2f}', ha='left', va='center', color=INK)
    axis.text(card, .49, f'卡片 {card:.2f}', ha='center', va='center', color=CARD,
              bbox=dict(facecolor='white', edgecolor='none', pad=2))
    axis.text(r0 - .11, -.18, f'{r0:.2f}', ha='right', color=BAR)
    axis.text(r1 + .15, -.18, f'{r1:.2f}', ha='left', color=STEM)
    axis.set(xlim=(2, 13.4), ylim=(-.29, 1.32), xlabel='沿相机轴向的距离（米）')
    axis.set_yticks((0, 1), ('双视差支持的参考', '单目预测'))
    axis.set_xticks(range(2, 14, 2))
    axis.grid(axis='x', color='#e5eaee', linewidth=.8)
    axis.set_title('相对遮挡可以修正，卡片的米制距离仍偏近', loc='left', fontsize=11)
    axis.legend(loc='upper right', frameon=False, ncol=2, fontsize=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qa-attempt', type=int, default=1)
    for name in ('synthetic', 'score', 'card'):
        parser.add_argument(f'--{name}-attempt', type=int, default=1)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    qa = OUT / f'DELIVERY_QA-{args.qa_attempt:03}.json'
    provenance = load(qa)
    assert provenance['status'] == 'passed'
    synthetic, score, cards = [stage_folder(name, getattr(args, f'{name}_attempt'))
                               for name in ('synthetic', 'score', 'card')]
    for folder in (synthetic, score, cards):
        path = folder / 'run.json'
        assert digest(path) == provenance['sha256'][path.relative_to(PROJECT).as_posix()]
    out = OUT / f'junction-and-distance-{args.attempt:03}.png'
    assert not out.exists() and not out.with_suffix('.json').exists()
    output_cards = cards / 'cards.csv'
    query_scores = score / 'per_query.csv'
    changed = [row for row in csv_rows(output_cards) if row['band'] == '0' and
               row['relative_t_correct'] > row['relative_depth_correct']]
    assert len(changed) == 1
    record = changed[0]
    query = next(row for row in csv_rows(query_scores) if row['id'] == record['id'])
    example = synthetic / 'example.npz'
    samples = cards / f"{record['id']}.npz"
    photo = ASSETS / record['scene'] / 'im0.png'

    font = Path('C:/Windows/Fonts/msyh.ttc')
    fm.fontManager.addfont(font)
    plt.rcParams.update({'font.family': fm.FontProperties(fname=font).get_name(), 'font.size': 10,
                         'text.color': INK, 'axes.labelcolor': INK, 'axes.titlecolor': INK,
                         'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False})
    fig = plt.figure(figsize=(9.6, 6.8), layout='constrained')
    panels = fig.subfigures(2, 1, height_ratios=(1., .93))
    panels[0].suptitle('同一张 RGB 可以来自三种几何', x=.025, ha='left', weight='bold', fontsize=14)
    with np.load(example, allow_pickle=False) as scene:
        for axis, (name, title) in zip(panels[0].subplots(1, 3), (
            ('occluding', '横杆侧在前'), ('printed', '图案印在同一平面'), ('reversed', '竖杆侧在前')
        ), strict=True):
            depths = scene[f'{name}_depth']
            axis.imshow(scene[name], interpolation='nearest')
            axis.set_axis_off()
            axis.set_title(f'{title}\n横杆侧 {depths[0]:.1f} m · 竖杆侧 {depths[1]:.1f} m', fontsize=11)
    crop, distances = panels[1].subplots(1, 2, width_ratios=(.65, 1.3))
    with np.load(samples, allow_pickle=False) as arrays:
        draw_crop(crop, half_rgb(photo), query, arrays['xy'])
    draw_distance(distances, record)
    fig.savefig(out, dpi=172, facecolor='white')
    plt.close(fig)
    files = (qa, example, samples, output_cards, query_scores, photo, Path(__file__))
    dump(out.with_suffix('.json'), dict(case=record['id'],
         inputs={path.relative_to(PROJECT).as_posix(): digest(path) for path in files}, png_sha256=digest(out)))


if __name__ == '__main__':
    main()
