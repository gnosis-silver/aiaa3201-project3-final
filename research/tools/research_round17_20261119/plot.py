"""Render a verified same-segment example and the held-out alignment effects."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
import numpy as np

from run import OUTPUT, ROOT, dev_core, document, fingerprints, run_path
from correspondences import read_rgb, scene_files
from measure import read_csv


def figure(example, changes):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout='constrained',
                             height_ratios=(1.02, 1))
    pair, points = example['pair'], example['endpoints']
    ref = 100 * float(pair['reference_m'])
    predictions = [100 * float(pair[key]) for key in ('left_pred_m', 'right_pred_m')]
    example_scene = pair['scene']
    scene_assets = scene_files(example_scene)
    green = '#006D65'
    purple = '#5D4894'
    orange = '#A34E25'
    for ax, index, view, pred, column in zip(axes[0], (0, 1), ('左视图', '右视图'), predictions,
                                          ('u_left', 'u_right'), strict=True):
        x = [float(p[column]) for p in points]
        y = [int(p['v']) for p in points]
        rgb = read_rgb(scene_assets[f'im{index}.png'])
        u0, u1 = int(min(x) - 48), int(max(x) + 49)
        v0, v1 = int(min(y) - 61), int(max(y) + 62)
        ax.imshow(rgb[v0:v1, u0:u1], extent=(u0 - .5, u1 - .5, v1 - .5, v0 - .5), interpolation='nearest')
        ax.plot(x, y, color='white', linewidth=4, solid_capstyle='round')
        ax.plot(x, y, color='#50EBDA', linewidth=1.9)
        for label, u, v in zip(('A', 'B'), x, y, strict=True):
            ax.scatter(u, v, color='#50EBDA', edgecolor='#122E2B', s=43, zorder=3)
            ax.annotate(label, (u, v), xytext=(0, -11), textcoords='offset points', ha='center', va='top',
                        fontweight='bold', color='white', bbox=dict(facecolor='#163C39', edgecolor='none', pad=2))
        ax.set_title(f'{view}量得 {pred:.1f} cm', loc='left', fontsize=13)
        ax.set_axis_off()

    left = axes[1, 0]
    values = [ref, *predictions]
    bars = left.barh(['参考均值', '左视图', '右视图'], values, color=[green, purple, purple], height=.54)
    left.invert_yaxis()
    left.bar_label(bars, labels=[f'{x:.1f}' for x in values], padding=5)
    left.set_xlim(0, 1.18 * max(values))
    left.set_xlabel('线段长度（cm）')
    left.set_title(f'左右差 {abs(predictions[0] - predictions[1]):.1f} cm，平均误差 {abs(np.mean(predictions) - ref):.1f} cm',
                   loc='left', fontsize=12)
    left.spines[['top', 'right', 'left']].set_visible(False)
    left.tick_params(axis='y', length=0)

    right = axes[1, 1]
    for row in changes:
        x, y = row['gap_change_pp'], row['error_change_pp']
        right.scatter(x, y, s=28, color=orange if x > 0 else green, zorder=3)
    for scene, name, offset in [('artroom1', 'artroom', (-8, 5)), ('skiboots1', 'skiboots', (-6, -12)),
                                ('bandsaw1', 'bandsaw', (5, 5)), ('curule1', 'curule', (3, -15))]:
        row = next(r for r in changes if r['scene'] == scene)
        right.annotate(name, (row['gap_change_pp'], row['error_change_pp']), xytext=offset,
                       textcoords='offset points', fontsize=8)
    right.axhline(0, color='#C8CDCD', linewidth=1)
    right.axvline(0, color='#C8CDCD', linewidth=1)
    right.margins(x=.15, y=.18)
    right.set_xlabel('左右差变化（百分点）')
    right.set_ylabel('平均读数误差变化（百分点）')
    right.set_title('用一条线段对齐后，其余线段的变化', loc='left', fontsize=12)
    right.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'{example_scene} 实拍线段与 {len(changes)} 个场景的尺度对齐对照', fontsize=16, fontweight='bold')
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score-attempt', type=int, default=1)
    parser.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/msyh.ttc'))
    args = parser.parse_args()
    scored = run_path('score', args.score_attempt)
    qa_path = OUTPUT / 'DELIVERY_QA.json'
    qa = document(qa_path)
    assert qa['status'] == 'passed' and qa['stages'][-1] == scored.name
    statistics_path = scored / 'per_scene.csv'
    key = statistics_path.relative_to(ROOT).as_posix()
    assert dev_core.legacy.sha(statistics_path) == qa['receipt_and_output_sha256'][key]
    scene_rows = {(r['scene'], r['mode']): r for r in read_csv(statistics_path) if r['group'] == 'all'}
    changes = []
    for scene in qa['scenes']:
        raw, aligned = (scene_rows[scene, mode] for mode in ('raw', 'aligned'))
        changes.append(dict(scene=scene, **{
            key: float(aligned[field]) - float(raw[field]) for key, field in (
                ('gap_change_pp', 'mean_gap_pct'), ('error_change_pp', 'mean_average_abs_pct'))
        }))
    font_manager.fontManager.addfont(args.font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=args.font).get_name(),
                         'axes.unicode_minus': False, 'font.size': 10, 'text.color': '#152B30',
                         'axes.labelcolor': '#34484D', 'axes.edgecolor': '#9AABAF'})
    example = qa['post_score_close_example']
    fig = figure(example, changes)
    target = OUTPUT / f'comparison-{args.score_attempt:03}.png'
    fig.savefig(target, dpi=160, facecolor='white')
    plt.close(fig)
    assets = scene_files(example['pair']['scene'])
    images = [assets['im0.png'], assets['im1.png']]
    dev_core.dump(target.with_suffix('.json'), dict(
        scored=scored.name, example=example['pair'], scene_alignment_changes=changes,
        sha256=fingerprints([qa_path, statistics_path, Path(__file__).resolve(), *images, target]),
    ))
    print(target)


if __name__ == '__main__':
    main()
