"""Draw the paired comparison and excerpts of the original camera frames."""
import argparse
from pathlib import Path

import h5py
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from optical_paths import HERE, bound, csv_rows, dump, experiment, load, stage
from card_inputs import DATA, cv_tables, development_paths, intrinsics, prediction_file, source_files
from metric_card import fields_for_scene, get_geometry
from qualify import aligned_target, load_rgb

RAW_COLOR = '#637894'
STRICT_COLOR = '#126f60'
INK = '#172832'


def setup():
    font = Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(),
                         'figure.facecolor': 'white', 'text.color': INK, 'axes.labelcolor': INK,
                         'axes.unicode_minus': False, 'savefig.facecolor': 'white'})


def summary_plot(folder, results):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.15), layout='constrained')
    choices = [('physical_at_click', '固定物理尺寸'), ('fixed_2m', '固定在 2 米'),
               ('screen_at_click', '固定屏幕范围，随点击深度')]
    x = np.arange(len(choices))
    for ax in axes:
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.spines['bottom'].set_color('#bac6cb')
        ax.grid(axis='y', alpha=.20, color='#7a8f95')
        ax.set_axisbelow(True)
        ax.tick_params(axis='both', length=0, labelsize=11)
    labels = [label for _, label in choices]
    first, second = axes
    first.set_title('可见卡片像素错判率', loc='left', fontsize=15, fontweight='bold', pad=14)
    first.set_xticks(x, labels)
    for label, name, color, off in [('原预测', 'raw', RAW_COLOR, -.19), ('strict003 校正', 'strict', STRICT_COLOR, .19)]:
        values = [results[op]['silhouette'][name] for op, _ in choices]
        bars = first.bar(x+off, values, width=.34, label=label, color=color)
        first.bar_label(bars, [f'{v:.2f}%' for v in values], padding=4, fontsize=10, color=INK)
    first.set_ylim(0, 25)
    first.set_ylabel('场景等权平均（%）')
    first.legend(loc='upper right', ncol=2, fontsize=10, frameon=False)
    second.set_title('固定在 2 米时的遮挡取舍', loc='left', fontsize=15, fontweight='bold', pad=14)
    second.set_xticks([0, 1], ['漏遮挡', '误遮挡'])
    for name, color, off in [('raw', RAW_COLOR, -.19), ('strict', STRICT_COLOR, .19)]:
        r = results['fixed_2m']
        values = [r[metric][name] for metric in ('miss', 'over')]
        bars = second.bar(np.arange(2)+off, values, width=.34, color=color)
        second.bar_label(bars, [f'{v:.2f}%' for v in values], padding=4, fontsize=10, color=INK)
    second.set_ylim(0, 36)
    second.set_ylabel('场景等权平均（%）')
    fig.savefig(folder / 'card-results.png', dpi=165)
    plt.close(fig)


def choose_examples(rows):
    result = []
    for operation in ['physical_at_click', 'fixed_2m']:
        cases = [row for row in rows if row['operation'] == operation
                 and int(row['valid_pixels']) >= 1500
                 and int(row['valid_pixels']) >= .55 * int(row['candidate_pixels'])
                 and min(int(row['reference_hidden']), int(row['reference_visible'])) >= 20]
        ordered = sorted(cases, key=lambda row: (int(row['strict_silhouette_wrong']) -
                         int(row['raw_silhouette_wrong']))/int(row['valid_pixels']))
        result.extend([ordered[0], ordered[-1]])
    return result


def painted(image, visible, rect, left, top):
    xy = np.ogrid[top:top+image.shape[0], left:left+image.shape[1]]
    cross = ((xy[0]-rect[1]) % 9 == 0) | ((xy[1]-rect[0]) % 11 == 0)
    foreground = np.asarray([251, 173, 54], np.uint8)
    grid = np.asarray([83, 66, 48], np.uint8)
    fill = np.where(cross[..., None], grid, foreground)
    return np.where(visible[..., None], fill, image)


def card_excerpts(folder, examples):
    _, _, folds, models, _ = cv_tables()
    camera = intrinsics()
    fig, axes = plt.subplots(4, 4, figsize=(12.6, 10.3), layout='constrained')
    fig.suptitle('同一落点的可见卡片｜各操作的改善和退步例', fontsize=17, fontweight='bold')
    with h5py.File(DATA, 'r') as handle:
        for index, row in enumerate(examples):
            cid = int(row['id'])
            point = int(row['x']), int(row['y'])
            model = models[str(folds[cid])]['risk_strict']
            rgb, raw, corrected, truth = fields_for_scene(handle, cid, model)
            poses, bounds, ref, geometry = get_geometry(point, row['operation'], camera, raw, corrected, truth)
            left, top, right, bottom = bounds
            x0, x1 = max(0, left-24), min(rgb.shape[1], right+24)
            y0, y1 = max(0, top-20), min(rgb.shape[0], bottom+20)
            tile = rgb[y0:y1, x0:x1]
            region = np.s_[top-y0:bottom-y0, left-x0:right-x0]
            target_area = np.isfinite(ref) & (ref >= .001) & (ref <= 10.) & (abs(ref.astype(np.float64)-poses[2][0]) > .03)
            mode = '固定物理尺寸' if row['operation'] == 'physical_at_click' else '固定在 2 米'
            title = f'{mode} · {cid:04d}'
            row_errors = [100*int(row[f'{name}_silhouette_wrong'])/int(row['valid_pixels'])
                          for name in ('raw', 'strict')]
            labels = [title, f'原预测 · 错判 {row_errors[0]:.1f}%', f'校正后 · 错判 {row_errors[1]:.1f}%', '实测深度参考']
            for column, (axis, label) in enumerate(zip(axes[index], labels, strict=True)):
                axis.set_axis_off()
                axis.set_title(label, fontsize=11, loc='left')
                preview = tile.copy()
                if column:
                    pose = poses[column-1]
                    footprint, _, visible = geometry[column-1]
                    bbox = pose[-1]
                    preview[region] = painted(preview[region], visible & target_area, bbox, left, top)
                    missing = footprint & ~target_area
                    preview[region][missing] = np.uint8(.70*preview[region][missing] + .30*np.array([157, 187, 194]))
                    x, y = bbox[0]-x0-.5, bbox[1]-y0-.5
                    axis.add_patch(Rectangle((x, y), bbox[2]-bbox[0], bbox[3]-bbox[1], fill=False,
                                             edgecolor='white', linewidth=.9, linestyle='--'))
                axis.imshow(preview, interpolation='nearest')
                axis.plot(point[0]-x0, point[1]-y0, marker='+', color='white', markersize=7, markeredgewidth=1.25)
                axis.set_xlim(-.5, preview.shape[1]-.5)
                axis.set_ylim(preview.shape[0]-.5, -.5)
    fig.savefig(folder / 'card-examples.png', dpi=157)
    plt.close(fig)


def optical_excerpts(folder, sharp_folder, reference_folder, qualification):
    cases = {row['id']: row for row in load(qualification / 'parameters.json')}
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.2), layout='constrained')
    fig.suptitle('只用小光圈盲标位置，再核对大光圈实际模糊', fontsize=16, fontweight='bold')
    for row, cid in enumerate((74, 198)):
        case = cases[cid]
        dx, dy = case['offset']
        for col, source in enumerate((sharp_folder, reference_folder)):
            rgb = load_rgb(source / f'{cid}.jpg', case['shape'])
            if col:
                rgb = aligned_target(rgb, dx, dy)
            ax = axes[row, col]
            ax.imshow(rgb)
            ax.set_axis_off()
            for key, name, color in [('click', '点击', '#fff166'), ('far', '强度', '#96eeff'),
                                     ('check', '复核', '#cbb5ff')]:
                x, y, r, b = case['regions'][key]
                ax.add_patch(Rectangle((x, y), r-x, b-y, fill=False, edgecolor=color, linewidth=1.4))
                ax.text(x+2, y-4, name, color=INK, fontsize=8, weight='bold',
                        bbox=dict(facecolor=color, edgecolor='none', pad=1.4))
            aperture = 'f/1.8' if col else 'f/16'
            tag = '通过' if case['qualified'] else '点击处也明显模糊'
            ax.set_title(f'EBB {cid:03d} · {aperture}' + (f' · {tag}' if col else ''), fontsize=11, loc='left')
    fig.savefig(folder / 'aperture-examples.png', dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    for name in ('sharp', 'reference', 'qualify', 'card', 'audit'):
        parser.add_argument(f'--{name}-attempt', type=int, default=1)
    args = parser.parse_args()
    sharp, optical, qualification, card, audit = [
        stage(name, getattr(args, name+'_attempt')) for name in ('sharp', 'reference', 'qualify', 'card', 'audit')]
    cases = choose_examples(csv_rows(card / 'scores.csv'))
    inputs = [DATA, *bound(card), *bound(audit), *bound(qualification), *development_paths(),
              *(prediction_file(int(row['id'])) for row in cases),
              *(folder / f'{cid}.jpg' for folder in (sharp, optical) for cid in (74, 198))]
    out = stage('figure', args.attempt)
    with experiment(out, [Path(__file__), HERE/'qualify.py', HERE/'metric_card.py',
                          HERE/'CARD_PROTOCOL.md', *source_files()], inputs, dict(card_ids=[int(r['id']) for r in cases])):
        setup()
        summary_plot(out, load(card / 'summary.json')['results'])
        card_excerpts(out, cases)
        optical_excerpts(out, sharp, optical, qualification)
        dump(out / 'examples.json', cases)


if __name__ == '__main__':
    main()
