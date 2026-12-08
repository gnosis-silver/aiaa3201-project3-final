"""Plot the side-view controls, coverage, and defocus changes."""
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run import HERE, OUT, TARGET, hashes, key_for, load_json, save_json
from research_round22_20261120.scenes import optics
from verify import table

INK = '#172c3f'
BLUE = '#25628d'
GOLD = '#aa5b38'
GRAY = '#6d7b85'
PALE = '#d8e1e6'


def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelcolor': INK, 'text.color': INK,
                         'axes.titlecolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.titleweight': 'bold',
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
                         'axes.spines.bottom': False, 'axes.axisbelow': True, 'legend.frameon': False,
                         'figure.facecolor': '#fafbfc'})


def photo(ax, rgb, title):
    ax.imshow(np.clip(optics.srgb(rgb), 0., 1.), interpolation='nearest')
    ax.set_title(title, loc='left', fontsize=10)
    ax.set_axis_off()


def series(summary, focus, region, noise, method, disparities):
    selected = {r['disparity_px']: r['mae_pct'] for r in summary['scores']
                if not r['plane'] and r['noise'] == noise and r['focus'] == focus and r['region'] == region
                and r['method'] == method}
    return [selected[d] for d in disparities]


def ordinary(folder, config, summary):
    fig = plt.figure(figsize=(11.5, 6.6), layout='constrained')
    images, traits = fig.subfigures(2, 1, height_ratios=(1.0, 1.25), hspace=.05)
    images.suptitle('Ordinary texture, 1.40 px rod in focus', x=.03, ha='left', weight='bold', fontsize=12)
    x0, y0, x1, y1 = config['main_crop']
    crop = np.s_[y0:y1, x0:x1]
    with np.load(folder / f"{config['preview_cases'][0]}.npz", allow_pickle=False) as data:
        frames = [('Center RGB', 'rgb'), ('Center-only defocus', key_for('stress', 'near_focus', 'center', 0.)),
                  ('With side-view colors', key_for('stress', 'near_focus', 'side', TARGET)),
                  ('Finite-aperture reference', 'ref__near_focus')]
        for ax, (title, key) in zip(images.subplots(1, 4), frames):
            photo(ax, data[key][crop], title)
    ds = config['disparities']
    ax0, ax1, ax2 = traits.subplots(1, 3)
    rows = [r for r in summary['visibility'] if not r['plane'] and r['focus'] == 'between_focus' and r['region'] == 'mixed']
    ax0.plot(ds, [100*r['geometric_fraction'] for r in rows], '-o', color=BLUE, label='Visible by geometry', markersize=4)
    ax0.plot(ds, [100*r['sampled_fraction'] for r in rows], '--s', color=GOLD, label='Pure-pixel support', markersize=4)
    ax0.set_title('Hidden-ray coverage', loc='left', fontsize=11)
    ax0.set_ylabel('Recovered ray fraction (%)')
    ax0.set_ylim(-3, 110)
    ax0.legend(loc='lower right', fontsize=8)

    for ax, focus, region, title in ((ax1, 'near_focus', 'background_edge', 'Rod in focus, near background'),
                                      (ax2, 'between_focus', 'mixed', 'Between layers, mixed pixels')):
        for mode, color, marker in (('mild', BLUE, 'o'), ('stress', GOLD, 's')):
            name = 'Mild depth noise' if mode == 'mild' else 'Stress depth noise'
            ax.plot(ds, series(summary, focus, region, mode, 'side', ds), color=color, marker=marker,
                    linewidth=1.5, markersize=4, label=name)
            ax.axhline(series(summary, focus, region, mode, 'center', [0.])[0], color=color, alpha=.55, linestyle=':', lw=1)
        ax.set_title(title, loc='left', fontsize=10)
        ax.set_ylabel('Linear RGB MAE (pp)')
    ax2.legend(loc='lower left', fontsize=8)
    for ax in (ax0, ax1, ax2):
        ax.set_xticks(ds)
        ax.set_xlabel('Far-plane disparity (px)')
        ax.grid(axis='y', color=PALE, linewidth=.7)
        ax.tick_params(length=0)
    return fig


def paired(folder, config, rows):
    fig = plt.figure(figsize=(11.5, 6.7), layout='constrained')
    frames, chart = fig.subfigures(2, 1, height_ratios=(1.26, 1.), hspace=.07)
    frames.suptitle('Same center input, two hidden background colors', x=.03, ha='left', weight='bold', fontsize=12)
    l, t, r, b = config['pair_crop']
    window = np.s_[t:b, l:r]
    focus = 'between_focus'
    with np.load(folder / 'pair-1.45.npz', allow_pickle=False) as data:
        axes = frames.subplots(2, 4)
        for j, color in enumerate(('green', 'violet')):
            label = 'A' if j == 0 else 'B'
            prediction = key_for('stress', focus, 'side', TARGET)
            keys = [('Center RGB', 'rgb'), ('Side RGB', f'stress__side__{TARGET:g}__{color}'),
                    ('Side-view prediction', f'{prediction}__{color}'), ('Reference', f'{focus}__{color}')]
            for ax, (title, key) in zip(axes[j], keys):
                photo(ax, data[key][window], f'{label} · {title}')
    ds = config['disparities']
    selected = [r for r in rows if r['noise'] == 'stress' and r['focus'] == focus and r['region'] == 'mixed']
    for ax, width in zip(chart.subplots(1, 3), (.7, 1.45, 3.25)):
        data = {(r['method'], float(r['disparity_px'])): r for r in selected if float(r['width_px']) == width}
        ax.plot(ds, [float(data['side', d]['pair_mae_pct']) for d in ds], '-o', color=BLUE,
                markersize=4, label='Side view')
        ax.plot(ds, [float(data['withheld', d]['pair_mae_pct']) for d in ds], '--s', color=GOLD,
                markersize=4, label='New colors withheld')
        ax.axhline(float(data['center', 0.]['old_bound_pct']), color=GRAY, ls=':', lw=1.5, label='Single-view lower bound')
        ax.set(title=f'{width:g} px rod', xlabel='Far-plane disparity (px)', ylabel='Pair MAE (pp)', ylim=(0., 13.7))
        ax.set_xticks(ds)
        ax.grid(axis='y', color=PALE, linewidth=.7)
        ax.tick_params(length=0)
    chart.axes[0].legend(loc='upper left', fontsize=8)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', required=True, type=int)
    args = parser.parse_args()
    folder = OUT / f'side-view-{args.attempt:03}'
    assert load_json(folder / 'run.json')['status'] == 'completed'
    config, summary = (load_json(folder / p) for p in ('roster.json', 'summary.json'))
    style()
    figures = ((ordinary(folder, config, summary), 'side-view-on-ordinary-textures'),
               (paired(folder, config, table(folder / 'pairs.csv')), 'side-view-hidden-color-pair'))
    paths = []
    for figure, name in figures:
        path = OUT / f'{name}-{args.attempt:03}.png'
        figure.savefig(path, dpi=170)
        plt.close(figure)
        paths.append(path)
    save_json(OUT / f'figures-{args.attempt:03}.json', dict(run=folder.name,
              input_sha256=hashes([folder / 'run.json', HERE / 'plot.py']), output_sha256=hashes(paths)))


if __name__ == '__main__':
    main()
