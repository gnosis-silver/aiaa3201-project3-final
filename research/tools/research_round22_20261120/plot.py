"""Make the two figures for the research note from frozen scores and previews."""
import argparse
from itertools import product

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from run import OUT, HERE, hashes, load_json, save_json
from research_round22_20261120.scenes import optics
from verify import table

BLUE = '#1f5c91'
RED = '#ac492e'
INK = '#152634'
GRID = '#d5dee5'


def style():
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.labelcolor': INK,
                         'axes.titlecolor': INK, 'text.color': INK, 'xtick.color': INK, 'ytick.color': INK,
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
                         'axes.spines.bottom': False, 'axes.titleweight': 'bold', 'axes.axisbelow': True,
                         'legend.frameon': False, 'figure.facecolor': '#fafbfc'})


def photo(ax, image, name):
    ax.imshow(np.clip(optics.srgb(image), 0., 1.), interpolation='nearest')
    ax.set_title(name, loc='left', fontsize=10)
    ax.set_axis_off()


def group_figure(folder, config, summary):
    fig = plt.figure(figsize=(11.4, 6.4), layout='constrained')
    view, charts = fig.subfigures(2, 1, height_ratios=(1.05, 1.35), hspace=.05)
    view.suptitle('High-contrast 1.40 px rod in focus', x=.03, ha='left', fontsize=12, weight='bold')
    axes = view.subplots(1, 4)
    l, t, r, b = config['main_crop']
    window = np.s_[t:b, l:r]
    with np.load(folder / f"{config['preview_cases'][1]}.npz", allow_pickle=False) as data:
        for ax, (title, key) in zip(axes, (('Observed sharp RGB', 'rgb'),
                                          ('Project protected Gaussian', 'stress__near_focus__project_gaussian'),
                                          ('Estimated layers', 'stress__near_focus__rgbd_marked'),
                                          ('Finite-aperture reference', 'near_focus__reference'))):
            photo(ax, data[key][window], title)
    charts.suptitle('Focus between the layers across 36 rod layouts', x=.03, ha='left', fontsize=12, weight='bold')
    methods = ('hard_single', 'rgbd_marked', 'coverage_v0_h0', 'contour_v0_h0', 'contour_v1_h0', 'contour_v1_h1')
    labels = ('Hard\ndepth', 'Estimated\nlayers', 'True\ncoverage', 'True\ncontour', '+ True\nvisible color', '+ True\nhidden color')
    for ax, (region, title) in zip(charts.subplots(1, 2), (('mixed', 'Mixed pixels'), ('background_edge', 'Near-edge background'))):
        selected = {(row['method'], row['noise']): row['mae_pct'] for row in summary['renderer']
                    if not row['plane'] and row['region'] == region and row['focus'] == 'between_focus'}
        extent = max(selected[method, noise] for method, noise in product(methods, ('mild', 'stress')))
        for noise, color, marker in (('mild', BLUE, 'o'), ('stress', RED, 's')):
            y = [selected[method, noise] for method in methods]
            ax.plot(labels, y, color=color, marker=marker, markersize=5, linewidth=1.6, label=f'{noise.title()} depth noise')
        ax.set_title(title, loc='left', fontsize=11)
        ax.set_ylabel('Linear RGB MAE (pp)')
        ax.set_ylim(-extent * .035, extent * 1.17)
        ax.tick_params(axis='x', length=0, labelsize=8)
        ax.grid(axis='y', color=GRID, linewidth=.7)
    charts.axes[-1].legend(loc='upper right', fontsize=8)
    return fig


def pair_figure(folder, config, rows):
    fig = plt.figure(figsize=(11.4, 6.5), layout='constrained')
    view, bottom = fig.subfigures(2, 1, height_ratios=(1, 1.22), hspace=.08)
    view.suptitle('1.45 px rod, identical RGB, depth and point labels', x=.03, ha='left', fontsize=12, weight='bold')
    axes = view.subplots(1, 4)
    l, t, r, b = config['pair_crop']
    view_slice = np.s_[t:b, l:r]
    with np.load(folder / 'hidden_pair.npz', allow_pickle=False) as data:
        frames = (('Observed sharp RGB', 'rgb'), ('One estimate for both', 'stress__between_focus__rgbd_marked'),
                  ('Reference A', 'between_focus__green'), ('Reference B', 'between_focus__violet'))
        for ax, (title, key) in zip(axes, frames):
            photo(ax, data[key][view_slice], title)
        layout = bottom.add_gridspec(1, 3, width_ratios=(1., 1., 1.9))
        peak = .55
        for position, (title, key) in enumerate((('True exposed pupil fraction', 'between_focus__actual_exposure'),
                                                ('Estimated exposure', 'stress__between_focus__exposure'))):
            ax = bottom.add_subplot(layout[0, position])
            vis = ax.imshow(data[key][view_slice], vmin=0., vmax=peak, cmap='viridis', interpolation='nearest')
            ax.set_title(title, fontsize=9, loc='left')
            ax.set_axis_off()
            bar = bottom.colorbar(vis, ax=ax, orientation='horizontal', shrink=.70, pad=.03, ticks=(0., .25, .5))
            bar.ax.tick_params(length=0, labelsize=8)
    ax = bottom.add_subplot(layout[0, 2])
    pair = sorted((float(row['width_px']), float(row['lower_bound_pct']), float(row['pair_error_pct']))
                  for row in rows if row['focus'] == 'between_focus' and row['noise'] == 'stress' and row['region'] == 'mixed')
    x = np.arange(len(pair), dtype=float)
    ax.bar(x - .18, [bound for _, bound, _ in pair], width=.32, color=BLUE, label='Lower bound, one prediction')
    ax.bar(x + .18, [actual for _, _, actual in pair], width=.32, color=RED, label='Estimated layers')
    ax.set_title('Average error across the pair', fontsize=11, loc='left')
    ax.set_ylabel('Mixed-pixel MAE (pp)')
    ax.set_xticks(x, [f'{width:g} px' for width, _, _ in pair])
    ax.tick_params(length=0)
    ax.set_ylim(0, max(a for _, _, a in pair) * 1.25)
    ax.grid(axis='y', color=GRID, linewidth=.7)
    ax.legend(loc='upper left', fontsize=8)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', required=True, type=int)
    args = parser.parse_args()
    folder = OUT / f'layers-{args.attempt:03}'
    assert load_json(folder / 'run.json')['status'] == 'completed'
    config = load_json(folder / 'roster.json')
    style()
    figures = ((group_figure(folder, config, load_json(folder / 'summary.json')), 'layer-replacements'),
               (pair_figure(folder, config, table(folder / 'hidden_pairs.csv')), 'hidden-color-exposure'))
    paths = []
    for figure, label in figures:
        path = OUT / f'{label}-{args.attempt:03}.png'
        figure.savefig(path, dpi=175)
        plt.close(figure)
        paths.append(path)
    save_json(OUT / f'figures-{args.attempt:03}.json', dict(run=folder.name,
              inputs=hashes([folder / 'run.json', HERE / 'plot.py']), outputs=hashes(paths)))


if __name__ == '__main__':
    main()
