"""Draw the matched-color comparison and the Stanford focal-plane reversal."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common import OUT, PROJECT, csv_rows, digest, dump, load

INK = '#1b2b36'
BLUE = '#1f6f8b'
ORANGE = '#9e4b2e'
GRID = '#dfe7ea'


def plot_matched_blends(ax, comparison):
    measured = comparison['feather_minus_uniform_improvement']
    seam = comparison['boundary_improvement']['boundary_mae_pp']
    labels = ('Blend boundary gradient', 'Depth edge RGB', 'Entire evaluated area RGB', 'Near background RGB')
    metrics = (seam, measured['edges'], measured['valid'], measured['near_background'])
    ax.axvline(0, color='#677981', linewidth=1)
    for y, result in enumerate(metrics):
        value = result['mean']
        low, high = result['bootstrap_95']
        color = BLUE if y == 0 else INK
        ax.errorbar(value, y, xerr=[[value - low], [high - value]], fmt='o',
                    color=color, capsize=3, markersize=6, linewidth=1.7)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(-.07, .36)
    ax.set_xlabel('MAE reduction with feathering (pp)')
    ax.set_title('50 real aperture pairs\nSame pixels and total RGB change', loc='left')
    ax.grid(axis='y', color=GRID)


def plot_focal_reversal(ax, rows):
    ax.axhline(0, color='#677981', linewidth=1)
    for focus, label, color, marker in (
        ('foreground', 'Plant in focus', BLUE, 'o'),
        ('background', 'Poster in focus', ORANGE, 's'),
    ):
        candidates = sorted((row for row in rows if (row['group'], row['reference'], row['pair'], row['focus'])
                             == ('real', 'full', '48-56', focus)), key=lambda row: float(row['truth_coverage']))
        low, high = candidates
        x = [100. * float(row['truth_coverage']) for row in candidates]
        gain = float(high['mae_pp']) - float(low['mae_pp'])
        ax.plot(x, [0., gain], color=color, marker=marker, markersize=6, label=label, linewidth=1.7)
        ax.annotate(f"{gain:+.3f}", (x[1], gain), xytext=(7, 0), textcoords='offset points',
                    color=color, va='center')
    ax.set_xlim(0., 34.)
    ax.set_xlabel('Required hidden background rays recovered (%)')
    ax.set_ylabel('MAE difference from lower-coverage side (pp)')
    ax.set_title('One Stanford scene\nSame two side photos, two focal planes', loc='left')
    ax.grid(axis='y', color=GRID)
    ax.legend(loc='lower left', frameon=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qa-attempt', type=int, default=2)
    parser.add_argument('--view-attempt', type=int, default=1)
    parser.add_argument('--figure-attempt', type=int, required=True)
    args = parser.parse_args()
    qa_path = OUT / f'DELIVERY_QA-{args.qa_attempt:03}.json'
    view_path = OUT / f'focus-view-{args.view_attempt:03}' / 'views.csv'
    figure_path = OUT / f'blend-and-focus-{args.figure_attempt:03}.png'
    receipt_path = figure_path.with_suffix('.json')
    assert not figure_path.exists() and not receipt_path.exists()
    qa = load(qa_path)
    assert qa['status'] == 'passed'
    view_run = view_path.with_name('run.json')
    assert qa['hash_bound_files'][view_run.relative_to(PROJECT).as_posix()] == digest(view_run)
    assert load(view_run)['output_sha256'][view_path.relative_to(PROJECT).as_posix()] == digest(view_path)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': INK,
                         'axes.labelcolor': INK, 'axes.titlecolor': INK, 'axes.titleweight': 'bold',
                         'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.25), layout='constrained', width_ratios=(1.1, 1.))
    plot_matched_blends(axes[0], qa['matched_color_checks'])
    plot_focal_reversal(axes[1], csv_rows(view_path))
    fig.savefig(figure_path, dpi=170, facecolor='white')
    plt.close(fig)
    dump(receipt_path, dict(inputs={path.relative_to(PROJECT).as_posix(): digest(path)
                                   for path in (qa_path, view_path, Path(__file__))},
                            png_sha256=digest(figure_path)))


if __name__ == '__main__':
    main()
