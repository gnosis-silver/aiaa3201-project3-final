"""Static export of frozen NYU scores; makes no method decisions."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'outputs/part2/part2a_nyu/test-frozen-20261114-001'
r = json.loads((OUT/'RESULTS.json').read_text(encoding='utf-8'))
names = ['baseline', 'curve004', 'joint_common', 'joint_adaptive', 'strict003']
labels = ['Original', 'Curve 004', 'Common 2-coeff.', 'Per-image 2-coeff.', 'Shrunk (primary)']
colors = ['#83919e', '#79a0b5', '#a0b9b3', '#7a91b6', '#1e6d66']
fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout='constrained')
for ax, key, title, lim in zip(axes, ['AbsRel','RMSE','delta1'], ['AbsRel (lower is better)', 'RMSE, metres (lower is better)', r'$\delta_1$ (higher is better)'], [(0,.14),(0,.48),(0,1.05)]):
    vals = [r['summaries'][n][key] for n in names]
    bars = ax.bar(range(5), vals, color=colors, width=.65)
    for bar, value in zip(bars, vals):
        ax.annotate(f'{value:.4f}', (bar.get_x()+bar.get_width()/2, value), xytext=(0,5), textcoords='offset points', ha='center', fontsize=9)
    ax.set_xticks(range(5), labels, rotation=30, ha='right', fontsize=9)
    ax.set_ylim(lim)
    ax.set_title(title, fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    ax.yaxis.grid(True, alpha=.18)
    ax.set_axisbelow(True)
fig.suptitle('NYUv2 formal test: all 654 images, frozen versions, RGB-only / no scale alignment', fontsize=12)
dest = OUT/'figures'
dest.mkdir(exist_ok=True)
fig.savefig(dest/'nyu654_metrics.png', dpi=170)
fig.savefig(dest/'nyu654_metrics.svg')
plt.close(fig)
print(dest/'nyu654_metrics.png')
