"""Plot verified image, coordinate-noise, and model comparisons."""
import argparse
import csv
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from run import OUTPUT, dev_core, doc, fingerprints

BLUE, ORANGE, GREEN = '#245F8E', '#A94A24', '#137361'


def rows(path):
    with path.open(encoding='utf-8', newline='') as file:
        return list(csv.DictReader(file))


def images(axes, directory):
    for ax, page, title in zip(axes, ('zoom', 'push'), ('固定机位变焦', '固定焦距前推'), strict=True):
        clip = directory / f'layout-0-gap-150cm-{page}.npz'
        with np.load(clip, allow_pickle=False) as data:
            ax.imshow(data['rgb'][-1])
            mask = data['regions'][-1]
        for layer, color, label in ((2, '#FFF1A7', '近层'), (1, '#BDFFF2', '远层')):
            v, u = np.nonzero(mask == layer)
            x, y = u.min() - .5, v.min() - .5
            ax.add_patch(Rectangle((x, y), u.max() - u.min() + 1, v.max() - v.min() + 1,
                                   fill=False, edgecolor=color, linewidth=1.7))
            ax.text(x + 4, y + 13, label, fontsize=9, color='#17282D',
                    bbox=dict(facecolor=color, edgecolor='none', pad=2))
        ax.set_title(title, loc='left', fontsize=13)
        ax.set_axis_off()


def noise_chart(ax, simulation):
    selected = [r for r in simulation if float(r['travel_m']) == .6 and float(r['noise_px']) == 1.]
    for hidden, line, color in ((0., '-', GREEN), (.5, '--', BLUE), (.8, ':', ORANGE)):
        subset = [r for r in selected if float(r['hidden_fraction']) == hidden]
        ax.plot([float(r['gap_m']) for r in subset], [float(r['differential_auc']) for r in subset],
                marker='o', markersize=4, color=color, linestyle=line, linewidth=1.8, label=f'近层遮挡 {hidden:.0%}')
    ax.axhline(.5, color='#A9B3B4', linewidth=1)
    ax.set_ylim(.46, 1.025)
    ax.set_xticks([0, .25, .5, 1, 1.5])
    ax.set_xlabel('两层初始间距（m）')
    ax.set_ylabel('区分变焦与前推的 AUC')
    ax.legend(loc='lower right', frameon=False, fontsize=9)
    ax.set_title('前推 0.6 m，坐标噪声 1 px', loc='left', fontsize=12)


def model_chart(ax, model_rows):
    selected = [r for r in model_rows if r['model'] == 'VDA' and float(r['gap_m']) == 1.5 and r['contrast_percent_change']]
    for i, (mode, label, color) in enumerate((('zoom', '变焦', BLUE), ('push', '前推', ORANGE))):
        subset = [r for r in selected if r['mode'] == mode]
        samples = np.array([float(r['contrast_percent_change']) for r in subset])
        offsets = np.linspace(-.11, .11, len(samples))
        ax.scatter(i + offsets, samples, color=color, s=23, label='VDA 各布局' if i == 0 else None, zorder=3)
        ax.hlines(np.median(samples), i - .22, i + .22, color=color, linewidth=2)
        true = 100 * np.expm1(float(subset[0]['true_log_ratio']))
        ax.scatter(i, true, marker='D', s=43, color=GREEN, label='几何参考' if i == 0 else None, zorder=4)
    ax.axhline(0, color='#A9B3B4', linewidth=1)
    ax.set_xticks([0, 1], ['变焦', '前推'])
    ax.set_xlim(-.4, 1.4)
    ax.set_ylim(-108, 68)
    ax.set_ylabel('近远反差从起点到终点的变化（%）')
    ax.set_title('层间距 1.5 m 时的 VDA 输出', loc='left', fontsize=12)
    ax.legend(loc='upper left', frameon=False, fontsize=9)


def preview(target, inputs, font_path):
    items = []
    for path in inputs:
        with np.load(path, allow_pickle=False) as source:
            items.append((source['rgb'], source['travel_m'], source['focal_px']))
    width, height, fps = 720, 614, 12
    title, subtitle = [ImageFont.truetype(str(font_path), size) for size in (25, 17)]
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s', f'{width}x{height}', '-r', str(fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
               '-crf', '17', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(target)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for i in range(len(items[0][0])):
            frame = Image.new('RGB', (width, height), '#F5F8F6')
            draw = ImageDraw.Draw(frame)
            for x, label in ((16, '固定机位变焦'), (368, '固定焦距前推')):
                draw.text((x, 11), label, font=title, fill='#183137')
            for (rgb, travel, focal), (x, y, gap) in zip(items, (
                (16, 52, None), (368, 52, None), (16, 346, 1.5), (368, 346, 1.5),
            ), strict=True):
                frame.paste(Image.fromarray(rgb[i]), (x, y))
                z = 4 - travel[i]
                distance = f'单层 {z:.2f} m' if gap is None else f'近层 {z - gap:.2f} m   远层 {z:.2f} m'
                draw.text((x, y + 230), f'{distance}    焦距 {focal[i]:.1f} px', font=subtitle, fill='#254448')
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError('ffmpeg could not encode the comparison preview')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/msyh.ttc'))
    args = parser.parse_args()
    qa_path = OUTPUT / 'DELIVERY_QA.json'
    qa = doc(qa_path)
    assert qa['status'] == 'passed'
    geometry, replay = [OUTPUT / qa[key] for key in ('geometry', 'replay')]
    simulation = geometry / 'simulation.csv'
    endpoints = replay / 'model_endpoints.csv'
    font_manager.fontManager.addfont(args.font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=args.font).get_name(),
                         'axes.unicode_minus': False, 'font.size': 10, 'text.color': '#183137',
                         'axes.labelcolor': '#344D53', 'axes.edgecolor': '#97A7A9'})
    fig, axs = plt.subplots(2, 2, figsize=(10.6, 7.65), layout='constrained', height_ratios=(1.13, 1))
    images(axs[0], geometry / 'clips')
    noise_chart(axs[1, 0], rows(simulation))
    model_chart(axs[1, 1], rows(endpoints))
    for ax in axs[1]:
        ax.spines[['right', 'top']].set_visible(False)
    fig.suptitle('远层放大一样，近层的变化区分变焦与前推', fontsize=17, fontweight='bold')
    target = OUTPUT / f"comparison-{replay.name.split('-')[-1]}.png"
    fig.savefig(target, dpi=160, facecolor='white')
    plt.close(fig)
    inputs = [geometry / 'clips' / f'{case}-{mode}.npz' for case in ('single', 'layout-0-gap-150cm')
              for mode in ('zoom', 'push')]
    movie = target.with_suffix('.mp4')
    preview(movie, inputs, args.font)
    dev_core.dump(target.with_suffix('.json'), dict(geometry=geometry.name, replay=replay.name,
                  sha256=fingerprints([*inputs, qa_path, simulation, endpoints, Path(__file__).resolve(), target, movie])))
    print(target)


if __name__ == '__main__':
    main()
