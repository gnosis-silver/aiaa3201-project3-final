"""Illustrate one verified paired clip with its real expansion center."""
import argparse
from pathlib import Path
import subprocess

import cv2
import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from diagnostic import coordinate_array, good_reference
from measure import normalize_tracks, read_images, variant_images
from run import OUT, VARIANTS, dev_core, doc, fingerprints, rows

TEAL, AMBER, BLUE = '#167C68', '#BB5829', '#2D6C97'


def example_inputs(qa):
    frozen, scored, post = [OUT / qa[name] for name in ('freeze', 'score', 'post')]
    shared_file = post / 'shared_tracks.csv'
    selected, = [r for r in rows(shared_file) if r['method'] == 'background_similarity' and
                 r['subset'] == 'reference_verified_points' and r['scoreable'] == 'True']
    name = selected['clip']
    clip, = [r for r in doc(frozen / 'pose_roster.json') if r['clip'] == name]
    box_file = scored / 'background_regions.json'
    boxes, = [r['boxes'] for r in doc(box_file) if r['clip'] == name]
    source = frozen / 'native_inputs' / clip['sequence']
    rgb, depth, k = read_images(clip, source)
    variants, _ = variant_images(clip, rgb, depth, k, boxes)
    paths = [source / ptr['rgb_file'] for ptr in clip['frames']]
    paths.extend(source / p['file'] for p in clip['depths'])
    track_file = scored / 'tracks.csv'
    points = [r for r in rows(track_file) if r['clip'] == name and r['background_box'] == 'True' and good_reference(r)]
    tracks = [{(r['u0'], r['v0']): r for r in points if r['variant'] == v} for v in VARIANTS[:3]]
    common = sorted(set.intersection(*(set(v) for v in tracks)))
    assert len(common) == int(selected['common_points'])
    xy = coordinate_array([tracks[0][p] for p in common])
    _, _, ratio, _, pose = variants[0]
    compensated = normalize_tracks(xy, k, ratio, pose, 'focal_and_rotation')
    center_file = post / 'motion_center.csv'
    direction, = [r for r in rows(center_file) if r['clip'] == name and r['variant'] == VARIANTS[0]]
    center = np.array([float(direction[key]) for key in ('end_center_u', 'end_center_v')])
    return clip, selected, variants, compensated, k[:2, 2], center, [shared_file, box_file, track_file, center_file, *paths]


def render(clip, selected, variants, tracks, center, expansion, font):
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(),
                         'axes.unicode_minus': False, 'font.size': 10, 'text.color': '#17363D',
                         'axes.labelcolor': '#40585D', 'axes.edgecolor': '#97A7AA'})
    fig = plt.figure(figsize=(11.2, 7.5), layout='constrained')
    grid = fig.add_gridspec(2, 6, height_ratios=(1., 1.1))
    for i, ((_, frames, ratio, _, _), heading) in enumerate(zip(variants, ('实拍前移', '原画面数字变焦', '实拍前移叠加变焦'), strict=True)):
        ax = fig.add_subplot(grid[0, 2*i:2*i + 2])
        ax.imshow(frames[-1])
        suffix = f"轴向 {clip['axial_m'] * 100:.1f} cm" if i == 0 else f'裁切倍率 {ratio[-1]:.3f}×'
        ax.set_title(f'{heading} · {suffix}', loc='left', fontsize=12)
        ax.set_axis_off()
    ax = fig.add_subplot(grid[1, :3])
    ax.imshow(variants[0][1][0], alpha=.70)
    first = tracks[:, 0]
    arrows = tracks[:, -1] - first
    ax.quiver(*first.T, *arrows.T, angles='xy', scale_units='xy', scale=1., width=.005, color='#E4763B', zorder=3)
    ax.scatter(*center, marker='x', color=BLUE, s=90, linewidth=2.6, label='相机主点', zorder=4)
    ax.scatter(*expansion, marker='+', color=TEAL, s=118, linewidth=2.7, label='动捕给出的扩张中心', zorder=4)
    ax.set_xlim(min(-33, expansion[0]-10), 339)
    ax.set_ylim(225, min(-24, expansion[1]-10))
    ax.set_title('去掉旋转后，轨迹从画面外的扩张中心向外发散', loc='left', fontsize=12)
    ax.set_axis_off()
    ax.legend(loc='lower left', framealpha=.92, fontsize=9)

    ax = fig.add_subplot(grid[1, 3:])
    y = np.arange(3)
    values = np.array([float(selected[mode]) for mode in VARIANTS[:3]])
    colors = [TEAL, BLUE, AMBER]
    ax.hlines(y, 1., values, color=colors, linewidth=2)
    ax.scatter(values, y, color=colors, s=48, zorder=3)
    ax.axvline(1.025, linestyle='--', color='#88999D', linewidth=1.2)
    ax.text(1.025, 2.36, '1.025 门限', color='#536B70', ha='center', va='center', fontsize=9)
    ax.set_yticks(y, ['实拍前移', '数字变焦', '前移叠加变焦'])
    ax.set_ylim(2.55, -.48)
    ax.set_xlim(.995, max(values) + .014)
    ax.set_xlabel('补偿焦距与旋转后拟合的放大率')
    ax.set_title(f"三段共用的 {selected['common_points']} 条核对过的背景轨迹", loc='left', fontsize=12)
    for scale, row in zip(values, y, strict=True):
        ax.text(scale + .003, row, f'{scale:.3f}', va='center', color='#17363D', fontsize=10)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    fig.suptitle('实拍前移与数字变焦，同一组背景轨迹的对照', fontsize=17, fontweight='bold')
    return fig


def preview(target, clip, variants, font_path):
    width, height, fps = 1040, 332, 24
    title = ImageFont.truetype(str(font_path), 25)
    body = ImageFont.truetype(str(font_path), 18)
    cmd = ['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}',
           '-r',str(fps),'-i','pipe:0','-an','-c:v','libx264','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(target)]
    labels = ('实拍前移', '固定画面数字变焦', '实拍前移叠加变焦')
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        for i in range(32):
            frame = Image.new('RGB', (width, height), '#F2F6F6')
            draw = ImageDraw.Draw(frame)
            for j, ((_, rgb, factors, _, _), name) in enumerate(zip(variants, labels, strict=True)):
                x = 8 + 344 * j
                draw.text((x, 10), name, font=title, fill='#17363D')
                frame.paste(Image.fromarray(rgb[i]), (x, 50))
                d = clip['axial_path_m'][i] * 100 if j != 1 else 0.
                draw.text((x, 285), f'轴向 {d:.1f} cm    焦距倍率 {factors[i]:.3f}×', font=body, fill='#304E56')
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError('Could not encode the paired preview')
    cap = cv2.VideoCapture(str(target))
    count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            assert frame.shape == (height, width, 3)
            count += 1
    finally:
        cap.release()
    assert count == 32


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font', type=Path, default=Path('C:/Windows/Fonts/msyh.ttc'))
    args = parser.parse_args()
    qa_file = OUT / 'DELIVERY_QA.json'
    qa = doc(qa_file)
    assert qa['status'] == 'passed'
    clip, selected, variants, tracks, center, expansion, inputs = example_inputs(qa)
    fig = render(clip, selected, variants, tracks, center, expansion, args.font)
    result = OUT / f"comparison-{qa['score'].split('-')[-1]}"
    fig.savefig(result.with_suffix('.png'), dpi=165, facecolor='white')
    plt.close(fig)
    preview(result.with_suffix('.mp4'), clip, variants, args.font)
    output = [result.with_suffix(ext) for ext in ('.png', '.mp4')]
    dev_core.dump(result.with_suffix('.json'), dict(clip=clip['clip'], example=selected,
                  sha256=fingerprints([qa_file, *inputs, Path(__file__).resolve(), *output])))
    print(output[0])


if __name__ == '__main__':
    main()
