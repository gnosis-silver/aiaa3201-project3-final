"""Replay the delivered blur and illustrate three card placements on one saved click."""
import argparse
from collections import defaultdict
from pathlib import Path
import subprocess
import sys

import cv2
import h5py
import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / 'research_round34_20261120'))

from optical_paths import PROJECT, bound, csv_rows, digest, dump, load, running
from card_inputs import DATA, FORMAL, REFERENCE_TIE, cv_tables, intrinsics, prediction_file, source_files
from metric_card import fields_for_scene, get_geometry
from plot import Rectangle, painted, plt, setup

OUT = PROJECT / 'outputs/part3'
CARD = OUT / 'round34-20261120/card-001'
BLUR = OUT / 'continuation-20261112/application-delivery-001'
VIDEO = OUT / 'continuation-20261112/video-innovation-demo-001'
OPERATIONS = {
    'fixed_2m': '固定在 2 米',
    'screen_at_click': '固定屏幕尺寸，随点击',
    'physical_at_click': '固定物理尺寸，随点击',
}


def choose_example():
    groups = defaultdict(dict)
    for row in csv_rows(CARD / 'scores.csv'):
        groups[int(row['id']), row['click']][row['operation']] = row
    candidates = []
    for modes in groups.values():
        if not all(operation in modes for operation in OPERATIONS):
            continue
        rows = [modes[operation] for operation in OPERATIONS]
        if any(int(row['valid_pixels']) < 600 or int(row['valid_pixels']) < .55*int(row['candidate_pixels'])
               or min(int(row['reference_hidden']), int(row['reference_visible'])) < 20 for row in rows):
            continue
        physical = modes['physical_at_click']
        if abs(float(physical['raw_width_px']) - float(physical['strict_width_px'])) < 3.:
            continue
        gain = min(error_rate(row, 'raw') - error_rate(row, 'strict') for row in (rows[0], physical))
        candidates.append((gain, rows))
    return max(candidates, key=lambda item: item[0])[1]


def error_rate(row, method):
    return 100. * int(row[f'{method}_silhouette_wrong']) / int(row['valid_pixels'])


def replay_blur(destination):
    output = destination / 'blur.png'
    command = [sys.executable, '-B', str(BLUR/'runtime/application_cli.py'),
               '--rgb', 'example/rgb.png', '--depth', 'example/depth.npy',
               '--focus-point', '367', '273', '--sigma', '16', '--output', str(output)]
    subprocess.run(command, cwd=BLUR, check=True, capture_output=True, text=True, encoding='utf-8',
                   errors='replace')
    expected, actual = [cv2.imread(str(path), cv2.IMREAD_COLOR)
                        for path in (BLUR/'example/result.png', output)]
    assert expected is not None and actual is not None and np.array_equal(expected, actual)
    return dict(pixel_max_difference=0, shape=list(actual.shape), output=output.name)


def card_figure(destination, rows):
    cid = int(rows[0]['id'])
    point = int(rows[0]['x']), int(rows[0]['y'])
    _, _, folds, models, _ = cv_tables()
    with h5py.File(DATA, 'r') as archive:
        rgb, raw, strict, reference = fields_for_scene(archive, cid, models[str(folds[cid])]['risk_strict'])
    camera = intrinsics()
    views = [get_geometry(point, row['operation'], camera, raw, strict, reference) for row in rows]
    left = max(0, min(view[1][0] for view in views) - 33)
    top = max(0, min(view[1][1] for view in views) - 26)
    right = min(640, max(view[1][2] for view in views) + 33)
    bottom = min(480, max(view[1][3] for view in views) + 26)
    image = rgb[top:bottom, left:right]

    setup()
    fig, axes = plt.subplots(3, 3, figsize=(10.7, 8.4), layout='constrained')
    fig.suptitle(f'同一个点击位置，三种卡片摆法 · NYUv2 {cid:04d}', fontsize=17, fontweight='bold')
    for row, (poses, bounds, gt_crop, geometry), axes_row in zip(rows, views, axes, strict=True):
        x0, y0, x1, y1 = bounds
        region = np.s_[y0-top:y1-top, x0-left:x1-left]
        eligible = (.001 <= gt_crop) & (gt_crop <= 10.) & (
            np.abs(gt_crop.astype(np.float64)-poses[2][0]) > REFERENCE_TIE)
        for column, (axis, pose, (footprint, _, visible)) in enumerate(zip(axes_row, poses, geometry, strict=True)):
            preview = image.copy()
            preview[region] = painted(preview[region], visible & eligible, pose[-1], x0, y0)
            masked = footprint & ~eligible
            tile = preview[region]
            tile[masked] = np.uint8(.7*tile[masked] + .3*np.array([157, 187, 194]))
            axis.imshow(preview, interpolation='nearest')
            a, b, c, d = pose[-1]
            axis.add_patch(Rectangle((a-left-.5, b-top-.5), c-a, d-b, fill=False, edgecolor='white',
                                     linewidth=.9, linestyle='--'))
            axis.plot(point[0]-left, point[1]-top, marker='+', color='white', markersize=7, markeredgewidth=1.3)
            mode = OPERATIONS[row['operation']]
            titles = [f'{mode}\n原预测，错判 {error_rate(row, "raw"):.1f}%',
                      f'校正后，错判 {error_rate(row, "strict"):.1f}%', '实测深度参考']
            axis.set_title(titles[column], fontsize=10, loc='left')
            axis.set_xlim(-.5, image.shape[1]-.5)
            axis.set_ylim(image.shape[0]-.5, -.5)
            axis.set_axis_off()
    output = destination/'three-placements.png'
    fig.savefig(output, dpi=160)
    plt.close(fig)
    assert cv2.imread(str(output), cv2.IMREAD_COLOR) is not None


def evidence_inputs():
    paths = []
    official = load(FORMAL/'QA.json')
    assert official['status'] == 'passed' and official['sample_count'] == 654 and official['failures'] == 0
    for field, name in [('plan_sha256', 'FROZEN_PLAN.json'), ('result_sha256', 'RESULTS.json')]:
        p = FORMAL/name
        assert digest(p) == official[field]
        paths.append(p)
    paths.append(FORMAL/'QA.json')
    for number, attempt in [(32, 2), (33, 1)]:
        folder = OUT/f'round{number}-20261120'
        receipt = folder/f'DELIVERY_QA-{attempt:03}.json'
        qa = load(receipt)
        assert qa['status'] == 'passed'
        for file, expected in qa['sha256'].items():
            p = PROJECT/file
            assert digest(p) == expected, p
            if p.suffix == '.json':
                paths.append(p)
        paths.append(receipt)
    for name in ['audit-002', 'figure-002']:
        paths.extend(bound(CARD.with_name(name)))
    blur_checks = load(BLUR/'result.json')
    for name, expected in blur_checks['files_sha256'].items():
        p = BLUR/name
        assert digest(p) == expected, p
        paths.append(p)
    paths.append(BLUR/'result.json')
    media = load(VIDEO/'result.json')['videos']
    for layouts in media.values():
        for clip in layouts.values():
            p = PROJECT/clip['path']
            assert digest(p) == clip['sha256'] and clip['fps'] == 24 and clip['decoded_frames'] == 70
            paths.append(p)
    return [*paths, VIDEO/'result.json'], len(media)*2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', required=True, type=int, choices=range(1, 1000), metavar='N')
    args = parser.parse_args()
    rows = choose_example()
    evidence, clips = evidence_inputs()
    sources = [Path(__file__), TOOLS/'research_round34_20261120/metric_card.py',
               TOOLS/'research_round34_20261120/plot.py', TOOLS/'research_round34_20261120/optical_paths.py',
               *source_files()]
    inputs = [DATA, prediction_file(int(rows[0]['id'])), *bound(CARD), *evidence]
    destination = OUT/'post-pre-closeout-20261126'/f'readback-{args.attempt:03}'
    with running(destination, sources, inputs, dict(example=int(rows[0]['id']), click=rows[0]['click'])):
        blur = replay_blur(destination)
        card_figure(destination, rows)
        dump(destination/'verification.json', dict(
            blur=blur, unchanged_video_files_read=clips, official_test_receipt_images=654,
            prior_qa_rounds=[32,33,34], card_example=rows))
    print(f'Verified rounds 32-34 and {clips} video hashes. Built the blur replay and one card comparison.')


if __name__ == '__main__':
    main()
