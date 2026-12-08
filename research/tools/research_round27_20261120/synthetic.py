"""Test physically distinct center views with matched appearance."""
import argparse
from hashlib import sha256
from itertools import product
import math
from pathlib import Path

import cv2
import numpy as np

from records import HERE, dump, running, stage_folder, write_csv
from junction import detect

SIZE = 128
AA = 4
ANGLES = (0, 18, 38, 61, 89, 125)
CONTRAST = (.25, .50, .85)
SMOOTHING = (.45, 1.1)
LAYOUTS = tuple(product(ANGLES, CONTRAST, SMOOTHING, (-1, 1)))


def arrangement(angle, sign):
    # Measure offsets from the same pixel-center convention used by the detector.
    y, x = np.indices((SIZE * AA, SIZE * AA), dtype=np.float32)
    x = (x + .5) / AA - SIZE / 2.
    y = (y + .5) / AA - SIZE / 2.
    a = math.radians(angle)
    tangent = np.array((math.cos(a), math.sin(a)))
    direction = sign * np.array((-tangent[1], tangent[0]))
    t = x * tangent[0] + y * tangent[1]
    n = x * direction[0] + y * direction[1]
    return n, t + .18 * n, direction


def raster(angle, contrast, smoothing, sign, kind):
    n, t, direction = arrangement(angle, sign)
    uniform = np.broadcast_to(np.float32((.72, .77, .81)), (*n.shape, 3))
    far_a = np.float32((.17, .26, .31))
    far_b = np.float32((.43, .43, .44))
    background = np.where((t >= 0.)[..., None], far_a, far_b)
    if kind == 'straight':
        foreground = uniform
        background = np.broadcast_to((far_a + far_b) / 2., uniform.shape)
    elif kind == 'cross':
        foreground = uniform - .21 * (t >= 0.)[..., None]
    else:
        foreground = uniform
    normal_scene = np.where((n >= 0.)[..., None], background, foreground)
    if kind == 'tee':
        # The equal-depth board carries the projected pattern. The reversed scene
        # puts the textured face in front of the plain sheet, along the same edge.
        paint = normal_scene.copy()
        reversed_scene = np.where((n < 0.)[..., None], foreground, background)
        views = (normal_scene, paint, reversed_scene)
        depth_layers = ((1.5, 3.), (2.2, 2.2), (3., 1.5))
    else:
        views = (normal_scene,)
        depth_layers = ((1.5, 3.),) if kind == 'straight' else ((2.2, 2.2),)
    images = []
    for frame in views:
        sensor = .48 + contrast * (frame - .48)
        filtered = cv2.GaussianBlur(sensor, (0, 0), smoothing * AA)
        down = cv2.resize(filtered, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        images.append(np.rint(255. * down).astype(np.uint8))
    return images, depth_layers, direction


def detect_center(rgb, stem_direction):
    proposals, _ = detect(rgb, max_junctions=None, make_controls=False)
    center = np.array((SIZE / 2. - .5, SIZE / 2. - .5))
    if not proposals:
        return None, 0
    nearest = min(proposals, key=lambda j: np.linalg.norm(j.point - center))
    distance = float(np.linalg.norm(nearest.point - center))
    if distance > 8.:
        return None, 0
    cosine = nearest.nx * stem_direction[0] + nearest.ny * stem_direction[1]
    return distance, (1 if cosine >= .7 else -1 if cosine <= -.7 else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    folder = stage_folder('synthetic', args.attempt)
    configuration = dict(angles=ANGLES, contrast=CONTRAST, smoothing=SMOOTHING, signs=(-1, 1),
                         rendered_size=SIZE, supersampling=AA)
    with running(folder, (Path(__file__), HERE / 'junction.py'), (), configuration):
        rows = []
        example = {}
        for i, (angle, contrast, smoothing, sign) in enumerate(LAYOUTS, 1):
            for shape in ('tee', 'straight', 'cross'):
                frames, depths, expected = raster(angle, contrast, smoothing, sign, shape)
                found, order = detect_center(frames[0], expected)
                variants = ('occluding', 'printed', 'reversed') if shape == 'tee' else (shape,)
                for name, image, z in zip(variants, frames, depths, strict=True):
                    assert np.array_equal(image, frames[0]), (i, name)
                    truth = int(np.sign(z[1] - z[0]))
                    rows.append(dict(layout=i, angle=angle, contrast=contrast, smoothing=smoothing, sign=sign,
                                     shape=shape, variant=name, rgb_sha256=sha256(image.tobytes()).hexdigest(),
                                     bar_side_z=z[0], stem_side_z=z[1], truth=truth, fired=found is not None,
                                     distance=found, direction=order))
                    if i == 22 and shape == 'tee':
                        example[name] = image
                        example[f'{name}_depth'] = np.asarray(z)
        write_csv(folder / 'rendered.csv', rows)
        np.savez_compressed(folder / 'example.npz', **example)
        counts = {}
        for variant in ('occluding', 'printed', 'reversed', 'straight', 'cross'):
            items = [row for row in rows if row['variant'] == variant]
            counts[variant] = dict(n=len(items), fired=sum(row['fired'] for row in items),
                                   correct_order=sum(row['fired'] and row['direction'] != 0
                                                     and row['direction'] == row['truth'] for row in items),
                                   wrong_order=sum(row['fired'] and row['direction'] != 0
                                                   and row['direction'] != row['truth'] for row in items))
        dump(folder / 'summary.json', counts)
    print(counts, flush=True)


if __name__ == '__main__':
    main()
