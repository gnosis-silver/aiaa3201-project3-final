"""Track paired real images and compare known focal and rotation corrections."""
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'research_round19_20261120'
sys.path.append(str(OLD))
import motion_fit as prior_motion

endpoint_tracks = prior_motion.endpoint_tracks

W, H = 336, 224
CHECKPOINTS = (0, 16, 31)
FOCAL_BIASES = (-.03, -.02, -.01, 0., .01, .02, .03)
PIPELINES = ('raw', 'focal_only', 'focal_and_rotation')
METHODS = ('automatic', 'background_radial', 'background_similarity')
CAMERAS = {
    'freiburg1': ((517.3, 516.5, 318.6, 255.3), (.2624, -.9531, -.0054, .0026, 1.1633)),
    'freiburg3': ((535.4, 539.2, 320.1, 247.6), (0.,) * 5),
}


def camera_for(sequence):
    (fx, fy, cx, cy), distortion = CAMERAS[sequence.split('_')[0]]
    k = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
    sx, sy = W / 640, H / 480
    affine = np.array([[sx, 0., (sx - 1) / 2], [0., sy, (sy - 1) / 2], [0., 0., 1.]])
    fixed = affine @ k
    remap = cv2.initUndistortRectifyMap(k, np.array(distortion), None, fixed, (W, H), cv2.CV_32FC1)
    return fixed, remap


def read_images(clip, directory):
    k, remap = camera_for(clip['sequence'])
    images = []
    for row in clip['frames']:
        bgr = cv2.imread(str(directory / row['rgb_file']), cv2.IMREAD_COLOR)
        assert bgr is not None and bgr.shape == (480, 640, 3)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        images.append(cv2.remap(rgb, *remap, cv2.INTER_LINEAR))
    depth = {}
    for row in clip['depths']:
        source = cv2.imread(str(directory / row['file']), cv2.IMREAD_UNCHANGED)
        assert source is not None and source.shape == (480, 640) and source.dtype == np.uint16
        depth[row['index']] = cv2.remap(source, *remap, cv2.INTER_NEAREST).astype(float) / 5000
    return np.stack(images), depth, k


def background_patches(depth):
    candidates = []
    for y in (8, 47, 86, 125, 164):
        for x in (8, 50, 92, 134, 176, 218, 260):
            crop = depth[y:y + 54, x:x + 66]
            valid = crop[(crop >= .45) & (crop <= 6.)]
            fraction = len(valid) / crop.size
            if fraction < .8:
                continue
            lo, mid, hi = np.quantile(valid, [.1, .5, .9])
            if hi - lo > .14 * mid:
                continue
            cell = (int((x + 33) >= W / 2), min(2, int((y + 27) // (H / 3))))
            candidates.append(dict(x0=x, x1=x + 66, y0=y, y1=y + 54, depth_m=mid, region=list(cell),
                                   valid_fraction=fraction, span_m=hi - lo))
    groups = {}
    for candidate in sorted(candidates, key=lambda r: (-r['depth_m'], r['y0'], r['x0'])):
        groups.setdefault(tuple(candidate['region']), candidate)
    return list(groups.values())


def digital_schedule(clip, depth, boxes):
    fallback = depth[15:-15, 15:-15]
    good = fallback[(fallback >= .45) & (fallback <= 6.)]
    reference = float(np.median([r['depth_m'] for r in boxes])) if boxes else float(np.quantile(good, .60))
    d = np.maximum(clip['axial_path_m'], 0.)
    assert reference > d.max()
    return reference / (reference - d), reference


def zoom_frames(images, ratio, center):
    frames = []
    for rgb, scale in zip(images, ratio, strict=True):
        transform = np.column_stack((np.eye(2) * scale, (1 - scale) * center))
        frames.append(cv2.warpAffine(rgb, transform, (W, H), flags=cv2.INTER_LINEAR))
    return np.stack(frames)


def variant_images(clip, rgb, depth, k, boxes):
    t = np.array([frame['pos_world_m'] for frame in clip['frames']])
    r = np.array([frame['camera_to_world'] for frame in clip['frames']])
    identity = np.ones(len(rgb))
    if clip['kind'] == 'rotation':
        return [('real_rotation', rgb, identity, t, r)], None
    ratio, reference = digital_schedule(clip, depth[0], boxes)
    center = k[:2, 2]
    static = zoom_frames(np.repeat(rgb[:1], len(rgb), axis=0), ratio, center)
    combined = zoom_frames(rgb, ratio, center)
    flat_repeat = np.repeat(t[:1], len(t), axis=0), np.repeat(r[:1], len(r), axis=0)
    return [('real_push', rgb, identity, t, r), ('digital_zoom', static, ratio, *flat_repeat),
            ('real_push_zoom', combined, ratio, t, r)], reference


def background_membership(start, boxes):
    x, y = start.T
    selected = np.zeros(len(start), dtype=bool)
    for box in boxes:
        selected |= (x >= box['x0']) & (x < box['x1']) & (y >= box['y0']) & (y < box['y1'])
    return selected


def projection_error(xy, k, depths, ratios, position, pose, check_visibility=True):
    if not len(xy):
        empty = np.empty(0, dtype=float)
        return empty, empty, empty, np.empty(0, dtype=bool)
    center = k[:2, 2]
    u, v = np.rint(xy[:, 0]).astype(int).T
    initial = depths[0][v, u]
    pts = np.column_stack((xy[:, 0], np.ones(len(xy)))) @ np.linalg.inv(k).T * initial[:, None]
    world = pts @ pose[0].T + position[0]
    final = (world - position[-1]) @ pose[-1]
    inside_depth = (initial >= .45) & (initial <= 6.) & (final[:, 2] > .15)
    px = np.full_like(xy[:, 0], np.nan)
    image_h = final[inside_depth] @ k.T
    px[inside_depth] = image_h[:, :2] / image_h[:, 2, None]
    raw_endpoint = center + ratios[-1] * (px - center)
    err = np.linalg.norm(raw_endpoint - xy[:, -1], axis=1)
    if not check_visibility:
        return initial, err, final[:, 2], inside_depth
    inside = inside_depth & (px[:, 0] >= 0) & (px[:, 0] < W - .5) & (px[:, 1] >= 0) & (px[:, 1] < H - .5)
    a, b = np.rint(px[inside]).astype(int).T
    z = np.full(len(xy), np.nan)
    z[inside] = depths[31][b, a]
    supported = inside & (z > 0) & (np.abs(z - final[:, 2]) <= np.maximum(.06, .04 * final[:, 2]))
    return initial, err, final[:, 2], supported


def normalize_tracks(xy, k, ratios, pose, pipeline):
    center = k[:2, 2]
    times = np.array(CHECKPOINTS)
    normalized = xy.copy()
    if pipeline != 'raw':
        normalized = center + (xy - center) / ratios[times, None]
    if pipeline == 'focal_and_rotation':
        pixels = np.concatenate((normalized, np.ones((*normalized.shape[:2], 1))), axis=2)
        rays = pixels @ np.linalg.inv(k).T
        to_first = pose[0].T @ pose[times]
        rotated = np.einsum('tij,ntj->nti', to_first, rays) @ k.T
        normalized = rotated[:, :, :2] / rotated[:, :, 2:]
    return normalized


def fit_background(xy, selected, center):
    r = xy[:, 0] - center
    chosen = selected & (np.sum(r ** 2, axis=1) >= 28**2)
    if chosen.sum() < 12:
        return None, None, None, chosen
    start, end = xy[chosen, 0], xy[chosen, -1]
    a = r[chosen]
    q = end - center
    radial = float(np.median(np.sum(a * q, axis=1) / np.sum(a ** 2, axis=1)))
    quadrants = (a[:, 0] >= 0).astype(int) * 2 + (a[:, 1] >= 0)
    if len(set(quadrants)) < 2 or min(np.ptp(start, axis=0)) < 25:
        return radial, None, None, chosen
    x, y = start - start.mean(axis=0), end - end.mean(axis=0)
    fit = float(np.sum(x * y) / np.sum(x ** 2))
    error = np.linalg.norm(y - fit * x, axis=1)
    keep = error <= max(1.5, 2.5 * np.median(error))
    if keep.sum() < 12 or len(set(quadrants[keep])) < 2 or min(np.ptp(start[keep], axis=0)) < 25:
        return radial, None, None, chosen
    x, y = [v[keep] - v[keep].mean(axis=0) for v in (start, end)]
    similarity = float(np.sum(x * y) / np.sum(x ** 2))
    residual = float(np.median(np.linalg.norm(y - similarity * x, axis=1)))
    return radial, similarity, residual, chosen


def automatic_fitter(center):
    # Bind the existing centered-coordinate implementation to the calibrated principal point.
    # Advance the actual pixels through LK once, then use the same geometric subroutines as round 19.
    displacement = prior_motion.CENTER - center

    def fit(xy):
        result, metadata = prior_motion.blind_scores(xy + displacement)
        return result['automatic'], metadata

    return fit
