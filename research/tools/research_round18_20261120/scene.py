"""Generate calibrated pinhole sequences and persistent surface regions."""
import hashlib

import cv2
import numpy as np

WIDTH, HEIGHT, FRAMES, HOLD = 336, 224, 32, 6
FOCAL, FAR = 280., 4.
CENTER = np.array([(WIDTH - 1) / 2, (HEIGHT - 1) / 2])
MODES = ('zoom', 'push')
GAPS = (.05, .10, .25, .50, 1.00, 1.50)
APPEARANCES = range(6)
REPLAY_GAPS = (.50, 1.50)
FINAL_PUSH = .60
GRID_Y, GRID_X = np.indices((HEIGHT, WIDTH), dtype=np.float64)


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def displacement(final_push):
    t = np.clip((np.arange(FRAMES) - (HOLD - 1)) / (FRAMES - 2 * HOLD + 1), 0., 1.)
    return final_push * t ** 2 * (3 - 2 * t)


def camera(mode, final_push):
    d = displacement(final_push)
    if mode == 'zoom':
        return FOCAL / (1. - d / FAR), np.zeros_like(d)
    if mode == 'push':
        return np.full_like(d, FOCAL), d
    raise ValueError(mode)


def layout(appearance):
    side = -1 if appearance % 2 == 0 else 1
    near_center = CENTER + [side * (43 + 3 * (appearance % 3)), (-8, 0, 8)[appearance % 3]]
    far_center = CENTER + [-side * 72, 11 - 8 * (appearance % 3)]
    return near_center, far_center


def texture(seed, colors):
    rng = np.random.default_rng(seed)
    small = rng.normal(0, 1, (29, 42)).astype(np.float32)
    coarse = rng.normal(0, 1, (7, 10)).astype(np.float32)
    layers = 11 * cv2.resize(small, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    layers += 10 * cv2.resize(coarse, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    color = np.array(colors, dtype=float)
    bitmap = np.clip(color + layers[..., None], 0, 255).astype(np.uint8)
    for _ in range(200):
        x, y = map(int, rng.integers((0, 0), (WIDTH, HEIGHT)))
        width, height = map(int, rng.integers(2, 9, size=2))
        value = tuple(np.clip(color + rng.uniform(-65, 61) + rng.normal(0, 9, 3), 0, 255).tolist())
        cv2.rectangle(bitmap, (x, y), (x + width, y + height), value, thickness=-1, lineType=cv2.LINE_AA)
    return bitmap


def plane_uv(focal, travel, depth):
    ratio = (depth - travel) / focal * (FOCAL / depth)
    x = CENTER[0] + ratio * (GRID_X - CENTER[0])
    y = CENTER[1] + ratio * (GRID_Y - CENTER[1])
    return x.astype(np.float32), y.astype(np.float32)


def inside(x, y, center, half_width, half_height):
    return (np.abs(x - center[0]) <= half_width) & (np.abs(y - center[1]) <= half_height)


def render(appearance, gap, mode):
    near_center, far_center = layout(appearance)
    bg_colors = ((152, 161, 150), (169, 163, 148), (145, 155, 167))
    fg_colors = ((190, 133, 101), (102, 161, 177), (167, 145, 180))
    background = texture(32012000 + appearance, bg_colors[appearance % 3])
    foreground = texture(32012100 + appearance, fg_colors[appearance % 3]) if gap is not None else None
    f, d = camera(mode, FINAL_PUSH)
    frames, regions = [], []
    for focal, travel in zip(f, d, strict=True):
        xf, yf = plane_uv(focal, travel, FAR)
        image = cv2.remap(background, xf, yf, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        regions_t = np.uint8(inside(xf, yf, far_center, 35, 41))
        if gap is not None:
            xn, yn = plane_uv(focal, travel, FAR - gap)
            board = inside(xn, yn, near_center, 45, 51)
            board_image = cv2.remap(foreground, xn, yn, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            image[board] = board_image[board]
            assert not np.any(board & (regions_t == 1))
            regions_t[inside(xn, yn, near_center, 33, 39)] = 2
        frames.append(image)
        regions.append(regions_t)
    return dict(rgb=np.stack(frames), regions=np.stack(regions), focal_px=f, travel_m=d)


def case_specs():
    yield dict(case='single', appearance=0, gap_m=None, replay=True)
    for appearance in APPEARANCES:
        for gap in GAPS:
            yield dict(case=f'layout-{appearance}-gap-{round(gap * 100):03}cm', appearance=appearance,
                       gap_m=gap, replay=gap in REPLAY_GAPS)
