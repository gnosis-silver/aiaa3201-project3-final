"""Render pinhole lateral motion with foreground strips and painted controls."""

import cv2
import numpy as np

from scene import texture


WALL = ((152, 160, 161), (175, 158, 142), (155, 164, 148), (146, 153, 172))
ROD = ((62, 82, 111), (141, 81, 62), (186, 178, 120), (65, 103, 85))


def geometry(index, cfg):
    rng = np.random.default_rng(32011410 + index)
    widths = np.asarray(cfg["rod_widths_px"])
    width = widths[[index % len(widths), (index + 2) % len(widths)]]
    near, far = 2.25 + .14 * (index % 4), 4.65 + .18 * (index % 3)
    rod = (np.arange(4) % 2 == index % 2)
    switch = int(np.flatnonzero(rod)[index // 4 % 2])
    step = cfg["camera_step_m"] * (1 if index % 4 < 2 else -1) * (1. if index < 4 else 1.4)
    travel = (np.arange(cfg["frames"]) - cfg["anchor_slot"]) * step
    return dict(layout=f"layout-{index + 1:02}", appearance=index, travel_m=travel.tolist(), near_m=near, wall_m=far,
                switch=switch, strip_depth_m=np.where(rod, near, far).tolist(),
                strip_width_px=np.repeat(width, 2).tolist(), centers_px=(np.array([60., 120., 216., 274.]) + rng.uniform(-2, 2, 4)).tolist(),
                slopes=np.array([-.12, .08, 0., .14])[(np.arange(4) + index) % 4].tolist(),
                labels=np.where(rod, "rod", "paint").tolist())


def centres(case, y, cfg, paint=False):
    z = np.asarray(case["strip_depth_m"]).copy()
    if paint:
        z[case["switch"]] = case["wall_m"]
    shift = cfg["focal_px"] * np.asarray(case["travel_m"])[:, None] / z
    shape = np.asarray(case["centers_px"])[:, None] + np.asarray(case["slopes"])[:, None] * (y - 112.)
    return shape[None] - shift[..., None]


def background(case, cfg):
    index = case["appearance"]
    h, w = cfg["frame_height"], cfg["frame_width"]
    wall = texture(32011425 + index, WALL[index % 4])
    assert wall.shape[:2] == (h, w)
    wall = cv2.GaussianBlur(wall, (0, 0), .85)
    cv2.rectangle(wall, (15, 12), (155, 59), (112, 108, 99), 3)
    cv2.rectangle(wall, (177, 8), (315, 62), (119, 124, 119), 4)
    cv2.line(wall, (0, 176), (w - 1, 176), (105, 99, 101), 2)
    return wall


def base_frames(case, cfg):
    height, width = cfg["frame_height"], cfg["frame_width"]
    wall = background(case, cfg)
    y, x = np.indices((height, width), dtype=np.float32)
    rows = []
    for travel in case["travel_m"]:
        shift = cfg["focal_px"] * travel
        view = cv2.remap(wall, x + shift / case["wall_m"], y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        # An additional broad foreground panel sits below the scored strips.
        left = int(round(111 - shift / case["near_m"]))
        cv2.rectangle(view, (left, 171), (left+112, 222), ROD[(case["appearance"] + 1) % 4], -1)
        cv2.line(view, (left, 173), (left+112, 173), (190, 172, 136), 3)
        rows.append(view)
    return np.stack(rows)


def render(case, cfg):
    canvas = base_frames(case, cfg)
    height, width = canvas.shape[1:3]
    x = np.arange(width, dtype=float)[None, None]
    y_values = np.arange(height, dtype=float)
    y = y_values[:, None]
    near = centres(case, y_values, cfg)
    flat = centres(case, y_values, cfg, paint=True)
    results = []
    for positions in (near, flat):
        output = canvas.astype(np.float32)
        for i, w in enumerate(case["strip_width_px"]):
            offset = x - positions[:, i, :, None]
            # Analytic fractional coverage of one pixel by each strip.
            alpha = np.clip(np.minimum(offset+.5, w/2) - np.maximum(offset-.5, -w/2), 0., 1.)
            alpha = alpha * ((y >= 43) & (y < 157))
            color = np.array(ROD[(case["appearance"]+i//2) % 4], dtype=np.float32)
            lighting = .9 + .20 * np.exp(-((offset + w*.21) / max(1., w*.36))**2)
            ink = lighting[..., None] * color + 3 * np.sin(y[..., None]*.18+i//2)
            output[:] = output * (1 - alpha[..., None]) + alpha[..., None] * ink
        results.append(np.uint8(np.rint(np.clip(output, 0, 255))))
    real, painted = results
    slot = cfg["anchor_slot"]
    assert np.array_equal(real[slot], painted[slot])
    assert not np.array_equal(real[0], painted[0]) and not np.array_equal(real[-1], painted[-1])
    return real, painted


def profile_coordinates(case, cfg):
    settings = cfg["sections"]
    y = np.arange(settings["start_y"], settings["last_y"] + 1, settings["step"])
    center = centres(case, y, cfg)
    extent = settings["half_profile_px"]
    pixels = np.rint(center).astype(int)[..., None] + np.arange(-extent, extent + 1)
    assert pixels.min() >= 0 and pixels.max() < cfg["frame_width"]
    assert np.min(np.diff(center, axis=1)) > extent + max(case["strip_width_px"]) / 2 + 1
    return y, pixels, pixels - center[..., None]
