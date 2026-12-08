"""Numerical thin-lens aperture integration for two fronto-parallel planes."""
import math

import numpy as np

W, H = 128, 72
PITCH = 18.
SUPERSAMPLE = 4
RINGS, ANGLES = 8, 16
NEAR, FAR = 1.5, 3.
FOREGROUND = np.array([.78, .13, .046], dtype=np.float32)
HIDDEN = {'green': (.17, .69, .075), 'violet': (.53, .055, .79)}
WIDTHS = (.70, 1.45, 3.25)
POSITIONS = ((.08, 0.), (.42, .135), (.73, -.215))
FOCUSES = {'near_focus': (0., -5.), 'far_focus': (5., 0.), 'between_focus': (2.5, -2.5)}
RADII = (0., 1.25, 2.50, 3.75, 5., 6.25, 7.50)

# The wave fields are continuous and evaluated directly in the projected central-ray coordinates.
TEXTURES = {
    'woven': ((.112, .239, .335), (
        (.71, .48, .20, (.025, .097, .119)),
        (.29, -.94, 1.5, (.018, .049, .068)),
        (.091, .124, 2., (.021, .039, .031)),
        (1.34, -.42, -.7, (.012, .019, .026)))),
    'tiles': ((.116, .273, .328), (
        (.86, .23, 1.5, (.028, .091, .103)),
        (.47, -.73, -.12, (.016, .054, .057)),
        (.19, .20, 2.8, (.026, .046, .058)),
        (1.27, .92, .91, (.012, .021, .031)))),
}


def cases():
    for w, width in enumerate(WIDTHS):
        for i, (phase, slope) in enumerate(POSITIONS):
            for texture in TEXTURES:
                yield dict(case=f'w{w + 1}-p{i + 1}-{texture}', width_px=width, phase_px=phase, slope=slope, texture=texture)


def lens_samples(rings=RINGS, angles=ANGLES):
    count = np.arange(angles)
    offsets = []
    for ring in range(rings):
        radius = math.sqrt((ring + .5) / rings)
        phase = 2 * np.pi * (count + (ring % 2) / 2) / angles
        offsets.extend(np.column_stack((radius * np.cos(phase), radius * np.sin(phase))))
    return np.array(offsets)


class Scene:
    def __init__(self, spec, subpixel=SUPERSAMPLE, window=(0, 0, W, H)):
        self.spec = spec
        self.subpixel = subpixel
        left, top, right, bottom = window
        self.shape = (bottom - top, right - left)
        x = left + (np.arange(self.shape[1] * subpixel, dtype=np.float32) + .5) / subpixel - .5
        y = top + (np.arange(self.shape[0] * subpixel, dtype=np.float32) + .5) / subpixel - .5
        self.slat_coordinate = x[None, :] - spec['phase_px'] - spec['slope'] * (y[:, None] - (H - 1) / 2)
        self.base, waves = TEXTURES[spec['texture']]
        self.waves = []
        for fx, fy, phase, rgb in waves:
            arg = fx * x[None, :] + fy * y[:, None] + phase
            self.waves.append((fx, fy, np.array(rgb, dtype=np.float32), np.sin(arg), np.cos(arg)))
        self.color_shape = (*self.slat_coordinate.shape, 3)
        self.half = spec['width_px'] / 2

    def offset_from_rod(self, dx, dy):
        return (self.slat_coordinate + (dx - self.spec['slope'] * dy) + PITCH / 2) % PITCH - PITCH / 2

    def occupancy(self, dx, dy):
        return np.abs(self.offset_from_rod(dx, dy)) < self.half

    def background(self, dx, dy, mode='actual'):
        field = np.empty(self.color_shape, dtype=np.float32)
        field[...] = self.base
        if mode == 'nearest_visible':
            delta = self.offset_from_rod(dx, dy)
            hidden = np.abs(delta) < self.half
            outward = np.where(delta >= 0, 1., -1.)
            shift = np.where(hidden, outward * (self.half + .001) - delta, 0.).astype(np.float32)
            dx = dx + shift
        for fx, fy, color, sine, cosine in self.waves:
            phase = fx * dx + fy * dy
            samples = sine * np.cos(phase) + cosine * np.sin(phase)
            field += samples[..., None] * color
        if mode in HIDDEN:
            field[self.occupancy(dx, dy)] = HIDDEN[mode]
        return field

    def sensor(self, values):
        h, w = self.shape
        k = self.subpixel
        return values.reshape(h, k, w, k, *values.shape[2:]).mean(axis=(1, 3), dtype=np.float64)

    def compose(self, alpha, background):
        return alpha[..., None] * FOREGROUND + (1 - alpha[..., None]) * background

    def center_image(self, mode='actual'):
        return self.sensor(self.center_samples(mode))

    def center_samples(self, mode='actual'):
        occupancy = self.occupancy(0., 0.)
        return self.compose(occupancy.astype(np.float32), self.background(0., 0., mode))


def ray_image(scene, s_front, s_back, samples, hidden='actual'):
    """Trace each pupil ray through the nearer opaque sheet before sensor averaging."""
    area = np.zeros(scene.slat_coordinate.shape, dtype=np.float32)
    radiance = np.zeros(scene.color_shape, dtype=np.float32)
    fixed_mask = scene.occupancy(0., 0.) if s_front == 0 else None
    fixed_color = scene.background(0., 0., hidden) if s_back == 0 else None
    for u, v in samples:
        a = fixed_mask if fixed_mask is not None else scene.occupancy(s_front * u, s_front * v)
        b = fixed_color if fixed_color is not None else scene.background(s_back * u, s_back * v, hidden)
        area += a
        radiance += np.where(a[..., None], FOREGROUND, b)
    inverse = 1 / len(samples)
    return scene.sensor(radiance * inverse), scene.sensor(area * inverse)


def precompute_scales(scene, scales, samples):
    alphas, backgrounds, composites = {}, {}, {}
    for scale in scales:
        if scale == 0:
            alphas[scale] = scene.occupancy(0., 0.).astype(np.float32)
            backgrounds[scale] = scene.background(0., 0.)
            composites[scale] = scene.sensor(scene.compose(alphas[scale], backgrounds[scale]))
            continue
        support = np.zeros(scene.slat_coordinate.shape, dtype=np.float32)
        colors = np.zeros(scene.color_shape, dtype=np.float32)
        composite = np.zeros_like(colors)
        for u, v in samples:
            dx, dy = scale * u, scale * v
            visible = scene.occupancy(dx, dy)
            background = scene.background(dx, dy)
            support += visible
            colors += background
            composite += np.where(visible[..., None], FOREGROUND, background)
        alphas[scale] = support / len(samples)
        backgrounds[scale] = colors / len(samples)
        composites[scale] = scene.sensor(composite / len(samples))
    return alphas, backgrounds, composites


def known_depth_and_regions(scene):
    y, x = np.indices((H, W), dtype=float)
    distance = np.abs((x - scene.spec['phase_px'] - scene.spec['slope'] * (y - (H - 1) / 2) + PITCH / 2) % PITCH - PITCH / 2)
    hard_near = distance < scene.half
    alpha = scene.sensor(scene.occupancy(0., 0.))
    valid = (y >= 7) & (y < H - 7) & (x >= 9) & (x < W - 9)
    regions = {
        'mixed': valid & (alpha > 0) & (alpha < 1),
        'edge_band': valid & (distance <= scene.half + 6),
        'background_edge': valid & (alpha == 0) & (distance <= scene.half + 3),
    }
    assert all(mask.any() for mask in regions.values())
    return hard_near, alpha, regions


def srgb(linear):
    return np.where(linear <= .0031308, 12.92 * linear, 1.055 * np.maximum(linear, 0) ** (1 / 2.4) - .055)
