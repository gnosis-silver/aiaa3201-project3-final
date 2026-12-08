"""Synthetic layouts and the restricted sensor inputs provided to the estimator."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.ndimage import gaussian_filter

from research_round21_20261120 import optics

WIDTH, HEIGHT = 90, 48
FOCUSES = optics.FOCUSES
TEXTURES = {
    'weave': ((.259, .317, .325), (
        (.37, .67, .13, (.039, .077, .057)), (-.87, .43, 1.35, (.036, .049, .062)),
        (.21, -.12, 2.2, (.024, .031, .024)), (.77, .99, .71, (.018, .028, .039)))),
    'blocks': ((.268, .326, .341), (
        (.64, .19, 1.4, (.065, .056, .037)), (-.42, .71, .22, (.043, .045, .079)),
        (.27, -.17, 2.5, (.037, .033, .044)), (.96, .91, -1.5, (.024, .032, .023)))),
    'fine': ((.257, .309, .323), (
        (.97, 1.06, .14, (.045, .071, .048)), (1.48, -.75, 1.7, (.038, .042, .049)),
        (.21, .32, -.2, (.012, .017, .034)), (-1.17, 1.03, 2.1, (.03, .028, .034)))),
}
FRONTS = {'high': (.72, .15, .081), 'low': (.331, .287, .289)}
DEPTH = {
    'mild': dict(gain=.96, shift=(0., 0.), noise=.035, bias=.020, mismatch=0.),
    'stress': dict(gain=.70, shift=(.40, -.25), noise=.095, bias=.080, mismatch=.03),
}


def layouts():
    for wi, contrast, texture, profile in product(range(3), FRONTS, TEXTURES, ('slanted', 'curved')):
        width = (.65, 1.40, 3.30)[wi]
        phase, slope, bend = (.17, .19, 0.) if profile == 'slanted' else (.62, -.11, .87)
        yield dict(case=f'rod-w{wi+1}-{contrast}-{texture}-{profile}', plane=False, width_px=width,
                   contrast=contrast, texture=texture, profile=profile, phase=phase, slope=slope, bend=bend)
    for wi, contrast, texture in product((1, 2), FRONTS, TEXTURES):
        yield dict(case=f'flat-w{wi+1}-{contrast}-{texture}', plane=True, width_px=(1.40, 3.30)[wi-1],
                   contrast=contrast, texture=texture, profile='curved', phase=.62, slope=-.11, bend=.87)


@dataclass(frozen=True)
class Observation:
    rgb: np.ndarray
    depth: np.ndarray
    labels: np.ndarray  # 1 near, -1 far, 0 unmarked


class Grid:
    def __init__(self, width, height, subsample=4, window=None):
        self.width, self.height = width, height
        self.window = window or (0, 0, width, height)
        left, top, right, bottom = self.window
        self.shape = (bottom - top, right - left)
        self.subsample = subsample
        self.x = left + (np.arange(self.shape[1] * subsample, dtype=np.float32) + .5) / subsample - .5
        self.y = top + (np.arange(self.shape[0] * subsample, dtype=np.float32) + .5) / subsample - .5
        self.high_shape = (len(self.y), len(self.x))

    def average(self, value):
        h, w = self.shape
        k = self.subsample
        return value.reshape(h, k, w, k, *value.shape[2:]).mean(axis=(1, 3), dtype=np.float64)

    def index(self, dx, dy):
        x = np.clip(np.floor(self.x + dx + .5).astype(int), 0, self.width - 1)
        y = np.clip(np.floor(self.y + dy + .5).astype(int), 0, self.height - 1)
        return np.ix_(y, x)

    def pixel_centers(self):
        l, t, r, b = self.window
        return np.arange(l, r, dtype=float)[None, :], np.arange(t, b, dtype=float)[:, None]


class Scene:
    """Two projected planes, or the corresponding printed stripe on the far plane."""

    x_margin = 8

    def __init__(self, spec, subsample=4, window=None):
        self.spec = spec
        self.grid = Grid(WIDTH, HEIGHT, subsample, window)
        self.half = spec['width_px'] / 2
        self.plane = spec['plane']
        self.x = self.grid.x[None, :]
        self.y = self.grid.y[:, None]
        base, waves = TEXTURES[spec['texture']]
        self.base = np.float32(base)
        self.waves = []
        for fx, fy, phase, weight in waves:
            arg = fx * self.x + fy * self.y + phase
            self.waves.append((fx, fy, np.float32(weight), np.sin(arg), np.cos(arg)))
        self.front_base = np.float32(FRONTS[spec['contrast']])
        self.profile = self.spec['phase'] + self.spec['slope'] * (self.y - (HEIGHT - 1) / 2)
        phase = .29 * self.y + .10 * self.x
        self.front_gain = np.float32((.038, .024, .027) if spec['contrast'] == 'high' else (.034, .032, .033))
        self.front_sine = np.sin(phase)
        self.front_cosine = np.cos(phase)
        self.empty_mask = np.zeros(self.grid.high_shape, dtype=bool)

    def distance(self, x, y):
        center = self.spec['phase'] + self.spec['slope'] * (y - (HEIGHT - 1) / 2)
        center = center + self.spec['bend'] * np.sin(.20 * y + .4)
        return abs((x - center + optics.PITCH / 2) % optics.PITCH - optics.PITCH / 2)

    def stripe(self, dx, dy):
        center = self.profile + self.spec['slope'] * dy + self.spec['bend'] * np.sin(.20 * (self.y + dy) + .4)
        distance = (self.x + dx - center + optics.PITCH / 2) % optics.PITCH - optics.PITCH / 2
        return abs(distance) < self.half

    def occupancy(self, dx, dy):
        return self.empty_mask if self.plane else self.stripe(dx, dy)

    def foreground(self, dx, dy):
        phase = .29 * dy + .10 * dx
        sine = self.front_sine * np.cos(phase) + self.front_cosine * np.sin(phase)
        return self.front_base + sine[..., None] * self.front_gain

    def background(self, dx, dy, hidden='actual'):
        field = np.empty((*self.grid.high_shape, 3), dtype=np.float32)
        field[...] = self.base
        for fx, fy, weight, sine, cosine in self.waves:
            phase = fx * dx + fy * dy
            field += (sine * np.cos(phase) + cosine * np.sin(phase))[..., None] * weight
        if self.plane:
            stripe = self.stripe(dx, dy)
            field[stripe] = self.foreground(dx, dy)[stripe]
        return field


class ReplayedScene:
    """Use the previous layouts and their layer colors verbatim for the counterexample."""

    x_margin = 9

    def __init__(self, spec, subsample=4, window=None):
        self.grid = Grid(optics.W, optics.H, subsample, window)
        self.model = optics.Scene(spec, subsample, self.grid.window)
        self.spec = spec
        self.half = self.model.half
        self.occupancy = self.model.occupancy
        self.background = self.model.background

    def foreground(self, dx, dy):
        return np.broadcast_to(optics.FOREGROUND, (*self.grid.high_shape, 3))

    def distance(self, x, y):
        coord = x - self.spec['phase_px'] - self.spec['slope'] * (y - (optics.H - 1) / 2)
        return abs((coord + optics.PITCH / 2) % optics.PITCH - optics.PITCH / 2)


def center(scene, hidden='actual'):
    a = scene.occupancy(0., 0.)
    color = np.where(a[..., None], scene.foreground(0., 0.), scene.background(0., 0., hidden))
    return scene.grid.average(color).astype(np.float32), scene.grid.average(a).astype(np.float32)


def label_samples(scene, coverage):
    x, y = scene.grid.pixel_centers()
    distance = scene.distance(x, y)
    interior = (x >= 8) & (x < scene.grid.width - 8) & (y >= 7) & (y < scene.grid.height - 7)
    labels = np.zeros(coverage.shape, dtype=np.int8)
    pools = ((1, 6, (coverage == 1) & interior),
             (-1, 12, (coverage == 0) & (distance >= scene.half + 1.5) & interior))
    for label, count, eligible in pools:
        locations = np.argwhere(eligible)
        if not len(locations):
            continue
        h, w = scene.grid.shape
        targets = product((.26, .69), np.linspace(.15, .85, count // 2))
        remaining = np.ones(len(locations), dtype=bool)
        for row, col in targets:
            if not remaining.any():
                break
            distance2 = (locations[:, 0] / h - row) ** 2 + (locations[:, 1] / w - col) ** 2
            index = np.argmin(np.where(remaining, distance2, np.inf))
            labels[tuple(locations[index])] = label
            remaining[index] = False
    return labels


def noisy_depth(scene, mode, seed):
    config = DEPTH[mode]
    random = np.random.default_rng(seed)
    coverage = scene.grid.average(scene.occupancy(*config['shift']))
    bias = gaussian_filter(random.normal(size=coverage.shape), 3.0, mode='reflect')
    scaled = config['gain'] * coverage + config['bias'] * bias / bias.std()
    scaled += config['noise'] * random.normal(size=coverage.shape)
    flips = random.random(coverage.shape) < config['mismatch']
    scaled[flips] = 1. - scaled[flips]
    scaled = np.clip(scaled, -.25, 1.20)
    return (1. / (1. / optics.FAR + scaled * (1. / optics.NEAR - 1. / optics.FAR))).astype(np.float32)


def regions(scene, a):
    x, y = scene.grid.pixel_centers()
    margin = scene.x_margin
    interior = (x >= margin) & (x < scene.grid.width - margin) & (y >= 7) & (y < scene.grid.height - 7)
    distance = scene.distance(x, y)
    return {
        'mixed': interior & (a > 0) & (a < 1),
        'background_edge': interior & (a == 0) & (distance <= scene.half + 3),
        'edge_band': interior & (distance <= scene.half + 6),
        'far': interior & (a == 0) & (distance > scene.half + 6),
    }
