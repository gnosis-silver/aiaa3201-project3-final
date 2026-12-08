"""Find a continuous bar and an independently terminating edge from RGB alone."""
from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Junction:
    x: float
    y: float
    tx: float
    ty: float
    nx: float
    ny: float
    contrast: float
    score: float

    @property
    def point(self):
        return np.array((self.x, self.y))


def half_rgb(path):
    rgb = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert rgb is not None and rgb.shape[0] % 2 == rgb.shape[1] % 2 == 0, path
    return cv2.resize(rgb[..., ::-1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)


def luminance(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def arm_strength(gray, p, direction, distances):
    perpendicular = np.stack((-direction[:, 1], direction[:, 0]), axis=1)
    locations = p[:, None, :] + direction[:, None, :] * np.asarray(distances)[None, :, None]

    def sample(offset):
        targets = np.float32(locations + offset * perpendicular[:, None, :])
        return cv2.remap(gray, targets[:, :, 0], targets[:, :, 1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT101).astype(np.float32)

    return np.median(np.abs(sample(-2.5) - sample(2.5)), axis=1)


def separated(proposals, minimum, maximum=None):
    result = []
    for candidate in sorted(proposals, key=lambda item: (-item.score, item.y, item.x, item.ny, item.nx)):
        if all(math.hypot(candidate.x - a.x, candidate.y - a.y) >= minimum for a in result):
            result.append(candidate)
            if maximum is not None and len(result) == maximum:
                break
    return result


def detect(rgb, max_junctions=30, make_controls=True):
    gray = luminance(rgb)
    h, w = gray.shape
    result = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    if result is None:
        return [], []
    segments = result.reshape(-1, 2, 2).astype(np.float64)
    lengths = np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1)
    long = segments[lengths >= 25.]
    long_lengths = lengths[lengths >= 25.]
    start = long[:, 0]
    tangent = (long[:, 1] - start) / long_lengths[:, None]
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    proposals = []

    if len(long):
        for segment in segments[lengths >= 10.]:
            for endpoint, other in (segment, segment[::-1]):
                stem = other - endpoint
                stem /= np.linalg.norm(stem)
                delta = endpoint - start
                along = np.einsum('ij,ij->i', delta, tangent)
                off = np.einsum('ij,ij->i', delta, normal)
                acute = np.abs(tangent @ stem)
                valid = (np.abs(off) <= 5.) & (along >= 10.) & (long_lengths - along >= 10.) & (acute <= .70)
                for i in np.flatnonzero(valid):
                    center = start[i] + along[i] * tangent[i]
                    x, y = center
                    if min(x, y, w - 1 - x, h - 1 - y) < 24.:
                        continue
                    n = normal[i] * np.sign(normal[i] @ stem)
                    proposals.append((center, tangent[i], n, endpoint, stem, abs(off[i]), acute[i]))

    candidates = []
    for first in range(0, len(proposals), 2000):
        group = proposals[first:first + 2000]
        center, t, n, endpoint, stem, off, acute = (np.asarray(v) for v in zip(*group))
        bar_a = arm_strength(gray, center, t, (5, 7, 9, 11))
        bar_b = arm_strength(gray, center, -t, (5, 7, 9, 11))
        tip = arm_strength(gray, endpoint, stem, (3, 5, 7, 9))
        extension = arm_strength(gray, center, -stem, (5, 7, 9, 11))
        bar = np.minimum(bar_a, bar_b)
        sharp = np.minimum(bar, tip)
        keep = (bar >= 7.) & (tip >= 7.) & (extension <= .68 * tip)
        for i in np.flatnonzero(keep):
            absence = 1. - float(extension[i] / tip[i])
            score = min(float(sharp[i]), 64.) * absence * (1. - .17 * off[i] / 5.) * (1. - .25 * acute[i])
            candidates.append(Junction(*map(float, (*center[i], *t[i], *n[i], .5 * (bar_a[i] + bar_b[i]), score))))

    detected = separated(candidates, 18., max_junctions)
    if not make_controls or not detected:
        return detected, []
    controls = straight_controls(gray, long, long_lengths, tangent, normal, candidates)
    return detected, match_controls(detected, controls)


def straight_controls(gray, segments, lengths, tangent, normal, rejected_positions):
    h, w = gray.shape
    samples = [(start + distance * t, t, n)
               for (start, _), length, t, n in zip(segments, lengths, tangent, normal, strict=True)
               for distance in np.arange(16., length - 15., 26.)]
    if not samples:
        return []
    coords, ts, ns = (np.asarray(values) for values in zip(*samples))
    reference = np.array([j.point for j in rejected_positions])
    keep = np.flatnonzero((coords[:, 0] >= 24) & (coords[:, 0] < w - 24) &
                          (coords[:, 1] >= 24) & (coords[:, 1] < h - 24))
    if not len(keep):
        return []
    coords, ts, ns = coords[keep], ts[keep], ns[keep]
    left = arm_strength(gray, coords, ts, (5, 7, 9, 11))
    right = arm_strength(gray, coords, -ts, (5, 7, 9, 11))
    # A clean long straight edge has little response along either normal arm.
    extra_a = arm_strength(gray, coords, ns, (5, 7, 9, 11))
    extra_b = arm_strength(gray, coords, -ns, (5, 7, 9, 11))
    controls = []
    for i in np.flatnonzero((np.minimum(left, right) >= 7.) & (np.maximum(extra_a, extra_b) <= .65 * np.minimum(left, right))):
        p = coords[i]
        if np.min(np.linalg.norm(reference - p, axis=1)) < 19.:
            continue
        normal = ns[i]
        if normal[0] < 0. or (normal[0] == 0. and normal[1] < 0.):
            normal = -normal
        contrast = float(.5 * (left[i] + right[i]))
        controls.append(Junction(*map(float, (*p, *ts[i], *normal, contrast, contrast))))
    return separated(controls, 18.)


def match_controls(detected, controls):
    matched = []
    remaining = set(range(len(controls)))
    for junction in detected:
        matches = []
        for i in remaining:
            other = controls[i]
            contrast = abs(math.log(other.contrast / junction.contrast))
            cosine = abs(junction.tx * other.tx + junction.ty * other.ty)
            angle = math.acos(min(1., cosine))
            if contrast <= math.log(1.8) and angle <= math.radians(25):
                matches.append((contrast + angle, i))
        if matches:
            _, chosen = min(matches)
            remaining.remove(chosen)
            matched.append(controls[chosen])
        else:
            matched.append(None)
    return matched
