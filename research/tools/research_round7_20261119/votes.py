"""Keep vote selection independent of reference disparities."""
from __future__ import annotations

import cv2
import numpy as np

from stereo_inputs import correlation_search as original_search
from transfer import RADIUS, graph_distance, grouped_votes

SEEDS = (1303, 5021, 11809, 24119, 84377)
SPACING = 12
TRAIN_MARGIN = .22
POLICIES = ("original", "window", "spaced6", "top6", *(f"window_random_{i}" for i in range(len(SEEDS))),
            *(f"random6_{i}" for i in range(len(SEEDS))))


def search(left, right, disparities, direction, window):
    if window == 7:
        return original_search(left, right, disparities, direction)
    size = (window, window)
    half = window//2
    height, width = left.shape
    means = [cv2.boxFilter(im, cv2.CV_32F, size) for im in (left, right)]
    variance = [np.maximum(cv2.boxFilter(im*im, cv2.CV_32F, size)-m*m, 0)
                for im, m in zip((left, right), means, strict=True)]
    costs = np.full((len(disparities), height, width), np.inf, dtype=np.float32)
    rows = slice(half, height-half)
    for i, disparity in enumerate(disparities):
        shifted = (slice(disparity, width), slice(0, width-disparity))
        a, b = shifted if direction == -1 else shifted[::-1]
        ia, ib = left[:, a], right[:, b]
        centered = cv2.boxFilter(ia*ib, cv2.CV_32F, size)-means[0][:, a]*means[1][:, b]
        normalizer = np.sqrt(variance[0][:, a]*variance[1][:, b])
        textured = (variance[0][:, a] >= .015**2) & (variance[1][:, b] >= .015**2)
        loss = 1-np.clip(centered/np.maximum(normalizer, 1e-7), -1, 1)
        costs[i, rows, a.start+half:a.stop-half] = np.where(textured, loss, np.inf)[rows, half:-half]
    y, x = np.indices(left.shape, dtype=np.int32)
    best_index = costs.argmin(axis=0)
    best = costs[best_index, y, x]
    for offset in range(-2, 3):
        costs[np.clip(best_index+offset, 0, len(disparities)-1), y, x] = np.inf
    second = costs.min(axis=0)
    margin = np.subtract(second, best, out=np.zeros_like(best),
                         where=np.isfinite(best) & np.isfinite(second))
    return disparities[best_index], best, margin


def match_window(left, right, ndisp, window=11):
    width = left.shape[1]
    disparities = np.arange(1, min(width//2, int(ndisp))+1, dtype=np.int32)
    forward, cost, gap = search(left, right, disparities, -1, window)
    reverse, rcost, rgap = search(right, left, disparities, 1, window)
    x = np.arange(width)-forward
    safe = x.clip(0, width-1)
    sample = lambda value: np.take_along_axis(value, safe, axis=1)
    valid = ((x >= window//2) & (x < width-window//2) & (abs(sample(reverse)-forward) <= 1)
             & (cost <= .35) & (sample(rcost) <= .35))
    return forward.astype(np.float32), np.where(valid, np.minimum(gap, sample(rgap)), 0.)


def group_anchors(labels, anchors):
    points = np.flatnonzero(anchors)
    ids = labels.ravel()[points]
    order = ids.argsort(kind="stable")
    points, ids = points[order], ids[order]
    breaks = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1])+1, len(ids)]
    for start, stop in zip(breaks, breaks[1:]):
        if stop > start:
            yield int(ids[start]), points[start:stop]


def middle_halves(points, width):
    coords = np.column_stack(np.divmod(points, width))
    axis = int(np.argmax(np.ptp(coords, axis=0)))
    order = np.argsort(coords[:, axis], kind="stable")
    return np.split(points[order], [len(points)//2])


def separated(first, second, width):
    center = lambda points: np.median(np.column_stack(np.divmod(points, width)), axis=0)
    return np.max(np.abs(center(first)-center(second))) >= SPACING


def sample_votes(labels, anchors, joint, strength):
    shape = labels.shape
    supports = {name: np.zeros(shape, dtype=bool) for name in POLICIES}
    supports.update(original=anchors, window=joint)
    ranking, joint_flat = strength.ravel(), joint.ravel()
    rng = [np.random.default_rng(seed) for seed in SEEDS]
    for _, points in group_anchors(labels, anchors):
        n_joint = int(joint_flat[points].sum())
        if n_joint:
            for i, r in enumerate(rng):
                supports[f"window_random_{i}"].ravel()[r.choice(points, n_joint, replace=False)] = True
        if len(points) < 6:
            continue
        lower, upper = middle_halves(points, shape[1])
        strong = lambda pool: pool[np.argsort(-ranking[pool], kind="stable")[:3]]
        a, b = strong(lower), strong(upper)
        if not separated(a, b, shape[1]):
            continue
        supports["spaced6"].ravel()[np.r_[a,b]] = True
        strongest = points[np.argsort(-ranking[points], kind="stable")[:6]]
        supports["top6"].ravel()[strongest] = True
        for i, r in enumerate(rng):
            supports[f"random6_{i}"].ravel()[r.choice(points, 6, replace=False)] = True
    return supports


def propagate(holes, pred, graph, groups, votes, match, fills):
    winning, _, _ = grouped_votes(groups, votes, match, fills)
    eligible = holes & ~pred["anchors"]
    if graph is not None:
        # Distances only matter for winning components.
        voting = votes & (winning[groups] > 0)
        eligible &= graph_distance(graph, voting, holes, limit=RADIUS) <= RADIUS
    return np.where(eligible, winning[groups], pred["pointwise"]).astype(np.uint8)


def self_check():
    rng = np.random.default_rng(74)
    left = rng.uniform(.1, .8, (65, 130)).astype(np.float32)
    right = .7*np.roll(left, -10, axis=1)+.13
    for window in (7, 11):
        d, strength = match_window(left, right, 30, window)
        assert (d[14:-14, 38:-18] == 10).all()
        assert (strength[14:-14, 38:-18] > .22).all()
    labels = np.ones((32, 60), dtype=np.int32)
    votes = np.zeros(labels.shape, dtype=bool)
    votes[8:12, 8:11] = True
    votes[10:14, 36:39] = True
    joint = votes & (np.arange(60) <= 10)
    samples = sample_votes(labels, votes, joint, np.ones(labels.shape))
    assert all(samples[name].sum() == 6 for name in ("spaced6", "top6", "random6_0"))
    assert samples["window_random_0"].sum() == joint.sum()

