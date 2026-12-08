"""Reuse historical completions and generate two bidirectional match proposals."""
from __future__ import annotations

from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from protocol import OLD, ROOT, dev_core, document, event, fingerprints
from stereo_experiment import CACHE, DATASET, candidate_cost, configs, family, load_scene, pair_candidates, right_evidence

FIXED = {"difference": .012, "correlation": .10}
GRIDS = {"difference": (.004, .008, .012, .020, .032, .050, .080),
         "correlation": (.03, .06, .10, .15, .22, .32, .45)}
TOLERANCE = 1.5
CONFIRMED_PRECISION = .85
HISTORICAL_AUDIT = ROOT/"outputs/part3/research-20261118/stereo-expand-001"
NATURAL_AUDIT = ROOT/"outputs/part3/directions-20261118/natural-stereo-003"


def correlation_search(left, right, disparities, direction):
    """Find the best 7×7 ZNCC patch and its margin over a separate peak."""
    size, half = (7, 7), 3
    height, width = left.shape
    means = [cv2.boxFilter(image, cv2.CV_32F, size) for image in (left, right)]
    variance = [np.maximum(cv2.boxFilter(image*image, cv2.CV_32F, size)-mean*mean, 0)
                for image, mean in zip((left, right), means, strict=True)]
    costs = np.full((len(disparities), height, width), np.inf, dtype=np.float32)
    rows = slice(half, height-half)
    for i, disparity in enumerate(disparities):
        shifted = (slice(disparity, width), slice(0, width-disparity))
        a, b = shifted if direction == -1 else shifted[::-1]
        ia, ib = left[:, a], right[:, b]
        mean_product = cv2.boxFilter(ia*ib, cv2.CV_32F, size)
        centered = mean_product-means[0][:, a]*means[1][:, b]
        normalizer = np.sqrt(variance[0][:, a]*variance[1][:, b])
        high_variance = (variance[0][:, a] >= .015**2) & (variance[1][:, b] >= .015**2)
        corr = np.clip(centered/np.maximum(normalizer, 1e-7), -1, 1)
        candidate = np.where(high_variance, 1-corr, np.inf)
        costs[i, rows, a.start+half:a.stop-half] = candidate[rows, half:-half]
    y, x = np.indices(left.shape, dtype=np.int32)
    peaks = costs.argmin(axis=0)
    best = costs[peaks, y, x]
    for offset in range(-2, 3):
        costs[np.clip(peaks+offset, 0, len(disparities)-1), y, x] = np.inf
    runner_up = costs.min(axis=0)
    gap = np.subtract(runner_up, best, out=np.zeros_like(best), where=np.isfinite(best)&np.isfinite(runner_up))
    return disparities[peaks], best, gap


def normalized_evidence(left, right, ndisp):
    width = left.shape[1]
    disparities = np.arange(1, min(width//2, int(ndisp))+1, dtype=np.int32)
    forward, cost, gap = correlation_search(left, right, disparities, -1)
    reverse, reversed_cost, reversed_gap = correlation_search(right, left, disparities, 1)
    x = np.arange(width)-forward
    safe = x.clip(0, width-1)
    back = np.take_along_axis(reverse, safe, axis=1)
    back_cost = np.take_along_axis(reversed_cost, safe, axis=1)
    back_gap = np.take_along_axis(reversed_gap, safe, axis=1)
    consistent = (x >= 3) & (x < width-3) & (abs(back-forward) <= 1) & (cost <= .35) & (back_cost <= .35)
    return forward.astype(np.float32), np.where(consistent, np.minimum(gap, back_gap), 0.)


def check_correlation():
    rng = np.random.default_rng(572)
    left = rng.uniform(.14, .85, (54, 112)).astype(np.float32)
    right = np.roll(left, -9, axis=1)*.48+.24
    estimate, strength = normalized_evidence(left, right, 24)
    center = np.s_[7:-7, 28:-16]
    assert (estimate[center] == 9).all() and (strength[center] > .22).mean() > .99
    _, flat_strength = normalized_evidence(np.ones_like(left), np.ones_like(right), 24)
    assert not flat_strength.any()


def build(run):
    check_correlation()
    source_record = CACHE.parent/"inputs.json"
    canonical = {Path(p["path"]).as_posix(): p["sha256"] for p in document(source_record)}
    bindings = fingerprints([
        *[ROOT/path for path in canonical],
        *sorted(CACHE.glob("*.npz")),
        source_record,
        OLD/"stereo-003/outer_choices.json",
        dev_core.OUT/"stereo-006/result.json",
        HISTORICAL_AUDIT/"result.json",
        HISTORICAL_AUDIT/"per_scene.csv",
        NATURAL_AUDIT/"result.json",
        NATURAL_AUDIT/"per_scene.csv",
    ])
    assert all(bindings[name] == digest for name, digest in canonical.items())
    (run/"arrays").mkdir()
    scenes = []
    for filename in sorted(CACHE.glob("*.npz")):
        scene = filename.stem
        left, right, initial, relative, trusted, _, calib = load_scene(scene)
        start = perf_counter()
        simple, residual, current, prior_uses_residual, _ = pair_candidates(
            left, initial, relative, trusted, calib, *configs(scene))
        baseline_s = perf_counter()-start
        start = perf_counter()
        match, strength, left_gray, right_gray = right_evidence(left, right, calib["ndisp"])
        difference_s = perf_counter()-start
        start = perf_counter()
        normalized_match, normalized_strength = normalized_evidence(left_gray, right_gray, calib["ndisp"])
        correlation_s = perf_counter()-start
        current_cost = candidate_cost(left_gray, right_gray, current)
        arrays = dict(initial=initial, simple=simple, residual=residual, current=current,
                      prior_uses_residual=prior_uses_residual,
                      difference_match=match, difference_strength=strength,
                      correlation_match=normalized_match, correlation_strength=normalized_strength,
                      difference_photo_gain=current_cost-candidate_cost(left_gray, right_gray, match),
                      correlation_photo_gain=current_cost-candidate_cost(left_gray, right_gray, normalized_match))
        np.savez_compressed(run/"arrays"/f"{scene}.npz", **arrays)
        row = dict(scene=scene, family=family(scene), baseline_seconds=baseline_s,
                   difference_seconds=difference_s, correlation_seconds=correlation_s)
        scenes.append(row)
        event("stereo_match_inputs", **row)
    assert len(scenes) == 15 and len({r["family"] for r in scenes}) == 12
    dev_core.csvout(run/"timing.csv", scenes)
    return dict(scenes=[r["scene"] for r in scenes], input_sha256=bindings,
                array_sha256=fingerprints(sorted((run/"arrays").glob("*.npz"))),
                methods=dict(fixed_margins=FIXED, margin_grids=GRIDS, minimum_training_precision=CONFIRMED_PRECISION))
