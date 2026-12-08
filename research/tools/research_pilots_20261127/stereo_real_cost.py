"""Compute stereo costs and aggregate only hypotheses supported by both real images."""

import cv2
import numpy as np


def real_costs(left, right, stop, disparities, window, columns, texture, reverse):
    """Zero-mean correlation over the true paired offsets of each integer disparity."""
    height, width = left.shape
    radius = window // 2
    costs = np.full((height, stop, disparities), np.inf, np.float32)
    full = np.zeros((stop, disparities), bool)

    def box(value):
        return cv2.boxFilter(value, cv2.CV_32F, (window, window), normalize=False, borderType=cv2.BORDER_CONSTANT)

    for d in range(disparities):
        start, end = (0, min(stop, width - d)) if reverse else (d, stop)
        if end <= start:
            continue
        true_width = width - d
        n = end - start
        span = min(true_width, n + radius)
        if reverse:
            a, b = right[:, :span], left[:, d:d + span]
        else:
            a, b = left[:, d:d + span], right[:, :span]
        x = np.arange(n)
        support = np.minimum(x + radius, true_width - 1) - np.maximum(x - radius, 0) + 1
        full[start:end, d] = support == window
        count = (support * window).astype(np.float32)
        core = np.s_[radius:height - radius, :n]
        mean_a, mean_b = box(a)[core] / count, box(b)[core] / count
        var_a = np.maximum(box(a * a)[core] / count - np.square(mean_a), 0)
        var_b = np.maximum(box(b * b)[core] / count - np.square(mean_b), 0)
        cross = box(a * b)[core] / count - mean_a * mean_b
        correlation = cross / np.sqrt(np.maximum(var_a * var_b, 1e-12))
        admissible = (support >= columns) & (var_a >= texture**2) & (var_b >= texture**2)
        costs[radius:height - radius, start:end, d] = np.where(admissible, 1 - np.clip(correlation, -1, 1), np.inf)
    return costs, full


def aggregate(costs, p1, p2):
    """Four cardinal SGM paths with a restart at a pixel with no valid predecessor."""
    total = np.zeros_like(costs)
    for axis in (0, 1):
        lines = np.swapaxes(costs, 0, axis)
        accumulated = np.swapaxes(total, 0, axis)
        for sequence in (range(len(lines)), range(len(lines) - 1, -1, -1)):
            first, *rest = sequence
            previous = lines[first].copy()
            accumulated[first] += previous
            for t in rest:
                low = previous.min(axis=1, keepdims=True)
                has_predecessor = np.isfinite(low)
                normalizer = np.where(has_predecessor, low, 0)
                step = np.minimum(previous, normalizer + p2)
                step[:, 1:] = np.minimum(step[:, 1:], previous[:, :-1] + p1)
                step[:, :-1] = np.minimum(step[:, :-1], previous[:, 1:] + p1)
                previous = lines[t] + np.where(has_predecessor, step - normalizer, 0)
                accumulated[t] += previous
    total *= np.float32(.25)
    return total


def decode(costs, exclusion):
    """Get a winner, bounded subpixel refinement and its margin over another peak."""
    height, width, disparities = costs.shape
    y, x = np.indices((height, width))
    best_id = costs.argmin(axis=2)
    best = costs[y, x, best_id]
    left = costs[y, x, np.maximum(best_id - 1, 0)]
    right = costs[y, x, np.minimum(best_id + 1, disparities - 1)]
    use = np.isfinite(best) & np.isfinite(left) & np.isfinite(right) & (best_id > 0) & (best_id < disparities - 1)
    offset = np.zeros(best.shape, np.float32)
    denom = left[use] + right[use] - 2 * best[use]
    shift = np.divide(.5 * (left[use] - right[use]), denom, out=np.zeros_like(denom), where=denom > 1e-7)
    offset[use] = np.clip(shift, -.5, .5)
    disparity = np.where(np.isfinite(best) & (best_id > 0), best_id.astype(np.float32) + offset, -1)
    for step in range(-exclusion, exclusion + 1):
        costs[y, x, np.clip(best_id + step, 0, disparities - 1)] = np.inf
    next_best = costs.min(axis=2)
    margin = np.subtract(next_best, best, out=np.zeros_like(best), where=np.isfinite(next_best) & np.isfinite(best))
    return disparity, margin


def hypotheses(left, right, disparities, cfg, reverse=False):
    """Return the three fixed cost and aggregation controls on one side of the pair."""
    h, w = left.shape
    stop = min(w, cfg["context_search_widths"] * disparities)
    costs, full = real_costs(left, right, stop, disparities, cfg["window"], cfg["minimum_real_columns"], cfg["texture_std"], reverse)
    exclusion = cfg["runner_up_exclusion_px"]
    results = {"local_real": decode(costs.copy(), exclusion)}
    results["paths_partial"] = decode(aggregate(costs, cfg["path_p1"], cfg["path_p2"]), exclusion)
    costs[:, ~full] = np.inf
    results["paths_full"] = decode(aggregate(costs, cfg["path_p1"], cfg["path_p2"]), exclusion)

    x = np.arange(stop)
    for name, (value, _) in results.items():
        keep = value > 0
        other = x + value if reverse else x - value
        assert ((other >= 0) & (other <= w - 1))[keep].all(), name
        if name == "paths_full":
            radius = cfg["window"] // 2
            assert (np.broadcast_to((x >= radius) & (x < w - radius), (h, stop))[keep]).all()
            assert ((other >= radius) & (other < w - radius))[keep].all()
    return results


def verify_geometry(cfg):
    """Check both directions against an asymmetric pair with known translation."""
    rng = np.random.default_rng(32011127)
    h, w, shift, limit = 48, 96, 13, 32
    left = rng.uniform(.1, .9, (h, w)).astype(np.float32)
    right = rng.uniform(.1, .9, (h, w)).astype(np.float32)
    right[:, :w - shift] = .72 * left[:, shift:] + .06
    forward, backward = hypotheses(left, right, limit, cfg), hypotheses(left, right, limit, cfg, reverse=True)
    core = np.s_[4:-4, shift + 2:limit]
    for method in forward:
        for prediction, section in ((forward[method][0], core), (backward[method][0], np.s_[4:-4, 2:limit - shift])):
            assert (np.abs(prediction[section] - shift) <= .5).mean() > .99, method
    for method in ("local_real", "paths_partial"):
        assert (np.abs(forward[method][0][4:-4, shift] - shift) <= .5).mean() > .98, method
    assert np.count_nonzero(np.abs(forward["paths_full"][0][4:-4, shift] - shift) <= 1) == 0
    return {"shift_px": shift, "left_matches_at_real_right_edge": True, "full_window_cannot_select_the_same_edge_candidate": True}
