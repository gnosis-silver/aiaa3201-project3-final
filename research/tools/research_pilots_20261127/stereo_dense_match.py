"""Evaluate the frozen 7x7 stereo costs on every supported image coordinate."""

from time import perf_counter

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import torch

from stereo_photometry import moments
from stereo_surface_gate import RADIUS, WINDOW, rgb_support, unpack


def windows(gray, start, size, device):
    region = gray[start:start + size + 2 * RADIUS]
    patches = sliding_window_view(region, (WINDOW, WINDOW))
    packed = np.ascontiguousarray(patches).reshape(size, patches.shape[1], WINDOW ** 2)
    return torch.as_tensor(packed, device=device, dtype=torch.float32)


def cost_band(left, right, disparities, column_batch, minimum_variance, decimals, weights=None):
    """Use the same pair cost for the left search and the right-side check."""
    rows, width, area = left.shape
    columns = torch.arange(width, device=left.device)
    result = left.new_full((rows, width, len(disparities)), torch.inf, dtype=torch.float64)
    if weights is None:
        count = torch.tensor(area, device=left.device, dtype=torch.float64)
        weighted_left = left
        sum_left = left.sum(dim=2, keepdim=True).double()
        square_left = left.square().sum(dim=2, keepdim=True).double()
        sum_right = right.sum(dim=2).double()
        square_right = right.square().sum(dim=2).double()
    else:
        count = weights.sum(dim=2, keepdim=True).double()
        weighted_left = left * weights
        sum_left = weighted_left.sum(dim=2, keepdim=True).double()
        square_left = (weighted_left * left).sum(dim=2, keepdim=True).double()

    var_left = count * square_left - sum_left.square()
    minimum = minimum_variance * (255 * count).square()
    maximum_disparity = len(disparities)
    for begin in range(1, width, column_batch):
        end = min(begin + column_batch, width)
        first_right = max(0, begin - maximum_disparity)
        candidates = columns[begin:end, None] - disparities
        index = (candidates - first_right).clamp_min(0).expand(rows, -1, -1)
        valid = candidates >= 0
        section = slice(begin, end)
        targets = right[:, first_right:end - 1]
        cross = weighted_left[:, section].bmm(targets.transpose(1, 2)).gather(2, index).double()
        if weights is None:
            n = count
            sr = sum_right[:, candidates.clamp_min(0)]
            qr = square_right[:, candidates.clamp_min(0)]
            threshold = minimum
        else:
            n = count[:, section]
            target_moments = torch.cat((targets, targets.square()), dim=1)
            mixed = weights[:, section].bmm(target_moments.transpose(1, 2))
            sr, qr = (item.gather(2, index).double() for item in mixed.split(targets.shape[1], dim=2))
            threshold = minimum[:, section]
        var_right = (n * qr - sr.square()).clamp_min(0)
        cov = n * cross - sum_left[:, section] * sr
        scale = (var_left[:, section].clamp_min(0) * var_right).sqrt()
        normalized = 1. - (cov / scale).clamp(-1., 1.)
        allowed = valid & (var_left[:, section] > threshold) & (var_right > threshold)
        result[:, section] = normalized.round(decimals=decimals).masked_fill(~allowed, torch.inf)
    return result


def match_band(costs, disparities, separation, tolerance):
    width = costs.shape[1]
    columns = torch.arange(width, device=costs.device)
    best, indices = costs.min(dim=2)
    valid = torch.isfinite(best)
    disparity = disparities[indices]

    reverse_columns = columns[:, None] + disparities
    right_cost = costs[:, reverse_columns.clamp_max(width - 1), disparities - 1]
    right_cost.masked_fill_(reverse_columns >= width, torch.inf)
    right_best, right_index = right_cost.min(dim=2)
    right_winner = torch.where(torch.isfinite(right_best), disparities[right_index], -1)
    del right_cost
    reverse = right_winner.gather(1, (columns - disparity).clamp_min(0))
    reverse = torch.where(valid, reverse, -1)
    roundtrip = torch.where((reverse > 0) & valid, (reverse - disparity).abs(), 4).clamp_max(4)
    kept = valid & (reverse > 0) & (roundtrip <= tolerance)
    costs.masked_fill_((disparities - disparity[..., None]).abs() < separation, torch.inf)
    second = costs.amin(dim=2)
    gap = torch.where(torch.isfinite(second) & valid, second - best, 0.)
    return dict(winner=torch.where(valid, disparity, -1).short().cpu().numpy(),
                reverse=reverse.short().cpu().numpy(), roundtrip=roundtrip.byte().cpu().numpy(),
                kept=kept.cpu().numpy(), gap=gap.cpu().numpy(), cost=torch.where(valid, best, 2.).cpu().numpy())


def rgb_features(packed, color, contrast, start, size):
    mask = unpack(packed[start:start + size])
    rgb = color[start:start + size]
    count = mask.sum(axis=2)
    yx = (np.indices((WINDOW, WINDOW)).reshape(2, -1) - RADIUS).T
    center = (mask @ yx) / count[..., None]
    return dict(mask_fraction=count / WINDOW ** 2,
                mask_offset=np.linalg.norm(center, axis=2),
                color_jump=np.maximum(abs(np.diff(rgb, axis=-1)).max(axis=(2, 3, 4)),
                                      abs(np.diff(rgb, axis=-2)).max(axis=(2, 3, 4))),
                local_contrast=contrast[start:start + size]), mask


@torch.inference_mode()
def predict_grid(left_rgb, right_rgb, limit, side, prior, tile_rows, tile_columns, device, both=True):
    assert left_rgb.dtype == right_rgb.dtype == np.uint8
    assert left_rgb.shape == right_rgb.shape and left_rgb.ndim == 3 and left_rgb.shape[-1] == 3
    assert 1 < limit and min(left_rgb.shape[:2]) > 2 * RADIUS + 1
    assert min(tile_rows, tile_columns) > 0
    started = perf_counter()
    gray = [cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (left_rgb, right_rgb)]
    h, w = [n - 2 * RADIUS for n in gray[0].shape]
    disparities = torch.arange(1, min(limit, w), device=device)
    timings = dict(shared_prepare_s=perf_counter() - started, full_search_s=0.,
                   rgb_prepare_s=0., rgb_search_s=0., rgb_features_s=0.)
    if both:
        started = perf_counter()
        packed, color = rgb_support(left_rgb, side)
        contrast = np.sqrt(moments(gray[0].astype(np.float64) / 255., WINDOW)[1])[RADIUS:-RADIUS, RADIUS:-RADIUS]
        timings["rgb_prepare_s"] = perf_counter() - started
    grids = {}
    for start in range(0, h, tile_rows):
        size = min(tile_rows, h - start)
        began = perf_counter()
        left, right = (windows(im, start, size, device) for im in gray)
        timings["shared_prepare_s"] += perf_counter() - began
        if both:
            began = perf_counter()
            local, mask = rgb_features(packed, color, contrast, start, size)
            timings["rgb_features_s"] += perf_counter() - began
        else:
            local = {}
        for label in ("full", "rgb") if both else ("full",):
            began = perf_counter()
            weights = torch.as_tensor(mask, dtype=torch.float32, device=device) if label == "rgb" else None
            costs = cost_band(left, right, disparities, tile_columns, prior["minimum_patch_variance"],
                              prior["cost_precision_decimals"], weights)
            found = match_band(costs, disparities, prior["candidate_separation_px"], prior["lr_tolerance_px"])
            del costs
            local.update({f"{label}_{k}": v for k, v in found.items()})
            timings[f"{label}_search_s"] += perf_counter() - began

        if both:
            a, b = (local[f"{label}_winner"] for label in ("full", "rgb"))
            local["disparity_delta"] = np.where((a > 0) & (b > 0), abs(a - b), 0)
        for name, values in local.items():
            if name not in grids:
                grids[name] = np.empty((h, w), dtype=values.dtype)
            grids[name][start:start + size] = values
    return gray[0], grids, timings
