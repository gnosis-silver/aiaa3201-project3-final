"""Compare equal-size checker and hole-shaped stereo holdouts."""
from __future__ import annotations

import csv

import cv2
import numpy as np
from scipy.stats import spearmanr

from protocol import ROOT, SEED, dev_core, event
from stereo_experiment import CACHE, configs, family, load_scene
from stereo_runtime import BASE, apply_prepared, fields, prepare, robust_alignment

AMPLITUDE = 2.3
REPEATS = 4


def hole_shapes(valid):
    count, labels, stats, _ = cv2.connectedComponentsWithStats((~valid).astype(np.uint8), connectivity=8)
    shapes = []
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if 45 <= area <= 9000 and 4 <= w <= 120 and 4 <= h <= 120:
            shapes.append(labels[y:y+h, x:x+w] == label)
    assert shapes
    return shapes


def artificial_holes(anchors, shapes, quota, rng):
    height, width = anchors.shape
    hidden = np.zeros_like(anchors)
    area = 0
    n_accepted = 0
    for _ in range(1000):
        template = shapes[int(rng.integers(len(shapes)))]
        h, w = template.shape
        x, y = int(rng.integers(width-w+1)), int(rng.integers(height-h+1))
        zone = np.s_[y:y+h, x:x+w]
        additions = template & anchors[zone] & ~hidden[zone]
        if additions.sum() < .38*template.sum():
            continue
        hidden[zone] |= additions
        area += int(additions.sum())
        n_accepted += 1
        if area >= quota:
            break
    return hidden, n_accepted


def checker(anchors, n, phase, rng):
    height, width = anchors.shape
    y, x = np.indices(anchors.shape)
    cell_y, cell_x = y*6//height, x*8//width
    cells = cell_y*8+cell_x
    use = anchors & (((cell_y % 2)*2 + cell_x % 2) == phase)
    checker_cells = rng.permutation(np.unique(cells[use]))
    hold = np.zeros_like(anchors)
    added = 0
    for cell in checker_cells:
        indices = np.flatnonzero(use & (cells == cell))
        portion = indices[:n-added]
        hold.ravel()[portion] = True
        added += len(portion)
        if added == n:
            break
    assert added == n
    return hold


def improvement(rgb, disparity, relative, anchors, withheld, calib, field):
    train = anchors & ~withheld
    mono, _ = robust_alignment(relative, disparity, train, calib, BASE)
    assert mono is not None
    shift = fields(rgb, mono, disparity, train, [field])[field]
    baseline = mono[withheld]
    label = disparity[withheld]
    corrected = baseline + AMPLITUDE*shift[withheld]
    return float(np.mean(np.abs(baseline-label) - np.abs(corrected-label)))


def evaluate(path, args):
    historical = ROOT/"outputs/part3/directions-20261118/natural-stereo-003/per_scene.csv"
    with historical.open(encoding="utf-8", newline="") as file:
        old = {r["scene"]:r for r in csv.DictReader(file)}
    rng = np.random.default_rng(SEED+82)
    cases, rows = [], []
    for item in sorted(CACHE.glob("*.npz")):
        scene = item.stem
        image, _, disparity, relative, trusted, gt, calib = load_scene(scene)
        _, residual = configs(scene)
        field = residual["field"]
        prep = prepare(image, disparity, relative, trusted, calib, with_surrogate=False, names=[field])
        anchors, valid = prep["anchors"], prep["valid"]
        shapes = hole_shapes(valid)
        grid = np.indices(valid.shape)
        phase = ((grid[0]*6//valid.shape[0]) % 2)*2 + ((grid[1]*8//valid.shape[1]) % 2)
        quota = min(int(anchors.sum()*.08), int(min((anchors & (phase == k)).sum() for k in range(4))*.75))
        assert quota >= 100
        for k in range(REPEATS):
            shaped, copies = artificial_holes(anchors, shapes, quota, rng)
            assert quota <= shaped.sum()
            a = checker(anchors, int(shaped.sum()), k, rng)
            for label, held in (("checker_equal_size", a), ("translated_holes", shaped)):
                assert np.count_nonzero(held & ~anchors) == 0
                rows.append(dict(scene=scene, repeat=k, method=label,
                                 withheld_pixels=int(held.sum()), shape_copies=copies,
                                 holdout_gain=improvement(image, disparity, relative, anchors, held, calib, field)))
        base = apply_prepared(prep, disparity, calib, field, "none", 0.)
        corrected = apply_prepared(prep, disparity, calib, field, "none", AMPLITUDE)
        score = (~valid) & np.isfinite(gt) & (gt > 0)
        truth_gain = float(np.mean(np.abs(base[score]-gt[score])-np.abs(corrected[score]-gt[score])))
        assert abs(truth_gain-float(old[scene]["matched_hole_gain_px"])) < 2e-6
        cases.append(dict(scene=scene, family=family(scene), true_gain_px=truth_gain,
                          original_checker=float(old[scene]["matched_self_gain_px"]),
                          **{label: float(np.mean([r["holdout_gain"] for r in rows
                                                    if r["scene"] == scene and r["method"] == label]))
                             for label in ("checker_equal_size", "translated_holes")}))
        event("holdout_scene", scene=scene, actual_hole_gain_px=truth_gain)
    dev_core.csvout(path/"held_out_shapes.csv", rows)
    dev_core.csvout(path/"per_scene.csv", cases)
    families = sorted({r["family"] for r in cases})
    metrics = {}
    for name in ("original_checker", "checker_equal_size", "translated_holes"):
        first = [np.mean([r[name] for r in cases if r["family"] == f]) for f in families]
        second = [np.mean([r["true_gain_px"] for r in cases if r["family"] == f]) for f in families]
        metrics[name] = dict(family_rank_correlation=float(spearmanr(first,second).statistic),
                            sign_agreement=sum(np.sign(r[name]) == np.sign(r["true_gain_px"]) for r in cases),
                            false_positive=[r["scene"] for r in cases if r[name] > 0 > r["true_gain_px"]],
                            rejected_improvements=[r["scene"] for r in cases if r[name] <= 0 < r["true_gain_px"]])
    return dict(scenes=len(cases), families=len(families), matched_trials=len(rows)//2, methods=metrics,
                scope="Repeated translated masks use shapes of observed holes and trusted positions only. Each new checker mask holds out the same count. The original score uses its historical larger checker. True holes never participate in choosing the proxy.")
