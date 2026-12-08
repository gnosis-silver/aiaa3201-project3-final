"""Freeze single-reading coordinates from RGB and the original depth map."""
from __future__ import annotations

import cv2
import h5py
import numpy as np

from protocol import CI, DATA, DEVELOPMENT, OLD, OLD_INPUTS, ROOT, cv_tables, dev_core, document, event, fingerprints

DEPTH_RANGE = (.001, 10.)
TARGET = 2.
INSET = 18
STEP = 16
BOX = (11, 11)
POLICIES = ("stable", "median_depth", "threshold")
OLD_CALIBRATION = OLD/"calibration-risk-003"
BASELINE_TABLE = DEVELOPMENT/"per_image_metrics.csv"


def choose_sites(rgb, predicted):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)/255.
    gradients = [cv2.Sobel(gray, cv2.CV_32F, x, y, ksize=3, scale=.125) for x, y in ((1,0),(0,1))]
    activity = cv2.blur(np.hypot(*gradients), BOX)
    logd = np.log(predicted)
    kernel = np.ones(BOX, dtype=np.uint8)
    span = cv2.dilate(logd, kernel)-cv2.erode(logd, kernel)
    yy, xx = np.mgrid[CI[0].start+INSET:CI[0].stop-INSET:STEP,
                     CI[1].start+INSET:CI[1].stop-INSET:STEP]
    y, x = yy.ravel(), xx.ravel()
    risk = span[y,x]+activity[y,x]
    use = np.argsort(risk, kind="stable")[:len(x)//4]
    use.sort()
    target_depth = float(np.median(predicted[CI]))
    available = predicted[y[use], x[use]]
    picks = (int(np.argmin(risk)), int(use[np.argmin(abs(available-target_depth))]),
             int(use[np.argmin(abs(available-TARGET))]))
    result = {}
    for name, pos in zip(POLICIES, picks, strict=True):
        j, i = int(y[pos]), int(x[pos])
        result[name] = dict(x=i, y=j, predicted_m=float(predicted[j,i]), risk=float(risk[pos]),
                            log_depth_span=float(span[j,i]), image_gradient=float(activity[j,i]))
    return result, target_depth, int(len(use))


def config_paths():
    return [dev_core.legacy.SPLITS, OLD_INPUTS, BASELINE_TABLE, OLD_CALIBRATION/"outer_models.json",
            OLD_CALIBRATION/"risk_strict.csv"]


def freeze(run):
    ids, groups, folds, _, _ = cv_tables()
    dev_core.legacy.assert_development(ids)
    manifest = document(OLD_INPUTS)
    predictions = [DEVELOPMENT/"raw_predictions"/f"{image_id:04}.npy" for image_id in ids]
    receipts = fingerprints([DATA, *config_paths(), *predictions])
    assert receipts[DATA.relative_to(ROOT).as_posix()] == manifest["data_sha256"]
    assert receipts[dev_core.legacy.SPLITS.relative_to(ROOT).as_posix()] == manifest["split_sha256"]
    assert all(receipts[path.relative_to(ROOT).as_posix()] == manifest["prediction_sha256"][str(image_id)]
               for path, image_id in zip(predictions, ids, strict=True))
    scene_rows, coordinates = [], []
    with h5py.File(DATA, "r") as data:
        assert data["images"].shape == (1449,3,640,480)
        for number, image_id in enumerate(ids, 1):
            rgb = data["images"][image_id].transpose(2,1,0)
            p = np.clip(dev_core.legacy.pred(image_id), *DEPTH_RANGE)
            assert np.isfinite(p).all() and p.min() > 0
            chosen, center, candidates = choose_sites(rgb, p)
            identity = dict(id=image_id, scene=groups[image_id], fold=folds[image_id])
            scene_rows.append(dict(**identity, median_predicted_m=center, eligible_sites=candidates, sites=chosen))
            coordinates.extend(dict(**identity, policy=policy, median_predicted_m=center, **point)
                               for policy, point in chosen.items())
            if number % 150 == 0:
                event("sites_frozen", images=number)
    dev_core.dump(run/"sites.json", scene_rows)
    dev_core.csvout(run/"sites.csv", coordinates)
    return dict(images=len(ids), scenes=len(set(groups.values())), source_scope="development IDs; RGB and cached prediction",
                input_sha256=receipts, frozen_sites_sha256=dev_core.legacy.sha(run/"sites.json"))
