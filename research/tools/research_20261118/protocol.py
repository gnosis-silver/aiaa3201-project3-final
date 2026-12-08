"""Shared development inputs for the November 18 research experiments."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(key, '2')

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'outputs/part3/continuation-20261112'
OUTPUT = ROOT / 'outputs/part3/research-20261118'
SEED = 32011118
sys.path[:0] = [str(ROOT / 'tools/part3_continuation'), str(ROOT / 'tools/part3_development')]

import calibration_models as calibration
import dev_core

DATA = dev_core.legacy.DATA
DEVELOPMENT = dev_core.legacy.BASELINE
OLD_INPUTS = dev_core.OUT / 'input_manifest.json'
CI = np.s_[45:471, 41:601]
cv2.setNumThreads(2)


def document(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def fingerprints(paths):
    return {path.relative_to(ROOT).as_posix(): dev_core.legacy.sha(path) for path in paths}


def array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def cv_tables():
    inputs = document(OLD_INPUTS)
    ids = sorted(map(int, inputs['development_ids']))
    assert set(ids) == set(dev_core.legacy.development_ids()) and len(ids) == 795
    groups = {int(i): group for i, group in inputs['group_by_id'].items()}
    folds = {int(i): int(fold) for i, fold in inputs['fold_by_id'].items()}
    with (OLD / 'calibration-risk-003/risk_strict.csv').open(encoding='utf-8', newline='') as file:
        reference = {int(row['id']): row for row in csv.DictReader(file)}
    assert set(reference) == set(ids) and all(folds[i] == int(reference[i]['fold']) for i in ids)
    models = document(OLD / 'calibration-risk-003/outer_models.json')
    return ids, groups, folds, models, reference


def scene_sample(ids, groups, folds, size, excluded=()):
    """Select one development image per recorded scene, interleaving folds."""
    rng = np.random.default_rng(SEED)
    buckets = {fold: [] for fold in sorted(set(folds.values()))}
    used = {groups[i] for i in excluded}
    for image_id in rng.permutation(ids).tolist():
        group = groups[image_id]
        if group not in used:
            buckets[folds[image_id]].append(image_id)
            used.add(group)
    result = []
    while len(result) < size and any(buckets.values()):
        for bucket in buckets.values():
            if bucket and len(result) < size:
                result.append(bucket.pop())
    if len(result) != size:
        raise ValueError(f'Only {len(result)} scene groups available for {size} requested images')
    return result


def raw_mapping(depth, model, features):
    """Existing joint mapping just before its final clip; same float32 math."""
    assert model['family'] == 'joint'
    depth = np.asarray(depth, dtype=np.float32)
    base = model['base']
    near, far = calibration.bases(depth, base)
    first, second = calibration.coefficient(model, features)
    return calibration.curve_raw(depth, base) + first * near + second * far


def current_depth(depth, image_id, folds, models, rgb=None):
    model = models[str(folds[image_id])]['risk_strict']
    features = calibration.features(depth, rgb if model.get('requires_rgb') else None)
    estimate = raw_mapping(depth, model, features)
    return estimate, model


def mean_by(rows, key, metrics):
    result = {}
    for name in sorted({row[key] for row in rows}):
        subset = [row for row in rows if row[key] == name]
        values = {'observations': len(subset)}
        for field in metrics:
            finite = [row[field] for row in subset if row.get(field) is not None and np.isfinite(row[field])]
            values[field] = float(np.mean(finite)) if finite else None
        result[name] = values
    return result


def save_rgb(path, image):
    if not cv2.imwrite(str(path), cv2.cvtColor(np.ascontiguousarray(image), cv2.COLOR_RGB2BGR)):
        raise IOError(f'Could not write {path}')


def event(stage, **fields):
    print(json.dumps({'stage': stage, **fields}, ensure_ascii=True), flush=True)
