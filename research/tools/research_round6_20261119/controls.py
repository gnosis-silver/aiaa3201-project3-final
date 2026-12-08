"""Use a fixed footprint to isolate what the hole-level vote contributes."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_cdt

from protocol import ROOT, dev_core, document, event, fingerprints
from score import measure, select_values, summary
from stereo_audit import load_arrays, load_reference, reference_groups
from stereo_experiment import DATASET, family
from transfer import FILLS


def scene_vote(a, votes, fills):
    """Choose one of the two alternative fills using all accepted matches."""
    y, x = np.nonzero(votes)
    if not len(x):
        return 0
    cols = (votes.shape[1]+7)//8
    _, inverse, count = np.unique((y//8)*cols+x//8, return_inverse=True, return_counts=True)
    match = a["correlation_match"][votes]
    losses = [np.mean(np.bincount(inverse, weights=np.minimum(abs(f[votes]-match), 4.))/count)
              for f in fills[1:]]
    return 1+int(np.argmin(losses))


def shuffle_weights(labels, switches, choice):
    """Expected residual share under an area-matched shuffle of component choices."""
    edited_areas = np.bincount(labels[switches], minlength=int(labels.max())+1)
    edited_ids = np.flatnonzero(edited_areas)
    first = np.full(len(edited_areas), choice.size, dtype=np.int64)
    np.minimum.at(first, labels[switches], np.flatnonzero(switches))
    which = choice.ravel()[first[edited_ids]]
    bin_ids = np.digitize(edited_areas[edited_ids], [64, 256, 1024])
    residual_share = np.zeros(len(edited_areas), dtype=np.float64)
    for band in np.unique(bin_ids):
        same_size = bin_ids == band
        residual_share[edited_ids[same_size]] = np.mean(which[same_size] == 2)
    return residual_share[labels]


def shuffle_measure(gt, fills, mask, pi_resid):
    n = int(mask.sum())
    if not n:
        return measure(gt, fills[0], fills[0], mask)
    original, simple, residual = fills[:, mask]
    e0, e1, e2 = np.abs(fills[:, mask].astype(float)-gt[mask])
    p = pi_resid[mask]
    expected = (1-p)*e1+p*e2
    expected_bad = (1-p)*(e1>3)+p*(e2>3)
    expected_edits = (1-p)*(simple != original)+p*(residual != original)
    return dict(pixels=n, edited=float(expected_edits.sum()), mae=float(expected.mean()), bad3=float(expected_bad.mean()),
                delta_mae=float((expected-e0).mean()),
                fixed_bad3=float((1-expected_bad[e0>3]).sum()), new_bad3=float(expected_bad[e0<=3].sum()))


def evaluate(run, old_inputs, prediction_run):
    assert document(prediction_run/"run.json")["status"] == "completed"
    pred_manifest = document(prediction_run/"result.json")
    ds_manifest = document(old_inputs/"result.json")
    pred_files = sorted((prediction_run/"arrays").glob("*.npz"))
    src_files = [old_inputs/"arrays"/p.name for p in pred_files]
    refs = [DATASET/"gt"/p.stem/name for p in pred_files for name in ("disp0GT.pfm", "mask0nocc.png")]
    bindings = fingerprints([prediction_run/"result.json", old_inputs/"result.json", *pred_files, *src_files, *refs])
    for source in (ds_manifest["array_sha256"], pred_manifest["array_sha256"]):
        assert all(bindings[k] == v for k, v in source.items())
    assert all(bindings[f.relative_to(ROOT).as_posix()] == ds_manifest["input_sha256"][f.relative_to(ROOT).as_posix()]
               for f in refs)
    records, details = [], []
    for p, a in zip(pred_files, src_files, strict=True):
        scene = p.stem
        preds, arrays = load_arrays(p), load_arrays(a)
        gt, mask = load_reference(scene)
        holes, evaluated, _ = reference_groups(arrays["initial"], gt, mask)
        anchors = preds["anchors"]
        fills = np.stack([arrays[k] for k in FILLS])
        initial = fills[0]
        whole = select_values(fills, preds["whole"])
        by_image = scene_vote(arrays, anchors, fills)
        footprint = (whole != initial) & holes & ~anchors
        comparable = footprint & evaluated
        strict = comparable & (distance_transform_cdt(~anchors, metric="chessboard") > 3) if anchors.any() else comparable
        residual_share = shuffle_weights(preds["whole_labels"], footprint, preds["whole"])
        cohorts = {"all_edited_targets": comparable, "outside_vote_windows": strict,
                   "mixed_preference_stratum": strict & (residual_share > 0) & (residual_share < 1)}
        for subset, selected in cohorts.items():
            identity = dict(scene=scene, family=family(scene), subset=subset)
            for name, estimate in (("current", initial), ("whole", whole),
                                   ("fixed_simple", fills[1]), ("fixed_residual", fills[2]),
                                   ("scene_vote", fills[by_image])):
                records.append(dict(**identity, method=name, **measure(gt, initial, estimate, selected)))
            records.append(dict(**identity, method="shuffled_hole_votes",
                                **shuffle_measure(gt, fills, selected, residual_share)))
            for plan, choice in (("simple", 1), ("residual", 2)):
                metric = measure(gt, initial, whole, selected & (preds["whole"] == choice))
                details.append(dict(**identity, chosen=plan, **metric))
        event("matched_control", scene=scene, edited=int(comparable.sum()), outside_window=int(strict.sum()),
              scene_vote=FILLS[by_image])
    dev_core.csvout(run/"same_site_controls.csv", records)
    dev_core.csvout(run/"choice_contributions.csv", details)
    return dict(by_subset={sub: summary(records, sub) for sub in cohorts}, input_sha256=bindings)

