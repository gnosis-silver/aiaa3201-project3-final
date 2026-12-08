"""Test an additional local disparity when the three available values miss the vote."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_cdt

from protocol import ROOT, dev_core, document, event, fingerprints
from score import measure, select_values, summary
from stereo_audit import load_arrays, load_reference, reference_groups
from stereo_experiment import DATASET, family
from transfer import FILLS, MIN_CELLS, MIN_VOTES, RADIUS


def residual_cells(p, fills, match):
    anchors = p["anchors"]
    y, x = np.nonzero(anchors)
    ids = p["surface_labels"][anchors]
    ncols = (anchors.shape[1]+7)//8
    ntiles = ncols*((anchors.shape[0]+7)//8)
    keys = ids.astype(np.int64)*ntiles+(y//8)*ncols+x//8
    order = keys.argsort(kind="stable")
    keys = keys[order]
    start = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1])+1]
    end = np.r_[start[1:], len(keys)]
    residual = (match[anchors]-fills[0][anchors])[order]
    beyond = (np.min(abs(fills[:, anchors]-match[anchors]), axis=0) > 1.5)[order]
    shift = np.array([np.median(residual[i:j]) for i, j in zip(start, end, strict=True)])
    keep = np.add.reduceat(beyond.astype(float), start)/(end-start)
    return keys[start]//ntiles, shift, keep


def offsets(p, fills, match, frozen_sites=None):
    labels = p["surface_labels"]
    n = int(labels.max())+1
    result = np.zeros(n, dtype=np.float32)
    if not p["anchors"].any():
        return result
    component, values, beyond = residual_cells(p, fills, match)
    starts = np.r_[0, np.flatnonzero(component[:-1] != component[1:])+1]
    ends = np.r_[starts[1:], len(component)]
    for start, end in zip(starts, ends, strict=True):
        group = component[start]
        vote = values[start:end]
        shift = float(np.median(vote))
        if frozen_sites is not None:
            if frozen_sites[group]:
                result[group] = np.clip(shift, -4., 4.)
            continue
        if end-start < MIN_CELLS or p["surface_counts"][group] < MIN_VOTES:
            continue
        if beyond[start:end].mean() >= .60 and abs(shift) >= .50 and np.median(abs(vote-shift)) <= 1.:
            result[group] = np.clip(shift, -4., 4.)
    return result


def update_mask(p, current, shift):
    return (~p["anchors"] & (p["surface_distance"] <= RADIUS) & (shift != 0) & (current+shift > 0))


def bind(old, predictions, references=()):
    assert document(predictions/"run.json")["status"] == "completed"
    src, pred = document(old/"result.json"), document(predictions/"result.json")
    files = sorted((predictions/"arrays").glob("*.npz"))
    originals = [old/"arrays"/f.name for f in files]
    hashes = fingerprints([old/"result.json", predictions/"result.json", *files, *originals, *references])
    for expected in (src["array_sha256"], pred["array_sha256"]):
        assert all(hashes[name] == digest for name, digest in expected.items())
    for reference in references:
        name = reference.relative_to(ROOT).as_posix()
        assert hashes[name] == src["input_sha256"][name]
    return files, hashes


def predict_offset(run, old, predictions):
    (run/"arrays").mkdir()
    files, bindings = bind(old, predictions)
    records = []
    for f in files:
        p, a = load_arrays(f), load_arrays(old/"arrays"/f.name)
        fills = np.stack([a[name] for name in FILLS])
        shift = offsets(p, fills, a["correlation_match"])
        use = update_mask(p, fills[0], shift[p["surface_labels"]])
        np.savez_compressed(run/"arrays"/f.name, shift=shift, sites=use)
        records.append(dict(scene=f.stem, family=family(f.stem), proposed_components=int(np.count_nonzero(shift)),
                            proposed_sites=int(use.sum())))
    dev_core.csvout(run/"proposals.csv", records)
    return dict(scenes=len(files), input_sha256=bindings,
                array_sha256=fingerprints(sorted((run/"arrays").glob("*.npz"))))


def evaluate_offset(run, old, predictions, proposal_run):
    assert document(proposal_run/"run.json")["status"] == "completed"
    names = document(old/"result.json")["scenes"]
    refs = [DATASET/"gt"/name/item for name in names for item in ("disp0GT.pfm", "mask0nocc.png")]
    files, bindings = bind(old, predictions, refs)
    proposals = document(proposal_run/"result.json")
    used = fingerprints([proposal_run/"result.json", *(proposal_run/"arrays"/f.name for f in files)])
    assert all(used[k] == v for k, v in proposals["array_sha256"].items())
    bindings.update(used)
    rows = []
    for f in files:
        scene = f.stem
        p, a, choice = [load_arrays(folder/"arrays"/f.name) for folder in (predictions, old, proposal_run)]
        gt, mask = load_reference(scene)
        holes, evaluated, _ = reference_groups(a["initial"], gt, mask)
        fills = np.stack([a[name] for name in FILLS])
        surface = select_values(fills, p["surface"])
        whole = select_values(fills, p["whole"])
        shift = choice["shift"][p["surface_labels"]]
        changed = choice["sites"]
        assert np.array_equal(changed, update_mask(p, fills[0], shift)) and np.all(~changed | holes)
        candidate = np.where(changed, fills[0]+shift, surface)
        truth_match = np.where(np.isfinite(gt) & (gt > 0), gt, a["correlation_match"])
        alt_shift = offsets(p, fills, truth_match, frozen_sites=choice["shift"] != 0)[p["surface_labels"]]
        restored = np.where(changed & (fills[0]+alt_shift > 0), fills[0]+alt_shift, surface)
        assert all(np.array_equal(z[~holes], a["initial"][~holes]) and (z > 0).all() for z in (candidate, restored))
        unmatched = evaluated & ~p["anchors"]
        strict = unmatched & (distance_transform_cdt(~p["anchors"], metric="chessboard") > 3) if p["anchors"].any() else unmatched
        subsets = dict(unmatched=unmatched, outside_vote_windows=strict, offset_sites=changed & unmatched)
        for subset, keep in subsets.items():
            for method, estimate in (("current", fills[0]), ("whole", whole), ("surface", surface),
                                     ("offset", candidate), ("reference_offset", restored)):
                rows.append(dict(scene=scene, family=family(scene), method=method, subset=subset,
                                 **measure(gt, fills[0], estimate, keep)))
        event("offset_audit", scene=scene, scored_sites=int(np.count_nonzero(changed & unmatched)))
    dev_core.csvout(run/"per_scene.csv", rows)
    return dict(by_subset={name: summary(rows, name) for name in subsets}, input_sha256=bindings)

