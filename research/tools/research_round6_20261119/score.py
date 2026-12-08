"""Score frozen transfers on holes whose depth never contributed a vote."""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np
from scipy.ndimage import distance_transform_cdt

from nyu_experiments import panel
from protocol import ROOT, dev_core, document, event, fingerprints
from stereo_audit import load_arrays, load_reference, read_table, reference_groups
from stereo_experiment import DATASET, disparity_view, family
from transfer import FILLS, METHODS, MIN_CELLS, MIN_VOTES, RADIUS, grouped_votes


def select_values(fills, choices):
    return np.take_along_axis(fills, choices[None], axis=0)[0]


def oracle_selections(a, pred, gt, labelled, fills, morphology):
    anchors = pred["anchors"]
    informed_match = np.where(np.isfinite(gt) & (gt > 0), gt, a["correlation_match"])
    labels = pred[f"{morphology}_labels"]
    from_reference, counts, cells = grouped_votes(labels, anchors, informed_match, fills)
    assert np.array_equal(counts, pred[f"{morphology}_counts"])
    assert np.array_equal(cells, pred[f"{morphology}_cells"])
    eligible = (counts[labels] >= MIN_VOTES) & (cells[labels] >= MIN_CELLS)
    if morphology == "surface":
        eligible &= pred["surface_distance"] <= RADIUS
    supported_targets = labelled & eligible & ~anchors
    target_groups = labels[supported_targets]
    errors = np.stack([np.bincount(target_groups, weights=abs(f[supported_targets].astype(float)-gt[supported_targets]),
                                  minlength=len(counts)) for f in fills])
    best_candidate = errors.argmin(axis=0)
    outside = ~anchors & eligible
    return (np.where(outside, from_reference[labels], pred["pointwise"]),
            np.where(outside, best_candidate[labels], pred["pointwise"]))


def measure(y, current, estimate, selected):
    n = int(selected.sum())
    data = dict(pixels=n, edited=int(np.count_nonzero(selected & (current != estimate))))
    if not n:
        return {**data, "mae": None, "bad3": None, "delta_mae": None, "fixed_bad3": 0, "new_bad3": 0}
    source = abs(current[selected].astype(float)-y[selected])
    error = abs(estimate[selected].astype(float)-y[selected])
    return dict(**data, mae=float(error.mean()), bad3=float(np.mean(error > 3)),
                delta_mae=float(np.mean(error-source)),
                fixed_bad3=int(np.count_nonzero((error <= 3) & (source > 3))),
                new_bad3=int(np.count_nonzero((error > 3) & (source <= 3))))


def summary(rows, block):
    by_method = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["subset"] == block and row["pixels"]:
            by_method[row["method"]][row["family"]].append(row)
    result = {}
    for method, groups in by_method.items():
        fields = ("mae", "bad3", "delta_mae")
        scores = {f: {key: float(np.mean([r[key] for r in group])) for key in fields}
                  for f, group in sorted(groups.items())}
        delta = {f: value["delta_mae"] for f, value in scores.items()}
        result[method] = {key: float(np.mean([row[key] for row in scores.values()])) for key in fields}
        entries = [r for group in groups.values() for r in group]
        result[method].update(family_delta=delta, improved=sum(v < -1e-6 for v in delta.values()),
                              worsened=sum(v > 1e-6 for v in delta.values()), families=len(groups),
                              pixels=sum(row["pixels"] for row in entries), edited=sum(row["edited"] for row in entries),
                              new_bad3=sum(row["new_bad3"] for row in entries),
                              fixed_bad3=sum(row["fixed_bad3"] for row in entries))
    return result


def region_records(scene, pred, y, mask, fills, estimates):
    rows = []
    labels = pred["whole_labels"]
    counts = np.bincount(labels[mask])
    for component in np.flatnonzero(counts >= 128):
        observed = mask & (labels == component)
        changed = observed & (estimates["whole"] != fills[0])
        if not changed.any():
            continue
        voting = (labels == component) & pred["anchors"]
        r = dict(scene=scene, family=family(scene), component=int(component), pixels=int(counts[component]),
                 votes=int(voting.sum()), cells=int(pred["whole_cells"][component]))
        for method in ("whole", "near_whole", "surface", "surface_truth_vote", "surface_target_oracle"):
            data = measure(y, fills[0], estimates[method], observed)
            r.update({f"{method}_{k}": data[k] for k in ("edited", "delta_mae")})
        rows.append(r)
    return rows


def example(run, example, arrays, predictions):
    scene = example["scene"]
    a, p = [load_arrays(folder/"arrays"/f"{scene}.npz") for folder in (arrays, predictions)]
    y, _ = load_reference(scene)
    rgb = cv2.cvtColor(cv2.imread(str(DATASET/"data"/scene/"im0.png")), cv2.COLOR_BGR2RGB)
    fills = np.stack([a[name] for name in FILLS])
    current = fills[0]
    surface = select_values(fills, p["surface"])
    whole = select_values(fills, p["whole"])
    holes = p["whole_labels"] == example["component"]
    labelled = np.isfinite(y) & (y > 0)
    voting = holes & p["anchors"]
    different = holes & labelled & ~p["anchors"] & (whole != current)
    assert voting.any() and different.any()
    ys, xs = np.nonzero(voting | different)
    rect = np.s_[max(0, ys.min()-20):ys.max()+21, max(0, xs.min()-28):xs.max()+29]
    overlay = rgb.copy()
    error_change = abs(whole[different]-y[different])-abs(current[different]-y[different])
    overlay[different] = np.where((error_change < 0)[:, None], (104, 230, 99), (242, 104, 133))
    overlay = cv2.addWeighted(rgb, .35, overlay, .65, 0)
    overlay[cv2.dilate(voting.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0] = (62, 218, 237)
    z = y[rect]
    present = z[np.isfinite(z) & (z > 0)]
    lo, hi = np.quantile(present, [.02, .98])
    views = [disparity_view(np.where(np.isfinite(q[rect]), q[rect], lo), lo, hi)
             for q in (current, whole, surface, y)]
    views[-1][~np.isfinite(z)] = 0
    enlarged = [cv2.resize(pic, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
                for pic in (rgb[rect], overlay[rect], *views)]
    panel(run/f"{scene}_hole_{example['component']}.png", enlarged,
          ["RGB", "Votes and edits", "Current", "Whole hole", "Boundary-limited", "Reference"])


def evaluate(run, inputs, audit, predictions):
    assert document(predictions/"run.json")["status"] == "completed"
    files = sorted((predictions/"arrays").glob("*.npz"))
    predicted = document(predictions/"result.json")
    previous = document(inputs/"result.json")
    refs = [DATASET/"gt"/path.stem/name for path in files for name in ("disp0GT.pfm", "mask0nocc.png")]
    originals = [inputs/"arrays"/path.name for path in files]
    historical_files = [audit/"result.json", audit/"per_scene_methods.csv"]
    bindings = fingerprints([predictions/"result.json", predictions/"run.json", inputs/"result.json",
                             *historical_files, *files, *refs, *originals])
    for expected in (predicted["array_sha256"], previous["array_sha256"]):
        assert all(bindings[name] == digest for name, digest in expected.items())
    last_qa = document(inputs.parent/"DELIVERY_QA.json")["published_sha256"]
    for file in historical_files:
        name = file.relative_to(ROOT).as_posix()
        assert bindings[name] == last_qa[name]
    assert len(refs) == 30 and all(bindings[reference.relative_to(ROOT).as_posix()] ==
                                   previous["input_sha256"][reference.relative_to(ROOT).as_posix()] for reference in refs)
    historical = {(r["scene"], r["method"]): r for r in read_table(audit/"per_scene_methods.csv")}
    reversals = document(audit/"result.json")["known_continuous_reversals"]
    all_rows, region_rows, metadata = [], [], []
    for path in files:
        scene = path.stem
        p, a = load_arrays(path), load_arrays(inputs/"arrays"/path.name)
        y, mask = load_reference(scene)
        holes, truth, visibility = reference_groups(a["initial"], y, mask)
        fills = np.stack([a[name] for name in FILLS])
        current = fills[0]
        anchors = p["anchors"]
        assert np.all(~anchors | holes) and np.isfinite(fills).all() and (fills > 0).all()
        unmatched = truth & ~anchors
        if anchors.any():
            box_distance = distance_transform_cdt(~anchors, metric="chessboard")
            strict = unmatched & (box_distance > 3)
        else:
            strict = unmatched
        assert not (strict & anchors).any()
        selections = {name: p[name] for name in METHODS}
        for mode in ("whole", "surface"):
            replaced, chosen_from_truth = oracle_selections(a, p, y, truth, fills, mode)
            selections[f"{mode}_truth_vote"] = replaced
            selections[f"{mode}_target_oracle"] = chosen_from_truth
        maps = {name: select_values(fills, choice) for name, choice in selections.items()}
        assert all(np.array_equal(q[~holes], a["initial"][~holes]) for q in maps.values())
        assert np.isclose(float(historical[scene, "restricted_correlation_held_family"]["mae"]),
                          np.mean(abs(maps["pointwise"][truth].astype(float)-y[truth])), atol=1e-8)
        assert all(np.array_equal(maps[name][anchors], maps["pointwise"][anchors]) for name in METHODS)
        surfaces = unmatched & (maps["surface"] != current)
        both_edited = surfaces & (maps["whole"] != current)
        changed_value = both_edited & (maps["whole"] != maps["surface"])
        maps.update(current=current, simple=fills[1], residual=fills[2])
        distances = p["distance"]
        subsets = dict(all_holes=truth, unmatched=unmatched, outside_vote_windows=strict,
                       shared_unmatched=unmatched & visibility["shared"],
                       occluded_unmatched=unmatched & visibility["in_frame_not_shared"],
                       out_of_frame_unmatched=unmatched & visibility["outside_right"],
                       distance_1_to_8=unmatched & (distances <= 8),
                       distance_9_to_24=unmatched & (distances > 8) & (distances <= 24),
                       distance_over_24=unmatched & (distances > 24) & np.isfinite(distances),
                       no_4connected_path=unmatched & ~np.isfinite(distances),
                       surface_selected_sites=surfaces, both_methods_edit=both_edited,
                       both_edit_disagree=changed_value)
        for subset, scope in subsets.items():
            for method, estimate in maps.items():
                all_rows.append(dict(scene=scene, family=family(scene), subset=subset, method=method,
                                     **measure(y, current, estimate, scope)))
        region_rows.extend(region_records(scene, p, y, unmatched, fills, maps))
        metadata.append(dict(scene=scene, family=family(scene), voting_pixels=int(anchors.sum()),
                             labelled_votes=int(np.count_nonzero(anchors & truth)),
                             labelled_correct_votes=int(np.count_nonzero(anchors & truth & (abs(a["correlation_match"]-y) <= 1.5))),
                             labelled_holes=int(truth.sum()), unmatched_labelled=int(unmatched.sum()),
                             labelled_outside_vote_windows=int(strict.sum())))
        event("transfer_score", **metadata[-1])
    dev_core.csvout(run/"per_scene.csv", all_rows)
    dev_core.csvout(run/"per_hole.csv", region_rows)
    dev_core.csvout(run/"support.csv", metadata)
    ranked = [r for r in region_rows if r["surface_edited"] > 0 and r["whole_edited"] >= 32]
    examples = [min(ranked, key=lambda r: r["whole_delta_mae"]), max(ranked, key=lambda r: r["whole_delta_mae"])]
    for row in examples:
        example(run, row, inputs, predictions)
    measurements = {subset: summary(all_rows, subset) for subset in subsets}
    focus = {scene: {r["method"]: r for r in all_rows if r["scene"] == scene and r["subset"] == "all_holes"}
             for scene in reversals}
    return dict(scenes=len(files), families=len({r["family"] for r in metadata}), masks=metadata,
                by_subset=measurements, historical_reversals=focus, examples=examples, input_sha256=bindings)

