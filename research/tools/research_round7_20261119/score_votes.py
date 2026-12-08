"""Evaluate vote dependence and unseen pixels after every prediction is frozen."""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np
from scipy.spatial import cKDTree

from assets import ASSETS, REFERENCE
from nyu_experiments import panel
from protocol import ROOT, dev_core, document, event, fingerprints
from score import measure, select_values, summary
from stereo_audit import load_arrays, load_reference, read_table
from stereo_experiment import DATASET, disparity_view, read_pfm
from transfer import FILLS, MIN_CELLS, MIN_VOTES, RADIUS, graph_distance, grouped_votes, hole_graph
from votes import POLICIES, SEEDS, SPACING, group_anchors

RANDOM = {"window_random": [f"window_random_{i}" for i in range(len(SEEDS))],
          "random6": [f"random6_{i}" for i in range(len(SEEDS))]}
TOLERANCE = 1.5


def reference(scene, mode, shape):
    if mode == "train":
        y, _ = load_reference(scene)
        return y, None
    pixels = read_pfm(ASSETS/scene/REFERENCE).squeeze()
    assert pixels.shape == tuple(s*4 for s in shape)
    sampled = pixels[1::4, 1::4]/4
    # The central four full-resolution pixels must agree within 1.5 scaled pixels.
    center = np.stack([pixels[y::4, x::4] for y in (1,2) for x in (1,2)])
    valid = np.isfinite(center).all(axis=0) & (center > 0).all(axis=0)
    core_span = np.max(np.where(np.isfinite(center), center, 0), axis=0)-np.min(
        np.where(np.isfinite(center), center, 0), axis=0)
    return sampled, valid & (core_span <= 6.)


def paired_error(scene, labels, anchors, bad, group_mode):
    rows = []
    for group, points in group_anchors(labels, anchors):
        if len(points) < 4:
            continue
        coords = np.column_stack(np.divmod(points, labels.shape[1]))
        distance, close = cKDTree(coords).query(coords, k=2, p=np.inf)
        lower, upper = coords.min(axis=0), coords.max(axis=0)
        far = np.max(np.maximum(coords-lower, upper-coords), axis=1)
        comparable = (distance[:,1] <= 3) & (far >= SPACING)
        ii = np.flatnonzero(comparable)
        if not len(ii):
            continue
        axis = np.argmax(np.maximum(coords-lower, upper-coords), axis=1)
        left_end = np.argmin(coords, axis=0)
        right_end = np.argmax(coords, axis=0)
        leftwards = (coords-lower)[np.arange(len(points)), axis] >= (upper-coords)[np.arange(len(points)), axis]
        remote = np.where(leftwards, left_end[axis], right_end[axis])
        err = bad.ravel()[points]
        a = err[ii]
        b_close = err[close[ii, 1]]
        b_far = err[remote[ii]]
        total_bad = int(err.sum())
        rows.append(dict(scene=scene, mode=group_mode, component=group, labelled_votes=len(points), wrong_votes=total_bad,
                         compared=len(ii), near_both_wrong=int(np.count_nonzero(a & b_close)),
                         far_both_wrong=int(np.count_nonzero(a & b_far)),
                         first_wrong=int(a.sum()),
                         near_partner_wrong=int(b_close.sum()), far_partner_wrong=int(b_far.sum()),
                         within_component_shuffle_expected=len(ii)*total_bad*(total_bad-1)/(len(points)*(len(points)-1))))
    return rows


def average_replicates(rows):
    grouped = defaultdict(list)
    for row in rows:
        for name, labels in RANDOM.items():
            if row["method"] in labels:
                grouped[row["scene"], row["mode"], row["subset"], name].append(row)
                break
    averaged = []
    for (scene, mode, subset, name), data in grouped.items():
        assert len(data) == len(SEEDS)
        values = {key: float(np.mean([row[key] for row in data])) if data[0][key] is not None else None
                  for key in ("edited", "mae", "bad3", "delta_mae", "new_bad3", "fixed_bad3")}
        averaged.append(dict(scene=scene, family=data[0]["family"], mode=mode, subset=subset,
                             method=name, pixels=data[0]["pixels"], **values))
    return rows+averaged


def summarize_votes(rows):
    fields = ["votes", "labelled_votes", "correct_votes"]
    names = sorted({r["method"] for r in rows if not any(r["method"] in v for v in RANDOM.values())})
    result = {}
    for mode in ("whole", "surface"):
        result[mode] = {}
        for name in (*names, *RANDOM):
            source = [r for r in rows if r["mode"] == mode and r["method"] in RANDOM.get(name, (name,))]
            if not source:
                continue
            divisor = len(SEEDS) if name in RANDOM else 1
            counts = {k: sum(r[k] for r in source)/divisor for k in fields}
            counts["precision"] = counts["correct_votes"]/counts["labelled_votes"] if counts["labelled_votes"] else None
            result[mode][name] = counts
    return result


def combine_pairs(rows):
    output = {}
    for mode in ("whole", "surface"):
        use = [r for r in rows if r["mode"] == mode]
        counts = {k:sum(r[k] for r in use) for k in ("compared", "first_wrong", "near_both_wrong", "far_both_wrong",
                                                   "near_partner_wrong", "far_partner_wrong",
                                                   "within_component_shuffle_expected")}
        counts["components"] = len(use)
        if counts["compared"]:
            counts.update(near_both_rate=counts["near_both_wrong"]/counts["compared"],
                          far_both_rate=counts["far_both_wrong"]/counts["compared"],
                          shuffle_both_rate=counts["within_component_shuffle_expected"]/counts["compared"],
                          near_wrong_given_first_wrong=counts["near_both_wrong"]/max(counts["first_wrong"], 1),
                          far_wrong_given_first_wrong=counts["far_both_wrong"]/max(counts["first_wrong"], 1))
        output[mode] = counts
    return output


def describe_pipes(record, votes, gt, truth, fills):
    component = record["whole_labels"] == 271
    selected = component & record["anchors"]
    both = selected & record["window_agree"]
    positions = np.column_stack(np.nonzero(selected))
    return dict(original_votes=int(selected.sum()), joint_votes=int(both.sum()),
                original_correct=int(np.count_nonzero(selected & truth & (abs(record["match"]-gt) <= TOLERANCE))),
                joint_correct=int(np.count_nonzero(both & truth & (abs(record["match"]-gt) <= TOLERANCE))),
                rows_and_columns=positions, old_match=record["match"][selected], large_window_match=record["large_match"][selected],
                reference=gt[selected], unvoted_pixels=int((component & truth & ~record["anchors"]).sum()),
                methods={name: measure(gt, fills[0], select_values(fills, votes[index]),
                                       component & truth & ~record["anchors"])
                         for index, name in enumerate(POLICIES[:4])})


def changed_components(scene, record, maps, truth, target, y, fills):
    rows = []
    labels = record["whole_labels"]
    changed = target & (maps["original"] != fills[0])
    counts = np.bincount(labels[changed], minlength=int(labels.max())+1)
    for group in np.flatnonzero(counts >= 32):
        mask = target & (labels == group)
        if mask.sum() < 64:
            continue
        original_voters = (labels == group) & record["anchors"]
        accepted = original_voters & truth
        row = dict(scene=scene, component=int(group), pixels=int(mask.sum()), matching_votes=int(original_voters.sum()),
                   correct_votes=int(np.count_nonzero(accepted & (abs(record["match"]-y) <= TOLERANCE))))
        for name in ("original", "window", "spaced6", "top6"):
            data = measure(y, fills[0], maps[name], mask)
            row.update({f"{name}_{k}": data[k] for k in ("delta_mae", "edited", "new_bad3")})
        rows.append(row)
    return rows


def evidence(run, example, saved, mode, cohort):
    name, comp = example["scene"], example["component"]
    directory = ASSETS/name if cohort == "mobile" else DATASET/"data"/name
    bgr = cv2.imread(str(directory/"im0.png"))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    shape = saved["anchors"].shape
    if rgb.shape[:2] != shape:
        rgb = cv2.resize(rgb, shape[::-1], interpolation=cv2.INTER_AREA)
    y, _ = reference(name, cohort, shape)
    fills = np.stack([saved[f"fill_{f}"] for f in FILLS])
    original, checked = [select_values(fills, selection) for selection in saved[f"{mode}_choices"][:2]]
    region = saved["whole_labels"] == comp
    anchors = saved["anchors"] & region
    ys, xs = np.nonzero(region)
    rect = np.s_[max(0, ys.min()-13):ys.max()+14, max(0, xs.min()-20):xs.max()+21]
    view = rgb.copy()
    view[anchors] = (241, 139, 65)
    view[saved["window_agree"] & region] = (57, 225, 214)
    ref = y[rect]
    valid = np.isfinite(ref) & (ref > 0)
    lo, hi = np.quantile(ref[valid], [.02, .98])
    maps = [disparity_view(np.where(np.isfinite(im[rect]), im[rect], lo), lo, hi)
            for im in (fills[0], original, checked, y)]
    maps[-1][~valid] = 0
    images = [rgb[rect], view[rect], *maps]
    height, width = images[0].shape[:2]
    scale = min(4, 520/max(height, width))
    size = (max(212, int(width*scale)), int(height*scale))
    images = [cv2.resize(image, size, interpolation=cv2.INTER_NEAREST) for image in images]
    panel(run/f"{name}_hole_{comp}.png", images,
          ["Left RGB", "Votes / cross-checked", "Continuous fill", "Original voting", "Two windows", "Reference"])


def diagnostic_choices(saved, fills, gt, target, mode, bgr=None):
    anchors = saved["anchors"]
    groups = saved[f"{mode}_labels"]
    observed = np.isfinite(gt) & (gt > 0)
    match = np.where(observed, gt, saved["match"])
    winner, count, cells = grouped_votes(groups, anchors, match, fills)
    eligible = (count[groups] >= MIN_VOTES) & (cells[groups] >= MIN_CELLS) & ~anchors
    if mode == "surface":
        graph = hole_graph(groups > 0, bgr, fills[1])
        eligible &= graph_distance(graph, anchors, groups > 0, limit=RADIUS) <= RADIUS
    fitting = target & eligible
    loss = np.stack([np.bincount(groups[fitting], weights=abs(f[fitting].astype(float)-gt[fitting]),
                                minlength=len(winner)) for f in fills])
    best = loss.argmin(axis=0)
    return select_values(fills, np.where(eligible, winner[groups], 0)), select_values(
        fills, np.where(eligible, best[groups], 0)), eligible


def traproom_details(saved, gt, target, estimates):
    zone = saved["whole_labels"] == 58
    fits = zone & saved["anchors"] & np.isfinite(gt) & (gt > 0)
    focus = zone & target
    return dict(component=58, labelled_votes=int(fits.sum()),
                correct_votes=int((fits & (abs(saved["match"]-gt) <= TOLERANCE)).sum()),
                original_votes=saved["match"][fits], reference_votes=gt[fits],
                vote_scores={key:measure(gt, estimates["current"], estimate, fits) for key, estimate in estimates.items()},
                target_scores={key:measure(gt, estimates["current"], estimate, focus) for key, estimate in estimates.items()})


def evaluate(run, cohort, prediction, fifth, sixth, assets):
    assert document(prediction/"run.json")["status"] == "completed"
    predicted = document(prediction/"result.json")
    files = sorted((prediction/"arrays").glob("*.npz"))
    reference_receipt = (fifth/"stereo-inputs-002" if cohort == "train" else assets)/"result.json"
    expected = document(reference_receipt)
    if cohort == "train":
        refs = [DATASET/"gt"/p.stem/name for p in files for name in ("disp0GT.pfm", "mask0nocc.png")]
        current_reference = expected["input_sha256"]
    else:
        refs = [ASSETS/p.stem/REFERENCE for p in files]
        current_reference = expected["assets_sha256"]
    previous_numbers = [sixth/"score-003/per_scene.csv"] if cohort == "train" else []
    left_files = [(ASSETS/p.stem if cohort == "mobile" else DATASET/"data"/p.stem)/"im0.png" for p in files]
    hashes = fingerprints([prediction/"result.json", prediction/"run.json", reference_receipt, *refs,
                           *files, *previous_numbers, *left_files])
    assert all(hashes[name] == digest for name, digest in predicted["array_sha256"].items())
    assert all(hashes[p.relative_to(ROOT).as_posix()] == predicted["input_sha256"][p.relative_to(ROOT).as_posix()]
               for p in left_files)
    assert all(hashes[p.relative_to(ROOT).as_posix()] == current_reference[p.relative_to(ROOT).as_posix()] for p in refs)
    scene_identity = {s["scene"]:s["family"] for s in predicted["scenes"]}
    rows, vrows, pairs, components, diagnostics = [], [], [], [], []
    pipes, traproom = None, None
    for f, left_path in zip(files, left_files, strict=True):
        name = f.stem
        saved = load_arrays(f)
        all_anchors = saved["anchors"]
        gt, stable_reference = reference(name, cohort, all_anchors.shape)
        holes = saved["whole_labels"] > 0
        known = np.isfinite(gt) & (gt > 0)
        truth = holes & known
        accepts = truth & all_anchors
        bad = np.abs(saved["match"]-gt) > TOLERANCE
        fills = np.stack([saved[f"fill_{k}"] for k in FILLS])
        match_fits = np.count_nonzero(accepts & ~bad)
        fits = dict(scene=name, family=scene_identity[name])
        inner7 = cv2.dilate(all_anchors.astype(np.uint8), np.ones((7,7), np.uint8)) > 0
        inner11 = cv2.dilate(all_anchors.astype(np.uint8), np.ones((11,11), np.uint8)) > 0
        subsets = dict(all_holes=truth, unmatched=truth & ~all_anchors,
                       outside_7=truth & ~inner7, outside_11=truth & ~inner11)
        if stable_reference is not None:
            subsets["outside_11_stable_reference"] = subsets["outside_11"] & stable_reference
        bgr = cv2.imread(str(left_path))
        if bgr.shape[:2] != gt.shape:
            bgr = cv2.resize(bgr, gt.shape[::-1], interpolation=cv2.INTER_AREA)
        strict = subsets["outside_11"]
        for mode in ("whole", "surface"):
            support = dict(zip(POLICIES, saved[f"{mode}_supports"], strict=True))
            choices = dict(zip(POLICIES, saved[f"{mode}_choices"], strict=True))
            assert np.array_equal(support["original"], all_anchors)
            assert np.array_equal(support["window"], saved["window_agree"])
            maps = {method: select_values(fills, chosen) for method, chosen in choices.items()}
            maps.update(current=fills[0], simple=fills[1], residual=fills[2],
                        pointwise=select_values(fills, saved["pointwise"]))
            diagnostic, oracle, eligible = diagnostic_choices(saved, fills, gt, strict, mode, bgr)
            changed = maps["original"] != fills[0]
            assert np.all(~(strict & changed) | eligible)
            maps.update(reference_vote=diagnostic, target_oracle=oracle)
            diagnostics.append(dict(**fits, mode=mode, total=int(strict.sum()), eligible=int((strict & eligible).sum()),
                                    changed=int((strict & changed).sum())))
            for method, vote in support.items():
                vrows.append(dict(**fits, mode=mode, method=method, votes=int(vote.sum()),
                                  labelled_votes=int((vote & truth).sum()), correct_votes=int((vote & truth & ~bad).sum())))
            score_masks = dict(**subsets, vote_eligible=strict & eligible)
            for subset, target in score_masks.items():
                for method, estimate in maps.items():
                    assert np.array_equal(estimate[~holes], saved["initial"][~holes])
                    rows.append(dict(**fits, mode=mode, subset=subset, method=method,
                                     **measure(gt, fills[0], estimate, target)))
            pairs.extend(paired_error(name, saved[f"{mode}_labels"], accepts, bad, mode))
            if mode == "whole":
                components.extend(changed_components(name, saved, maps, known, subsets["outside_11"], gt, fills))
                if cohort == "mobile" and name == "traproom1":
                    names = ("current", "simple", "residual", "original", "window", "reference_vote", "target_oracle")
                    traproom = traproom_details(saved, gt, strict, {key:maps[key] for key in names})
        if cohort == "train" and name == "Pipes":
            pipes = describe_pipes(saved, saved["whole_choices"], gt, truth, fills)
        event("votes_scored", scene=name, holes=int(truth.sum()), votes=int(accepts.sum()), correct=int(match_fits),
              outside_11=int(subsets["outside_11"].sum()))
    all_rows = average_replicates(rows)
    dev_core.csvout(run/"per_scene.csv", all_rows)
    dev_core.csvout(run/"vote_counts.csv", vrows)
    dev_core.csvout(run/"pair_errors.csv", pairs)
    dev_core.csvout(run/"per_hole.csv", components)
    dev_core.csvout(run/"eligible_coverage.csv", diagnostics)
    results = {mode: {subset: summary([r for r in all_rows if r["mode"] == mode], subset) for subset in score_masks}
               for mode in ("whole", "surface")}
    mismatched = {entry["scene"] for entry in predicted["scenes"] if not entry.get("calibration_dimensions_match", True)}
    sensitivity = {mode: summary([r for r in all_rows if r["mode"] == mode and r["scene"] not in mismatched],
                                 "outside_11") for mode in ("whole", "surface")} if mismatched else {}
    examples = []
    improved = [r for r in components if r["original_delta_mae"] > .02 and r["window_delta_mae"] < r["original_delta_mae"]-.02]
    harmed = [r for r in components if r["original_delta_mae"] < -.02 and r["window_delta_mae"] > r["original_delta_mae"]+.02]
    for candidate, direction in ((improved, 1), (harmed, -1)):
        if candidate:
            sample = max(candidate, key=lambda r: direction*(r["original_delta_mae"]-r["window_delta_mae"]))
            evidence(run, sample, load_arrays(prediction/"arrays"/f"{sample['scene']}.npz"), "whole", cohort)
            examples.append(sample)
    if pipes is not None:
        dev_core.dump(run/"pipes_271.json", pipes)
        old_rows = {(r["scene"], r["subset"], r["method"]): r for r in read_table(sixth/"score-003/per_scene.csv")}
        old_scores_hash = document(sixth/"DELIVERY_QA.json")["published_sha256"]
        assert all(hashes[f.relative_to(ROOT).as_posix()] == old_scores_hash[f.relative_to(ROOT).as_posix()]
                   for f in previous_numbers)
        for row in rows:
            if row["method"] == "original" and row["subset"] in ("all_holes", "outside_7"):
                scope = "all_holes" if row["subset"] == "all_holes" else "outside_vote_windows"
                relevant = old_rows[row["scene"], scope, row["mode"]]
                assert abs(row["mae"]-float(relevant["mae"])) < 1e-8
    if traproom is not None:
        dev_core.dump(run/"traproom_58.json", traproom)
    return dict(cohort=cohort, scenes=len(files), families=len(set(scene_identity.values())), by_scope=results,
                dimensions_sensitivity=sensitivity, mismatched_calibration_dimensions=sorted(mismatched),
                votes=summarize_votes(vrows), matched_pairs=combine_pairs(pairs), examples=examples, input_sha256=hashes)

