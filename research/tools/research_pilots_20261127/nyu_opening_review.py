"""Recount the measured-depth comparisons and equalize RGB texture across sites."""

from collections import defaultdict
from pathlib import Path
import os
import sys

import h5py
import numpy as np

from nyu import CHECKPOINT, REPOSITORY, inference
from nyu_opening import CAMERAS, LOCATIONS, OPERATIONS, REGIONS, cut, edit_patch, edge_weight, reference_valid
from nyu_residual_verify import check_receipt, rows
from pilot_io import ROOT, dev_core, document, run
from protocol import CI, DATA, array_digest


OUT = ROOT / "outputs/part3/research-pilots-20261127"
SPEC = Path(__file__).with_name("nyu_opening_review_spec.json")


def index(rows_, fields):
    values = {tuple(row[k] for k in fields): row for row in rows_}
    assert len(values) == len(rows_)
    return values


def controlled_edit(rgb, source, target, cfg):
    src, dst = cut(source), cut(target)
    a, b = rgb[src], rgb[dst]
    assert a.shape == b.shape
    alpha = edge_weight(a.shape[:2], cfg["feather_px"])[..., None]
    after = rgb.copy()
    after[dst] = np.rint(b + alpha * (a.astype(np.float32) - b)).astype(np.uint8)
    inset = cfg["scored_patch_inset_px"]
    assert np.array_equal(after[cut(source, inset)], after[cut(target, inset)])
    assert np.any(after[dst] != b)
    return after


def verify_region_scores(current, rgb, raw, case, cfg, ledger, edits):
    i = str(case["id"])
    y, x = np.indices(raw.shape)
    valid = reference_valid(raw, cfg)
    support = np.zeros_like(valid)
    support[CI] = True
    remote = support.copy()
    inset = cfg["scored_patch_inset_px"]
    margin = cfg["remote_margin_px"]
    masks = {}
    for region in REGIONS:
        x0, y0, x1, y1 = case[region]
        masks[region] = valid & (x >= x0 + inset) & (x < x1 - inset) & (y >= y0 + inset) & (y < y1 - inset)
        remote &= (x < x0 - margin) | (x >= x1 + margin) | (y < y0 - margin) | (y >= y1 + margin)
    masks["remote"] = valid & remote
    assert all(np.count_nonzero(masks[name]) > 0 for name in masks)
    for region, operation in edits:
        altered, detail = edit_patch(rgb, case[region], operation, cfg)
        record = edits[region, operation]
        assert record["patch_sha256"] == array_digest(altered)
        assert int(record["edited_rgb_pixels"]) == np.count_nonzero(np.any(altered != rgb, axis=2))
        assert np.any(altered != rgb)
        assert np.all((altered == rgb).all(axis=2)[masks["remote"]])
        assert np.all((altered == rgb).all(axis=2)[masks["near"]])
        for label, value in detail.items():
            np.testing.assert_allclose(value, float(record[label]), rtol=1e-7, atol=1e-9)
    verified = 0
    for key, saved in ledger.items():
        camera, location, operation, region = key
        ident = f"{camera}_original" if location == "none" else f"{camera}_{location}_{operation}"
        mask = masks[region]
        d = raw[mask].astype(np.float64)
        u = current[ident][mask].astype(np.float64)
        base = current[f"{camera}_original"][mask].astype(np.float64)
        expect = (np.median(d), np.median(u), np.mean(u / d - 1), np.mean(abs(u / d - 1)), np.mean(u - d),
                  np.median(np.log(u) - np.log(base)))
        columns = ("reference_m", "estimate_m", "signed_relative_mean", "abs_relative_mean", "signed_error_m", "median_log_shift")
        np.testing.assert_allclose(expect, [float(saved[k]) for k in columns], rtol=2e-9, atol=1e-12)
        assert int(saved["points"]) == int(mask.sum()) and saved["image_id"] == i
        verified += 1
    return verified, masks


def lookup_values(ledger, camera, loc, variant):
    return {k: ledger[camera, loc, variant, k] for k in (*REGIONS, "remote")}


def median_gap(record, field, denominator="near"):
    return np.log(float(record["opening"][field]) / float(record[denominator][field]))


def drift(record, region):
    return np.expm1(float(record[region]["median_log_shift"]) - float(record["remote"]["median_log_shift"]))


def opening_effects(case, ledger, edits, cfg):
    sample = dict(image_id=case["id"], type=case["type"])
    output, baseline = [], []
    for camera in (*CAMERAS, "nominal", "calibrated"):
        original = lookup_values(ledger, camera, "none", "original")
        truth = median_gap(original, "reference_m")
        gap = median_gap(original, "estimate_m")
        baseline.append(dict(**sample, camera=camera, true_log_gap=truth, predicted_log_gap=gap,
                             original_far_m=float(original["opening"]["estimate_m"]),
                             original_near_m=float(original["near"]["estimate_m"]),
                             far_reference_m=float(original["opening"]["reference_m"]),
                             near_reference_m=float(original["near"]["reference_m"]),
                             opening_signed_relative=float(original["opening"]["signed_relative_mean"]),
                             opening_abs_relative=float(original["opening"]["abs_relative_mean"])))
        if camera not in CAMERAS:
            continue
        for operation in OPERATIONS:
            opening = lookup_values(ledger, camera, "opening", operation)
            wall = lookup_values(ledger, camera, "wall", operation)
            new_gap = median_gap(opening, "estimate_m")
            wall_gap = median_gap(wall, "estimate_m")
            opening_dose = float(edits["opening", operation]["luma_change_core"])
            wall_dose = float(edits["wall", operation]["luma_change_core"])
            matched = (min(abs(opening_dose), abs(wall_dose)) >= cfg["matched_brightness_minimum_shift_srgb"]
                       and abs(opening_dose - wall_dose) <= cfg["matched_brightness_max_dose_difference_srgb"])
            output.append(dict(**sample, camera=camera, operation=operation, actual_log_gap=truth, initial_log_gap=gap,
                               final_log_gap=new_gap, edited_log_gap_change=new_gap - gap, wall_edit_log_gap_change=wall_gap - gap,
                               edited_opening_m=float(opening["opening"]["estimate_m"]),
                               opening_effect=drift(opening, "opening"), wall_effect=drift(wall, "wall"),
                               nearby_wall_effect=drift(opening, "near"),
                               opening_global_shift=float(opening["remote"]["median_log_shift"]),
                               far_absolute_relative_after=float(opening["opening"]["abs_relative_mean"]),
                               luma_change_opening=opening_dose, luma_change_wall=wall_dose, matched_brightness=matched))
    return output, baseline


def context_scores(model, rgb, case, source, masks, sensor, cfg):
    K = source["auto_original_returned_K"]
    original = source["fixed_original"]
    values = {
        "original": (rgb, original),
        "paint_opening_like_wall": (controlled_edit(rgb, case["wall"], case["opening"], cfg), None),
        "paint_wall_like_opening": (controlled_edit(rgb, case["opening"], case["wall"], cfg), None),
    }
    truth = {region: np.median(sensor[masks[region]]) for region in REGIONS}
    scores, predictions = [], {}
    for name, (image, baseline) in values.items():
        if baseline is None:
            depth, _ = inference(model, image, K)
            predictions[name] = depth
        else:
            depth = baseline
        estimated = {region: np.median(depth[masks[region]]) for region in REGIONS}
        scores.append(dict(image_id=case["id"], type=case["type"], context=name, image_sha256=array_digest(image),
                           measured_opening_m=truth["opening"], measured_wall_m=truth["wall"],
                           predicted_opening_m=estimated["opening"], predicted_wall_m=estimated["wall"],
                           predicted_near_m=estimated["near"],
                           actual_log_gap=np.log(truth["opening"] / truth["wall"]),
                           predicted_log_gap=np.log(estimated["opening"] / estimated["wall"])))
    return scores, predictions, {k: v[0] for k, v in values.items()}


def average(values, cfg):
    if not len(values):
        return None
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    a = np.array(values, dtype=np.float64)
    indices = rng.integers(0, len(a), (cfg["bootstrap_repetitions"], len(a)))
    return dict(n=len(a), mean=a.mean(), median=np.median(a), min=a.min(), max=a.max(),
                interval=np.quantile(a[indices].mean(axis=1), [.025, .975]))


def summarize(effects, baseline, context, cfg):
    operations, selection, copies = [], [], []
    for camera in CAMERAS:
        tested = [r for r in effects if r["camera"] == camera]
        for operation in OPERATIONS:
            for group in ("all", "no_window", "brightness_matched"):
                selected = [r for r in tested if r["operation"] == operation and
                            (group == "all" or (group == "no_window" and r["type"] == "interior") or
                             (group == "brightness_matched" and r["matched_brightness"]))]
                if not selected:
                    continue
                operations.append(dict(camera=camera, operation=operation, group=group, scenes=len(selected),
                                       log_gap_change=average([r["edited_log_gap_change"] for r in selected], cfg),
                                       absolute_opening_response=average([abs(r["opening_effect"]) for r in selected], cfg),
                                       absolute_wall_response=average([abs(r["wall_effect"]) for r in selected], cfg),
                                       opening_minus_wall_response=average([abs(r["opening_effect"]) - abs(r["wall_effect"]) for r in selected], cfg),
                                       more_responsive_openings=sum(abs(r["opening_effect"]) > abs(r["wall_effect"]) for r in selected)))
        for r in (q for q in baseline if q["camera"] == camera):
            options = {item["operation"]: item["final_log_gap"] for item in tested if item["image_id"] == r["image_id"]}
            options["original"] = r["predicted_log_gap"]
            ref = r["true_log_gap"]
            best = min(options, key=lambda name: abs(options[name] - ref))
            selection.append(dict(image_id=r["image_id"], camera=camera, best_after_review=best,
                                  reference_gap=ref, initial_gap=r["predicted_log_gap"], best_gap=options[best],
                                  initial_gap_abs_error=abs(r["predicted_log_gap"] - ref),
                                  best_gap_abs_error=abs(options[best] - ref)))
    original = {r["image_id"]: r["predicted_log_gap"] for r in context if r["context"] == "original"}
    for arm in ("original", "paint_opening_like_wall", "paint_wall_like_opening"):
        selected = [r for r in context if r["context"] == arm]
        copies.append(dict(context=arm, scenes=len(selected), openings_estimated_farther=sum(r["predicted_log_gap"] > 0 for r in selected),
                           actual_log_gap=average([r["actual_log_gap"] for r in selected], cfg),
                           predicted_log_gap=average([r["predicted_log_gap"] for r in selected], cfg),
                           log_gap_change=average([r["predicted_log_gap"] - original[r["image_id"]] for r in selected], cfg),
                           fraction_of_original_mean_log_gap=np.mean([r["predicted_log_gap"] for r in selected]) / np.mean(list(original.values()))))
    return operations, selection, copies


def draw(folder, baseline, context, example):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fixed = [r for r in baseline if r["camera"] == "fixed"]
    fig, ax = plt.subplots(figsize=(6.4, 5.1), constrained_layout=True)
    ax.plot([0, 1.55], [0, 1.55], "--", lw=1.2, color="#6b7475", label="Measure matches estimate")
    ax.plot([0, 1.55], [0, .775], ":", lw=1.2, color="#8c8d8c", label="Half measured log-depth gap")
    styles = [("original", "Original ROI appearance", "o", "#267696"),
              ("paint_opening_like_wall", "Opening uses wall RGB", "+", "#ce6c32"),
              ("paint_wall_like_opening", "Wall uses opening RGB", "x", "#468556")]
    for name, label, style, hue in styles:
        subset = [r for r in context if r["context"] == name]
        ax.scatter([r["actual_log_gap"] for r in subset], [r["predicted_log_gap"] for r in subset], s=29, marker=style,
                   color=hue, label=label, alpha=.82)
    ax.set(xlabel="Measured opening-to-wall log-depth gap", ylabel="Predicted log-depth gap",
           title=f"Matched RGB in an opening and on a wall ({len(fixed)} scenes)", xlim=(0, 1.55), ylim=(0, 1.55))
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.savefig(folder / "opening-context.png", dpi=170)
    plt.close(fig)

    case, images = example
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    labels = [("original", "Original"), ("paint_opening_like_wall", "Wall RGB inside opening"),
              ("paint_wall_like_opening", "Opening RGB on wall")]
    lookup = {(r["image_id"], r["context"]): r for r in context}
    for ax, (name, label) in zip(axes, labels, strict=True):
        row = lookup[case["id"], name]
        ax.imshow(images[name])
        for region, color in (("opening", "#ffe442"), ("wall", "#ff81ce")):
            x0, y0, x1, y1 = case[region]
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, linewidth=1.5, edgecolor=color, fill=False))
        ax.set_title(f"{label}\n{row['predicted_opening_m']:.2f} m (opening), {row['predicted_wall_m']:.2f} m (wall)", fontsize=9)
        ax.axis("off")
    fig.savefig(folder / "same-rgb-example.png", dpi=170)
    plt.close(fig)


def main(specification=SPEC, stage="nyu-opening-review"):
    options = document(specification)[stage]
    input_stage = options.get("input_stage", "nyu-opening")
    prior = OUT / f"{input_stage}-{options['main_attempt']:03d}"
    receipt = check_receipt(prior)
    frozen = prior / "source_snapshot" / options.get("input_spec", "nyu_opening_spec.json")
    cfg = document(frozen)[input_stage]
    boxes = {r["id"]: r for r in cfg["cases"]}
    ledger, edits = defaultdict(list), defaultdict(list)
    for row in rows(prior / "regions.csv"):
        ledger[int(row["image_id"])].append(row)
    for row in rows(prior / "edits.csv"):
        edits[int(row["image_id"])].append(row)
    files = [prior / "run.json", frozen, DATA, CHECKPOINT / "config.json", CHECKPOINT / "model.safetensors",
             *(ROOT / p for p in receipt["output_sha256"])]
    sources = [Path(sys.modules[name].__file__) for name in ("nyu", "nyu_opening", "nyu_residual_verify", "protocol")]
    with run(stage, Path(__file__), files, sources, specification) as (folder, options):
        bound = document(folder / "run.json")["input_sha256"]
        assert all(bound[name] == value for name, value in receipt["input_sha256"].items() if name in bound)
        os.environ["HF_HUB_OFFLINE"] = "1"
        sys.path.insert(0, str(REPOSITORY))
        from unidepth.models import UniDepthV2

        model = UniDepthV2.from_pretrained(str(CHECKPOINT)).cuda().eval()
        effects, baseline, context, verified = [], [], [], 0
        maps, illustration = {}, None
        with h5py.File(DATA, "r") as data:
            for i, case in boxes.items():
                table = index(ledger[i], ("camera", "location", "operation", "region"))
                edit = index(edits[i], ("location", "operation"))
                rgb = data["images"][i].transpose(2, 1, 0)
                sensor = data["rawDepths"][i].T
                with np.load(prior / f"{i:04}.npz", allow_pickle=False) as original:
                    count, mask = verify_region_scores(original, rgb, sensor, case, cfg, table, edit)
                    score, arrays, images = context_scores(model, rgb, case, original, mask, sensor, cfg)
                verified += count
                case_effects, case_baseline = opening_effects(case, table, edit, cfg)
                effects.extend(case_effects)
                baseline.extend(case_baseline)
                context.extend(score)
                maps.update({f"{i:04}_{k}": v for k, v in arrays.items()})
                if i == options["illustration_id"]:
                    illustration = (case, images)
        assert verified == sum(map(len, ledger.values()))
        assert illustration is not None
        operations, selection, copies = summarize(effects, baseline, context, cfg)
        draw(folder, baseline, context, illustration)
        np.savez_compressed(folder / "same-rgb-depths.npz", **maps)
        for name, table in (("effects", effects), ("baseline-gaps", baseline), ("same-rgb-context", context), ("best-edit", selection)):
            dev_core.csvout(folder / f"{name}.csv", table)
        dev_core.dump(folder / "result.json", dict(scenes=len(boxes), replayed_region_scores=verified,
                      edited_images_recreated=sum(map(len, edits.values())), equal_rgb_copies=len(maps), operations=operations,
                      copy_context=copies, baseline=baseline, best_edit=selection,
                      scope="Different RGB contexts share exactly the same inset source-pixel tile after each copy. "
                            "The score masks and fixed camera are inherited from the main experiment. Location, surrounding "
                            "RGB, and geometric rays differ between the two physical sites."))


if __name__ == "__main__":
    main()
