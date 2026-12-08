"""Replay frozen thin-foreground cards on the two cached NYUv2 input sizes."""

from collections import defaultdict
from pathlib import Path
import sys

import h5py
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from protocol import CI, DATA, OLD, OLD_INPUTS, calibration, cv_tables
from nyu_card_allocation import QA, ROSTER, csv_rows, frozen_sites
from nyu_cards import card_box, read_scene, strict_masks
from thin_cards import narrow_cross_section


STAGE = "nyu-resolution-card"
OUT = ROOT / "outputs/part3/research-pilots-20261127"
SPEC = Path(__file__).with_name("nyu_resolution_card_spec.json")
DESIGN = OUT / "nyu-precision-resolution-001"
HOLDOUT = OUT / "nyu-resolution-scale-001"
CALIBRATION = OLD / "calibration-risk-003"
VERIFIED = {DESIGN: OUT / "nyu-precision-resolution-verification-001.json",
            HOLDOUT: OUT / "nyu-resolution-scale-verification-001.json"}
FROZEN = HOLDOUT / "frozen-scale.json"
FACTORS = HOLDOUT / "per-image-factors.csv"
ARMS = ("default", "default_strict", "larger", "larger_fixed", "larger_default_scale")
SCALED = ARMS[-2:]
PAIRS = (*((arm, "default") for arm in ARMS[1:]),
         ("larger_fixed", "larger"), ("larger_default_scale", "larger"), ("larger_default_scale", "larger_fixed"))
OCCLUSION = {"narrow_miss": "narrow_pixels", "false_occlusion": "background_pixels", "balanced_error": "balanced_pixels"}
CLICK = {"abs_error_m": "valid_click", "absrel": "valid_click"}


def roster_and_caches():
    frozen = document(FROZEN)
    split = {}
    for key, directory in (("fit_scenes", DESIGN), ("holdout", HOLDOUT)):
        for case in frozen[key]:
            assert case["image_id"] not in split
            split[case["image_id"]] = (case, directory)
    assert not {r["scene"] for r in frozen["fit_scenes"]} & {r["scene"] for r in frozen["holdout"]}

    sites, caches = frozen_sites(), {}
    for site in sites:
        image_id = site["id"]
        case, directory = split[image_id]
        assert case["scene"] == site["scene"] and case["fold"] == site["fold"]
        site["split"] = "holdout" if directory == HOLDOUT else "design"
        caches[image_id] = directory / f"{image_id:04}.npz"
    assert sum(r["split"] == "holdout" for r in sites) == 70
    assert np.isfinite(frozen["factor"]) and frozen["factor"] > 0
    return sites, caches, frozen["factor"]


def dependencies(caches):
    upstream = [path for folder, verification in VERIFIED.items() for path in (folder / "run.json", verification)]
    return [DATA, dev_core.legacy.SPLITS, OLD_INPUTS, ROSTER, QA, FROZEN, FACTORS, *upstream,
            CALIBRATION / "outer_models.json", CALIBRATION / "risk_strict.csv", *caches.values()]


def check_upstream(bound, caches):
    def recorded(path):
        return bound[path.relative_to(ROOT).as_posix()]

    cards = document(QA)
    assert cards["status"] == "passed"
    for path in (DATA, dev_core.legacy.SPLITS, OLD_INPUTS, ROSTER):
        assert recorded(path) == cards["verified_input_sha256"][path.relative_to(ROOT).as_posix()]
    for folder, verification in VERIFIED.items():
        qa = document(verification)
        receipt = document(folder / "run.json")
        assert qa["status"] == "verified" and receipt["status"] == "completed"
        assert qa["receipt_sha256"] == recorded(folder / "run.json")
        reads = [path for path in caches.values() if path.parent == folder]
        reads.extend((FROZEN, FACTORS) if folder == HOLDOUT else ())
        for path in reads:
            assert recorded(path) == receipt["output_sha256"][path.relative_to(ROOT).as_posix()]
        shared_inputs = (DATA, dev_core.legacy.SPLITS, OLD_INPUTS)
        if folder == HOLDOUT:
            shared_inputs += (CALIBRATION / "outer_models.json", CALIBRATION / "risk_strict.csv")
        for path in shared_inputs:
            assert recorded(path) == receipt["input_sha256"][path.relative_to(ROOT).as_posix()]


def load_predictions(path):
    keys = ("default", "larger") if path.parent == HOLDOUT else ("depth_default_amp", "depth_larger_amp")
    with np.load(path, allow_pickle=False) as arrays:
        default, larger = (arrays[key] for key in keys)
    for depth in (default, larger):
        assert depth.shape == (480, 640) and depth.dtype == np.float32
        assert np.isfinite(depth).all() and depth.min() > 0
    return default, larger


def fixed_masks(reference, plane, margin):
    gap = reference.astype(float) - plane
    valid = dev_core.valid_gt(reference)
    front, back = valid & (gap < -margin), valid & (gap > margin)
    narrow = narrow_cross_section(front, back) | narrow_cross_section(front.T, back.T).T
    return narrow, back


def reference_masks(filled, raw, box, plane, cfg):
    if plane is None:
        targets, measured = strict_masks(filled, box), strict_masks(raw, box)
    else:
        targets, measured = (fixed_masks(depth, plane, cfg["fixed_reference_tie_m"]) for depth in (filled, raw))
    return {"filled": targets, "sensor_supported": tuple(a & b for a, b in zip(targets, measured, strict=True))}


def occlusion_score(front, narrow, back, minimum):
    n_narrow, n_back = int(narrow.sum()), int(back.sum())
    missed, false = int((narrow & ~front).sum()), int((back & front).sum())
    miss_rate = missed / n_narrow if n_narrow >= minimum else None
    false_rate = false / n_back if n_back >= minimum else None
    balanced = miss_rate is not None and false_rate is not None
    return dict(narrow_pixels=n_narrow, background_pixels=n_back, narrow_missed_pixels=missed,
                background_false_pixels=false, balanced_pixels=n_narrow + n_back if balanced else 0,
                narrow_miss=miss_rate, false_occlusion=false_rate,
                balanced_error=(miss_rate + false_rate) / 2 if balanced else None)


def click_score(depth, center, reference):
    valid = bool(dev_core.valid_gt(reference[center]))
    z = float(reference[center]) if valid else None
    estimate = float(depth[center])
    return dict(valid_click=int(valid), reference_m=z, prediction_m=estimate,
                abs_error_m=abs(estimate - z) if valid else None,
                absrel=abs(estimate / z - 1.) if valid else None)


def order_check(arm, before, after, original, larger_after, center, factors):
    before_sign = np.sign(before - before[center])
    after_sign = np.sign(after - after[center])
    closed_ties = int(((before_sign != 0) & (after_sign == 0)).sum())
    front_removed = int(((before_sign < 0) & (after_sign == 0)).sum())
    roundoff_ties, mask_changes = None, None
    if arm in SCALED:
        exact = original.astype(float) * factors[arm]
        original_sign = np.sign(original - original[center])
        np.testing.assert_array_equal(np.sign(exact - exact[center]), original_sign)
        assert np.all((before_sign == original_sign) | (before_sign == 0))
        roundoff_ties = int(((original_sign != 0) & (before_sign == 0)).sum())
        mask_changes = int(((after_sign < 0) != (larger_after < larger_after[center])).sum())
    return dict(ties_excluding_click=int((after_sign == 0).sum()) - 1,
                clipping_new_ties=closed_ties if arm != "default_strict" else None,
                clipping_front_to_tie=front_removed if arm != "default_strict" else None,
                float32_scale_new_ties=roundoff_ties, click_mask_changes_vs_larger=mask_changes)


def replay(sites, caches, fixed, cfg):
    per_image = {int(r["image_id"]): r for r in csv_rows(FACTORS)}
    _, _, _, models, _ = cv_tables()
    grouped = defaultdict(list)
    for site in sites:
        grouped[site["id"]].append(site)

    scores, clicks, orders, factors = [], [], [], []
    with h5py.File(DATA, "r") as source:
        for image_id, points in grouped.items():
            rgb, gt, sensor = read_scene(source, image_id)
            default, large = load_predictions(caches[image_id])
            paired = float(np.exp(np.mean(np.log(default[CI].astype(float)) - np.log(large[CI].astype(float)))))
            if image_id in per_image:
                np.testing.assert_allclose(paired, float(per_image[image_id]["paired_factor"]), rtol=0, atol=1e-12)
            model = models[str(points[0]["fold"])]["risk_strict"]
            strict = calibration.apply(default, model, rgb if model.get("requires_rgb") else None)
            scale = dict(zip(SCALED, (fixed, paired), strict=True))
            maps = {"default": default, "default_strict": strict, "larger": large,
                    **{arm: large * multiplier for arm, multiplier in scale.items()}}
            factors.append(dict(id=image_id, scene=points[0]["scene"], split=points[0]["split"],
                                fixed_factor=fixed, paired_factor=paired))
            for site in points:
                x, y, w, h = card_box(site["x"], site["y"])
                region = np.s_[y:y + h, x:x + w]
                assert CI[0].start <= y < y + h <= CI[0].stop and CI[1].start <= x < x + w <= CI[1].stop
                center = (h // 2, w // 2)
                filled, raw = gt[region], sensor[region]
                before = {arm: depth[region] for arm, depth in maps.items()}
                patches = {arm: np.clip(depth, .001, 10.) for arm, depth in before.items()}
                for arm, patch in patches.items():
                    for key, reference in (("filled", filled), ("direct", raw)):
                        clicks.append(dict(**site, arm=arm, reference=key, **click_score(patch, center, reference)))
                    orders.append(dict(**site, arm=arm, **order_check(arm, before[arm], patch, before["larger"],
                                                                     patches["larger"], center, scale)))
                for plane in (None, *cfg["fixed_depths_m"]):
                    operation = "at_click" if plane is None else f"fixed_{plane:g}m"
                    labels = reference_masks(filled, raw, (x, y, w, h), plane, cfg)
                    for arm, patch in patches.items():
                        front = patch < (patch[center] if plane is None else plane)
                        for reference, (narrow, back) in labels.items():
                            counts = occlusion_score(front, narrow, back, cfg["minimum_category_pixels"])
                            scores.append(dict(**site, operation=operation, arm=arm, reference=reference, **counts))
    return scores, clicks, orders, factors


def scene_values(rows, metric):
    scenes = defaultdict(list)
    for row in rows:
        if row[metric] is not None:
            scenes[row["scene"]].append(row[metric])
    return {scene: np.mean(scenes[scene]) for scene in sorted(scenes)}


def summarize(scores, clicks, cfg):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in scores + clicks:
        group = row.get("operation", "click_depth_error"), row["reference"]
        grouped["all", *group][row["arm"]].append(row)
        if row["split"] == "holdout":
            grouped["holdout", *group][row["arm"]].append(row)

    methods, pairs = [], []
    for (cohort, operation, reference), arms in grouped.items():
        context = dict(cohort=cohort, operation=operation, reference=reference)
        metrics = CLICK if operation == "click_depth_error" else OCCLUSION
        for metric, pixel_column in metrics.items():
            per_scene = {arm: scene_values(arms[arm], metric) for arm in ARMS}
            scene_keys = per_scene["default"].keys()
            for arm, values in per_scene.items():
                assert values.keys() == scene_keys
                used = [r for r in arms[arm] if r[metric] is not None]
                methods.append(dict(**context, metric=metric, arm=arm, cards=len(used), scenes=len(values),
                                    pixels=sum(r[pixel_column] for r in used),
                                    mean=float(np.mean(list(values.values()))) if values else None))
            if not scene_keys:
                continue
            count = len(scene_keys)
            rng = np.random.default_rng(cfg["bootstrap_seed"])
            drawn = rng.integers(0, count, size=(cfg["bootstrap_repetitions"], count)) if count >= 5 else None
            for arm, control in PAIRS:
                delta = np.array([per_scene[arm][scene] - per_scene[control][scene] for scene in scene_keys])
                lo, hi = np.quantile(delta[drawn].mean(axis=1), (.025, .975)) if drawn is not None else (None, None)
                better, worse = int((delta < -1e-12).sum()), int((delta > 1e-12).sum())
                pairs.append(dict(**context, metric=metric, arm=arm, control=control, scenes=count,
                                  mean_delta=float(delta.mean()), ci_low=lo, ci_high=hi,
                                  improved=better, tied=count - better - worse, worsened=worse))
    return methods, pairs


def plot(path, pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = {(r["operation"], r["metric"], r["arm"]): r for r in pairs
             if r["cohort"] == "holdout" and r["reference"] == "filled" and r["control"] == "default"}
    names = ("Default + strict003", "Larger", "Larger + fixed scale", "Larger + per-image scale")
    colors = ("#48705f", "#aa664d", "#725796", "#335e8a")
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.8), layout="constrained", sharey=True)
    for (operation, title), column in zip((("fixed_2m", "Card at 2 m"), ("at_click", "Card follows click")), axes.T, strict=True):
        for (metric, label), ax in zip((("narrow_miss", "Missed thin foreground"),
                                        ("false_occlusion", "False background occlusion")), column, strict=True):
            for y, (arm, color) in enumerate(zip(ARMS[1:], colors, strict=True)):
                row = table[operation, metric, arm]
                ax.plot(100 * row["mean_delta"], y, "o", color=color, ms=5)
                if row["ci_low"] is not None:
                    ax.hlines(y, 100 * row["ci_low"], 100 * row["ci_high"], color=color, lw=1.6)
            ax.set(title=f"{title} · {label}", yticks=range(len(names)), yticklabels=names)
            ax.axvline(0, color="#68717d", lw=1, ls="--")
            ax.grid(axis="x", alpha=.22)
    axes[0, 0].invert_yaxis()
    fig.supxlabel("Error change from default input, percentage points (left is better)", fontsize=10)
    fig.suptitle("Held-out NYUv2 card placements", fontsize=14)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    sites, caches, fixed = roster_and_caches()
    code = [Path(sys.modules[name].__file__) for name in ("nyu_card_allocation", "nyu_cards", "thin_cards", "nyu_experiments",
                                                         "protocol", "calibration_models", "dev_core")]
    with run(STAGE, Path(__file__), dependencies(caches), [*code, Path(dev_core.legacy.__file__)], SPEC) as (out, cfg):
        check_upstream(document(out / "run.json")["input_sha256"], caches)
        scores, clicks, orders, factors = replay(sites, caches, fixed, cfg)
        methods, pairs = summarize(scores, clicks, cfg)
        for name, rows in (("per-card", scores), ("click-depth", clicks), ("click-order", orders),
                           ("factors", factors), ("summary", methods), ("paired", pairs)):
            dev_core.csvout(out / f"{name}.csv", rows)
        plot(out / "resolution-card.png", pairs)
        dev_core.dump(out / "result.json", dict(protocol=cfg, card_width_px=81, card_height_px=55, frozen_factor=fixed,
                      cards=len(sites), scenes=len(caches), holdout_cards=sum(r["split"] == "holdout" for r in sites),
                      holdout_scenes=sum(r["split"] == "holdout" for r in factors),
                      score_rows=len(scores), click_rows=len(clicks), order_rows=len(orders)))
        print(f"Replayed {len(sites)} cards in {len(caches)} development scenes.")


if __name__ == "__main__":
    main()
