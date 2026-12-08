"""Verify additivity, fixed budgets and optical scores using the saved boundary runs."""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from nyu_boundary_audit import BOUNDARY_OUT, BOUNDARY_SPEC, REGIONS
from nyu_boundary_card import OLD_CARDS, SELECTIONS
from nyu_boundary_blur import VARIANTS
from nyu_residual_verify import check_receipt, rows
from pilot_io import FORMAL, ROOT, dev_core, document
from protocol import DATA, calibration, cv_tables, fingerprints


def check_region_totals(audit):
    baseline = {int(r["id"]): r for r in rows(audit / "evaluation-check.csv")}
    pieces, scene_tables, by_image = defaultdict(list), defaultdict(dict), {}
    ledger = rows(audit / "region-ledger.csv")
    for r in ledger:
        pieces[tuple(r[k] for k in ("id", "threshold", "radius", "domain", "method"))].append(r)
        scene_tables[tuple(r[k] for k in ("threshold", "radius", "domain", "method", "region"))].setdefault(r["scene"], []).append(r)
        key = (int(r["id"]), float(r["threshold"]), int(r["radius"]), r["domain"], r["method"], r["region"])
        assert key not in by_image
        by_image[key] = (int(r["pixels"]), float(r["absrel_sum"]))
    for (idx, threshold, radius, domain, method), parts in pieces.items():
        saved = baseline[int(idx)]
        n = int(saved["valid" if domain == "filled" else "common"])
        assert {r["region"] for r in parts} == set(REGIONS)
        assert all(int(r["valid"]) == n for r in parts) and sum(int(r["pixels"]) for r in parts) == n
        if domain != "sensor":
            continue
        comparison = pieces[idx, threshold, radius, "filled_common", method]
        assert [r["pixels"] for r in parts] == [r["pixels"] for r in comparison]
    out = document(audit / "result.json")
    for (threshold, radius, domain, method, region), group in scene_tables.items():
        scene_weights = [[np.mean([float(r[key]) / int(r["valid"]) for r in records]) for records in group.values()]
                         for key in ("pixels", "absrel_sum")]
        stored = out["area_error"][f"{float(threshold):g}/{radius}/{domain}"][method][region]
        np.testing.assert_allclose(np.mean(scene_weights, axis=1), [stored["area"], stored["contribution"]], rtol=0, atol=1e-12)
    for edge in out["edge_detection"].values():
        raw, strict, flips = edge["raw"]["counts"], edge["strict"]["counts"], edge["changes"]
        assert strict["predicted"] - raw["predicted"] == flips["jump_crossings_strict_only"] - flips["jump_crossings_raw_only"]
        for region, column in (("confirmed", "confirmed_matched"), ("filled", "reference_matched")):
            assert flips[f"{region}_both"] + flips[f"{region}_only_raw"] == raw[column]
            assert flips[f"{region}_both"] + flips[f"{region}_only_strict"] == strict[column]
    return len(ledger), by_image


def rebuild_main_masks(subset, by_image, cfg):
    _, _, folds, models, _ = cv_tables()
    threshold, radius = .1, cfg["main_radius_px"]
    with h5py.File(DATA, "r") as file:
        for idx in subset:
            rgb = file["images"][idx].transpose(2, 1, 0)
            raw = dev_core.legacy.pred(idx)
            strict = calibration.apply(raw, models[str(folds[idx])]["risk_strict"], rgb)
            rgb = dev_core.crop(rgb)
            g, s = (dev_core.crop(file[key][idx].T.astype(np.float32)) for key in ("depths", "rawDepths"))
            valid = dev_core.valid_gt(g)
            common = dev_core.valid_gt(s) & valid
            backed_px = np.zeros(g.shape, bool)
            filled_px = backed_px.copy()
            high_contrast = backed_px.copy()
            gray = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
            for axis in (0, 1):
                start = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
                finish = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
                select = valid[start] & valid[finish]
                observed = common[start] & common[finish]
                low, high = np.where(valid, g, 1.)[start].astype(float), np.where(valid, g, 1.)[finish].astype(float)
                sl, sh = np.where(common, s, 1.)[start].astype(float), np.where(common, s, 1.)[finish].astype(float)
                matched = np.zeros_like(select)
                jump = select & ((high / low >= 1 + threshold) | (low / high >= 1 + threshold))
                size = 2 * cfg["edge_match_px"] + 1
                for signal, slope in ((sh / sl, high / low), (sl / sh, low / high)):
                    near = maximum_filter(observed & (signal >= 1 + threshold), size, mode="constant", cval=False)
                    matched |= select & (slope >= 1 + threshold) & near
                contrast = np.abs(gray[start] - gray[finish]) >= cfg["rgb_jump"]
                for a in (start, finish):
                    backed_px[a] |= matched
                    filled_px[a] |= jump
                    high_contrast[a] |= contrast
            width = 2 * radius + 1
            backed = maximum_filter(backed_px, width, mode="constant", cval=False)
            filled = maximum_filter(filled_px, width, mode="constant", cval=False)
            w = 2 * cfg["flat_radius_px"] + 1
            direct_log = np.log(np.where(common, s, 1.).astype(np.float64)).astype(np.float32)
            flat = minimum_filter(common, w, mode="constant", cval=False)
            flat &= (maximum_filter(direct_log, w) - minimum_filter(direct_log, w)) <= np.log(cfg["flat_max_depth_ratio"])
            painted = flat & maximum_filter(high_contrast, width, mode="constant", cval=False)
            split = (backed, filled & ~backed, painted & ~filled, ~painted & ~filled)
            for method, prediction in (("raw", raw), ("strict", strict)):
                p = np.clip(dev_core.crop(prediction), .001, 10).astype(np.float64)
                for domain, depth, scored in (("filled", g, valid), ("filled_common", g, common), ("sensor", s, common)):
                    for region, mask in zip(REGIONS, split, strict=True):
                        use = mask & scored
                        count, total = by_image[idx, threshold, radius, domain, method, region]
                        assert use.sum() == count, (idx, domain, region, use.sum(), count)
                        np.testing.assert_allclose(np.sum(np.abs(p[use] - depth[use]) / depth[use]), total, rtol=1e-12, atol=1e-10)


def check_card(card):
    scores = {(int(r["id"]), r["click"], float(r["reference_z_m"])): r for r in rows(OLD_CARDS / "card-001/scores.csv")
              if r["operation"].startswith("fixed_")}
    parts = defaultdict(list)
    for row in rows(card / "card-regions.csv"):
        parts[int(row["id"]), row["click"], float(row["z"]), row["method"]].append(row)
    assert len(parts) == 2 * len(scores)
    for (*site, method), region in parts.items():
        source = scores[tuple(site)]
        assert len(region) == 5
        assert sum(int(r["area"]) for r in region) == int(source["reference_area_pixels"])
        for miss in ("miss", "over"):
            assert sum(int(r[miss]) for r in region) == int(source[f"{method}_{miss}"])
    budget_rows = rows(card / "equal-budget.csv")
    cfg = document(card / "source_snapshot/nyu_boundary_spec.json")["nyu-boundary-card"]
    budget = defaultdict(list)
    for row in budget_rows:
        n, used, method = int(row["footprint_pixels"]), int(row["budget"]), row["selection"]
        hit, valid = (float(row[k]) for k in ("wrong_captured", "valid_selected"))
        assert 0 <= hit <= valid <= used and used == int(n * cfg["area_budget_fraction"])
        assert hit <= int(row["all_wrong"]) and valid <= int(row["score_pixels"])
        if method == "random_expected":
            np.testing.assert_allclose([hit, valid], [int(row[k]) * (used / n) for k in ("all_wrong", "score_pixels")])
        budget[tuple(row[k] for k in ("id", "click", "z", "method"))].append(method)
    assert len(budget) == len(parts) and all(tuple(methods) == SELECTIONS for methods in budget.values())
    return len(scores), len(budget_rows)


def draw_card(path, card):
    import matplotlib.pyplot as plt

    record = document(card / "result.json")["example"]
    with np.load(card / "card-example.npz", allow_pickle=False) as n:
        rgb = n["rgb"].astype(float) / 255
        foreground = n["measured"] < record["z"]
        predicted = n["depth"] < record["z"]
        eligible = n["eligible"]
        wrong = eligible & (foreground != predicted)
        crossing = (n["geometry"] == 0) & eligible
    assert int(wrong.sum()) == record["total_error"] and int((wrong & crossing).sum()) == record["boundary_error"]
    layer = np.array([.99, .64, .12])
    error_plot = np.repeat(np.mean(rgb, axis=2)[..., None], 3, axis=2) * .64
    error_plot[wrong] = [.83, .31, .31]
    error_plot[wrong & crossing] = [.29, .82, .90]
    overlays = [np.where((~hidden & eligible)[..., None], rgb * .35 + layer * .65, rgb) for hidden in (foreground, predicted)]
    fig, axes = plt.subplots(1, 4, figsize=(10.5, 2.9), layout="constrained")
    for ax, image, title in zip(axes, (rgb, *overlays, error_plot),
                                ("RGB crop", "Card using sensor depth", "Card using calibrated depth", "Wrong visibility"), strict=True):
        ax.imshow(image, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle(f"NYUv2 {record['id']}, 2 m card · Blue marks {record['boundary_error']} of {record['total_error']} error pixels near a measured crossing", fontsize=10)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def check_blur(blur):
    summary = document(blur / "result.json")
    spec = document(blur / "source_snapshot/nyu_boundary_spec.json")["nyu-boundary-blur"]
    ledger = rows(blur / "blur-ledger.csv")
    assert len(ledger) == summary["layouts"] * len(VARIANTS) * len(spec["blur_sigma_px"])
    for row in ledger:
        count = int(row["changed_pixels"])
        assert count == int(row["card_wrong"])
        exact_depth = spec["near_m"] if row["case"] in VARIANTS[:2] else spec["far_m"]
        formula = count * (spec["far_m"] - spec["near_m"]) / (int(row["pixels"]) * exact_depth)
        np.testing.assert_allclose(float(row["depth_absrel"]), formula, rtol=5e-8, atol=0)
    with np.load(blur / "blur-example.npz", allow_pickle=False) as data:
        sig, layout = max(spec["blur_sigma_px"]), summary["example_layout"]
        ref, perfect, crop = data["optical"], data["correct"], data["crop"]
        for row in ledger:
            if int(row["layout"]) != layout or float(row["sigma"]) != sig:
                continue
            name = row["case"]
            mask, region, image = (data[f"{label}_{name}"] for label in ("mask", "local", "rgb"))
            assert (mask & crop).sum() == int(row["changed_pixels"])
            assert region.sum() == int(row["local_pixels"])
            expected = np.mean(np.abs(image[region] - ref[region]), dtype=np.float64)
            base = np.mean(np.abs(perfect[region] - ref[region]), dtype=np.float64)
            np.testing.assert_allclose(expected - base, float(row["optical_mae_change_local"]), atol=2e-8, rtol=0)
    return len(ledger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--audit", type=int, default=2)
    parser.add_argument("--card", type=int, default=1)
    parser.add_argument("--blur", type=int, default=1)
    args = parser.parse_args()
    audit, card, blur = (BOUNDARY_OUT / f"nyu-boundary-{name}-{getattr(args, name):03d}" for name in ("audit", "card", "blur"))
    receipts = [check_receipt(path) for path in (audit, card, blur)]
    formal = fingerprints([FORMAL / "FROZEN_PLAN.json", FORMAL / "RESULTS.json"])
    assert all(all(receipt["input_sha256"][key] == value for key, value in formal.items()) for receipt in receipts)
    shared = receipts[0]["input_sha256"].keys() & receipts[1]["input_sha256"].keys()
    assert all(receipts[0]["input_sha256"][key] == receipts[1]["input_sha256"][key] for key in shared)
    n, regional = check_region_totals(audit)
    ids, _, _, _, _ = cv_tables()
    subset = ids[19::70]
    rebuild_main_masks(subset, regional, document(BOUNDARY_SPEC)["nyu-boundary-audit"])
    card_count, budgets = check_card(card)
    blur_count = check_blur(blur)
    folder = BOUNDARY_OUT / f"nyu-boundary-verification-{args.attempt:03d}"
    folder.mkdir(exist_ok=False)
    picture = folder / "card-example.png"
    draw_card(picture, card)
    report = dict(status="verified", area_ledger_rows=n, independently_rebuilt_main_mask_development_ids=subset,
                  verified_card_placements=card_count, selection_rows=budgets, matched_synthetic_blur_rows=blur_count,
                  stage_output_fingerprints_checked=sum(len(receipt["output_sha256"]) for receipt in receipts),
                  audit_and_card_shared_input_fingerprints=len(shared), test_receipt_sha256=formal,
                  input_receipts_sha256=fingerprints([p / "run.json" for p in (audit, card, blur)]),
                  source_sha256=fingerprints([Path(__file__), BOUNDARY_SPEC]), output_figure_sha256=fingerprints([picture]))
    dev_core.dump(folder / "verification.json", report)
    print(folder)


if __name__ == "__main__":
    main()
