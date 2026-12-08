"""Audit the saved raw and normalized flow replay, including the original wrong budget."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np
from scipy.ndimage import convolve, map_coordinates

from pilot_io import ROOT, dev_core, document
from tum_flow_filter import STAGE as FILTER
from tum_flow_filter_verify import order, under_wrong
from tum_flow_rematch import METHODS, STAGE, normalize_contrast
from tum_photometry_replay import OUT, STAGE as REPLAY, csv_rows, edit_frame, pair_key, sources_for
from tum_photometry_verify import validate_means


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_normalization(image, cfg, xy):
    radius = cfg["contrast_window_px"] // 2
    padded = np.pad(image, radius, mode="reflect")
    normalized = normalize_contrast(image, cfg)
    discrepancies = []
    for x, y in xy:
        patch = padded[y:y + 2 * radius + 1, x:x + 2 * radius + 1].astype(float)
        value = 127.5 + cfg["output_std_gray"] * (float(image[y, x]) - patch.mean()) / max(patch.std(), cfg["contrast_std_floor_gray"])
        expected = min(255., max(0., round(value)))
        discrepancies.append(abs(expected - int(normalized[y, x])))
    # Different floating-point summation orders can move a rounded half by one level.
    assert max(discrepancies) <= 1
    return len(discrepancies), max(discrepancies)


def independent_domains(track, cfg, clipping, clip_map):
    n = len(track)
    displacement = np.hypot(*(track[:, 2:4] - track[:, :2]).T)
    low, high = cfg["motion_thresholds_px"]
    result = {"geometry": np.full(n, True), f"motion_under_{low}px": displacement < low,
              f"motion_{low}_to_{high}px": (displacement >= low) & (displacement < high),
              f"motion_at_least_{high}px": displacement >= high}
    if clip_map is not None:
        w = clipping["local_clipping_window_px"]
        kernel = np.ones((w, w)) / (w * w)
        exact = convolve(clip_map.astype(np.float64), kernel, mode="mirror")
        local = map_coordinates(exact, track[:, 2:4].T[::-1], order=1, mode="nearest", prefilter=False)
        result.update(no_local_clipping=local == 0, heavy_local_clipping=local >= clipping["local_clipping_fraction"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", required=True, type=int)
    args = parser.parse_args()
    folder = OUT / f"{STAGE}-{args.attempt:03d}"
    out = OUT / f"tum-flow-rematch-verification-{args.attempt:03d}.json"
    assert not out.exists()
    run = document(folder / "run.json")
    assert run["status"] == "completed"
    for key in ("input_sha256", "source_sha256", "output_sha256"):
        assert all(sha(ROOT / name) == v for name, v in run[key].items()), key
    cfg = document(folder / "source_snapshot/tum_flow_rematch_spec.json")[STAGE]
    prior = OUT / f"{FILTER}-{cfg['filter_attempt']:03d}"
    spec = document(prior / "source_snapshot/tum_flow_filter_spec.json")[FILTER]
    replay = OUT / f"{REPLAY}-{spec['replay_attempt']:03d}"
    previous = document(replay / "source_snapshot/tum_photometry_spec.json")[REPLAY]
    older = OUT / f"tum-photometry-scores-{spec['score_attempt']:03d}"
    clipping = document(older / "source_snapshot/tum_photometry_spec.json")["tum-photometry-scores"]
    truth, images, _, _ = sources_for(previous)
    plan = document(replay / "plan.json")
    stats = document(folder / "result.json")
    raw_rows = csv_rows(folder / "candidates.csv")
    filtered_rows = csv_rows(folder / "filter-scores.csv")
    raw = {(pair_key(r), r["condition"], r["domain"], r["method"]): r for r in raw_rows}
    filtered = {(pair_key(r), r["condition"], r["rule"], r["method"]): r for r in filtered_rows}
    assert len(raw) == len(raw_rows) == stats["candidate_rows"]
    assert len(filtered) == len(filtered_rows) == stats["filter_rows"]
    validate_means(raw_rows, stats["candidates"], ("lag", "condition", "method", "domain"))
    validate_means(filtered_rows, stats["filtering"], ("lag", "condition", "method", "rule"))
    prior_rows = {(pair_key(r), r["condition"]): r for r in csv_rows(prior / "pair-scores.csv")
                  if r["method"] == "local_zncc" and r["budget"] == "equal_wrong"}
    archived_budgets = defaultdict(lambda: defaultdict(list))
    verified = defaultdict(int)
    normalized_samples = []
    selected = set()
    tolerance = previous["reference_pixel_tolerance"]
    with (np.load(truth / "tracks.npz", allow_pickle=False) as references,
          np.load(replay / "flow-samples.npz", allow_pickle=False) as existing,
          np.load(folder / "point-candidates.npz", allow_pickle=False) as candidates):
        for pair in plan:
            tag = pair_key(pair)
            i, j = pair["first"], pair["last"]
            sequence, lag = pair["sequence"], pair["lag"]
            with np.load(images / f"{pair['clip']}.npz", allow_pickle=False) as packet:
                first, last = packet["rgb"][[i, j]]
            track = references[tag]
            xy = track[:, :2].astype(int)
            selected_for_norm = (sequence, lag) not in selected
            selected.add((sequence, lag))
            excerpt = xy[np.linspace(0, len(xy) - 1, 17, dtype=int)]
            if selected_for_norm:
                normalized_samples.append(verify_normalization(cv2.cvtColor(first, cv2.COLOR_RGB2GRAY), cfg, excerpt))
            clean = existing[tag + "/original"][:, [0, 1, 2, 4]]
            for condition, recipe in {"original": None, **previous["conditions"]}.items():
                key = f"{tag}/{condition}"
                image, mask = (last, None) if recipe is None else edit_frame(last, recipe)
                if selected_for_norm:
                    normalized_samples.append(verify_normalization(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cfg, excerpt))
                domains = independent_domains(track, cfg, clipping, mask)
                outputs = candidates[key]
                np.testing.assert_array_equal(outputs[0, :, :4], existing[key][:, [0, 1, 2, 4]])
                verified["reproduced_raw_points"] += len(track)
                checks = dict(zip(METHODS, outputs, strict=True)) | {"clean_control": clean}
                good = {}
                viable = {}
                for method, values in checks.items():
                    delta = (values[:, :2] - track[:, 2:4]).T
                    distance = np.hypot(*delta)
                    close = (distance <= tolerance) & (values[:, 3] == 1)
                    good[method] = close
                    viable[method] = (values[:, 3] == 1) & (values[:, 2] < 1.5)
                    for name, region in domains.items():
                        row_id = tag, condition, name, method
                        if region.sum() < cfg["min_stratum_points"]:
                            assert row_id not in raw
                            continue
                        row = raw[row_id]
                        hits, new, lost = int(close[region].sum()), int((close & ~good["raw"])[region].sum()), int((~close & good["raw"])[region].sum())
                        assert [int(row[k]) for k in ("points", "correct", "new_correct", "lost_correct")] == [int(region.sum()), hits, new, lost]
                        assert abs(float(row["endpoint_mean_px"]) - fmean(distance[region])) < 1e-12
                        assert abs(float(row["eligible_correct_rate"]) - np.mean(close[region] & viable[method][region])) < 1e-12
                        verified["candidate_rows"] += 1
                old = int(prior_rows[tag, condition]["baseline_wrong"])
                cap = min(old, *(int((viable[m] & ~good[m]).sum()) for m in METHODS))
                verified["reduced_wrong_budgets"] += int(cap < old)
                for method in METHODS:
                    arm = checks[method]
                    ranked = order(arm[:, 4], arm[:, 2], viable[method])
                    at_cap = under_wrong(ranked, good[method], cap)
                    fixed = [index for index in ranked if arm[index, 4] < 1. - spec["native_local_correlation"]]
                    for rule, indices in (("equal_wrong", at_cap), ("local_fixed", fixed)):
                        row = filtered[tag, condition, rule, method]
                        hits = int(good[method][indices].sum())
                        assert [int(row[k]) for k in ("old_wrong_budget", "shared_wrong_budget", "right", "wrong")] == [old, cap, hits, len(indices) - hits]
                        verified["filter_rows"] += 1
                    legacy = under_wrong(ranked, good[method], old)
                    correct = int(good[method][legacy].sum())
                    archived_budgets[lag, condition, method][sequence].append((correct / len(track), (len(legacy) - correct) / len(track)))
    assert verified["candidate_rows"] == len(raw) and verified["filter_rows"] == len(filtered)
    assert verified["reduced_wrong_budgets"] == stats["verification"]["reduced_budgets"]
    control = []
    for (lag, condition, method), rec in archived_budgets.items():
        values = [tuple(fmean(x) for x in zip(*v, strict=True)) for v in rec.values()]
        c, w = (fmean(x) for x in zip(*values, strict=True))
        control.append(dict(lag=lag, condition=condition, method=method, correct_rate=c, wrong_rate=w))
    dev_core.dump(out, dict(status="verified", receipt_sha256=sha(folder / "run.json"),
                            verification_source_sha256=sha(Path(__file__)), counts=verified,
                            intensity_samples=sum(n for n, _ in normalized_samples), max_gray_step_difference=max(d for _, d in normalized_samples),
                            original_wrong_budget_as_upper_limit=control))
    print(f"Verified {verified['candidate_rows']} candidate rows and {verified['filter_rows']} filter rows.")


if __name__ == "__main__":
    main()
