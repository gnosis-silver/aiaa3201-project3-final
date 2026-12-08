"""Recount the fixed-flow budgets and compare with the stored clean-image control."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np

from pilot_io import ROOT, dev_core, document
from tum_flow_filter import BUDGETS, METHODS, STAGE
from tum_photometry_replay import OUT, STAGE as REPLAY, csv_rows, edit_frame, flow_samples, pair_key, sources_for


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def order(cost, cycle, valid):
    return sorted(np.flatnonzero(valid), key=lambda i: (cost[i], cycle[i], i))


def under_wrong(ranked, close, budget):
    tally, length = 0, 0
    for index in ranked:
        tally += int(not close[index])
        if tally > budget:
            break
        length += 1
    return ranked[:length]


def direct_patch(a, b, valid, x, y, cfg):
    radius = cfg["local_window"] // 2
    domain = np.s_[max(y - radius, 0):y + radius + 1, max(x - radius, 0):x + radius + 1]
    support = valid[domain]
    if support.sum() < cfg["local_minimum_support"] * cfg["local_window"] ** 2:
        return 2.01
    left, right = a[domain][support].astype(np.float64), b[domain][support].astype(np.float64)
    std = left.std(), right.std()
    if min(std) < cfg["local_minimum_std_gray"]:
        return 2.01
    return 1. - np.clip(np.dot(left - left.mean(), right - right.mean()) / (len(left) * std[0] * std[1]), -1., 1.)


def patch_check(pair, cfg, previous, images, fits, references, archived, saved_flow):
    with np.load(images / f"{pair['clip']}.npz", allow_pickle=False) as packet:
        start, end = packet["rgb"][[pair["first"], pair["last"]]]
    a = cv2.cvtColor(start, cv2.COLOR_RGB2GRAY)
    pix = np.column_stack(np.indices(a.shape)[::-1].reshape(2, -1))
    tag = pair_key(pair)
    xy = references[tag][:, :2].astype(int)
    x, y = xy.T
    checked = 0
    for condition, recipe in {"original": None, **previous["conditions"]}.items():
        b = cv2.cvtColor(end if recipe is None else edit_frame(end, recipe)[0], cv2.COLOR_RGB2GRAY)
        key = f"{tag}/{condition}"
        dense = flow_samples(a, b, pix, b).reshape(*a.shape, -1)
        mx, my, fb, raw, inside = np.moveaxis(dense[..., :5], -1, 0)
        warped = cv2.remap(b, mx.copy(), my.copy(), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
        eligible = (inside == 1) & (fb < 1.5)
        np.testing.assert_array_equal(saved_flow[key][:, :5], dense[y, x, :5])
        g, c = (float(fits[key][name]) for name in ("gain", "offset_gray"))
        expected = abs(a.astype(np.float64) - np.clip(g * warped.astype(np.float64) + c, 0, 255))
        np.testing.assert_allclose(archived[key][:, 3], expected[y, x], atol=1e-12, rtol=0.)
        indexes = np.unique(np.linspace(0, len(x) - 1, 17, dtype=int))
        independently = [direct_patch(a, warped, eligible, x[i], y[i], cfg) for i in indexes]
        np.testing.assert_allclose(archived[key][indexes, 4], independently, atol=1e-10, rtol=0.)
        checked += len(indexes)
    return checked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--attempt", required=True, type=int)
    args = p.parse_args()
    output = OUT / f"tum-flow-filter-verification-{args.attempt:03d}.json"
    assert not output.exists()
    folder = OUT / f"{STAGE}-{args.attempt:03d}"
    receipt = document(folder / "run.json")
    assert receipt["status"] == "completed"
    for field in ("input_sha256", "output_sha256", "source_sha256"):
        assert all(sha(ROOT / k) == v for k, v in receipt[field].items())
    result = document(folder / "result.json")
    cfg = document(folder / "source_snapshot/tum_flow_filter_spec.json")[STAGE]
    previous_folder = OUT / f"{REPLAY}-{cfg['replay_attempt']:03d}"
    previous = document(previous_folder / "source_snapshot/tum_photometry_spec.json")[REPLAY]
    truth, images, _, _ = sources_for(previous)
    plan = document(previous_folder / "plan.json")
    score_table = {(pair_key(r), r["condition"], r["method"], r["budget"]): r for r in csv_rows(folder / "pair-scores.csv")}
    fits = {pair_key(r) + "/" + r["condition"]: r for r in csv_rows(folder / "brightness-fits.csv")}
    assert len(score_table) == result["pair_rows"] and len(fits) == result["original_flow_reproductions"]
    checked, sampled = 0, 0
    conditions = ("original", *previous["conditions"])
    threshold = previous["reference_pixel_tolerance"]
    first_by_source = set()
    effects = defaultdict(lambda: defaultdict(list))
    controls = defaultdict(lambda: defaultdict(list))
    with (np.load(truth / "tracks.npz", allow_pickle=False) as references,
          np.load(previous_folder / "flow-samples.npz", allow_pickle=False) as saved_flow,
          np.load(folder / "point-costs.npz", allow_pickle=False) as point_costs):
        for pair in plan:
            tag = pair_key(pair)
            stratum = pair["sequence"], pair["lag"]
            if stratum not in first_by_source:
                sampled += patch_check(pair, cfg, previous, images, fits, references, point_costs, saved_flow)
                first_by_source.add(stratum)
            for c in conditions:
                key = f"{tag}/{c}"
                saved = saved_flow[key]
                eligible, distance, raw, affine, local, cycle = point_costs[key].T
                eligible = eligible == 1
                np.testing.assert_array_equal(eligible, (saved[:, 4] > 0) & (saved[:, 2] < 1.5))
                np.testing.assert_array_equal(cycle, saved[:, 2])
                np.testing.assert_array_equal(raw, saved[:, 3])
                delta = (saved[:, :2] - references[tag][:, 2:4]).T
                np.testing.assert_allclose(distance, np.hypot(*delta), rtol=0., atol=1e-12)
                correct = distance <= threshold
                n = len(eligible)
                raw_set = eligible & (raw < 20)
                count = int(raw_set.sum())
                cap = int((raw_set & ~correct).sum())
                cutoffs = (20, 20, 1 - cfg["native_local_correlation"], 1.5)
                baseline = {}
                for method, cost, cutoff in zip(METHODS, (raw, affine, local, cycle), cutoffs, strict=True):
                    rank = order(cost, cycle, eligible)
                    picked = (np.flatnonzero(eligible & (cost < cutoff)).tolist(), rank[:count], under_wrong(rank, correct, cap))
                    for budget, indices in zip(BUDGETS, picked, strict=True):
                        row = score_table[tag, c, method, budget]
                        n_correct = int(correct[indices].sum())
                        n_incorrect = len(indices) - n_correct
                        if method == "raw":
                            baseline[budget] = n_correct
                        assert tuple(int(row[k]) for k in ("points", "correct", "wrong", "retained")) == (n, n_correct, n_incorrect, len(indices))
                        gain = 100 * (n_correct - baseline[budget]) / n
                        assert abs(gain - float(row["delta_correct_pp"])) <= 1e-12
                        effects[pair["lag"], c, method, budget][pair["sequence"]].append(gain)
                        checked += 1
                if c != "original":
                    rank = order(saved[:, 5], cycle, eligible)
                    for budget, chosen in (("equal_retained", rank[:count]), ("equal_wrong", under_wrong(rank, correct, cap))):
                        gain = 100 * (int(correct[chosen].sum()) - baseline[budget]) / n
                        controls[pair["lag"], c, budget][pair["sequence"]].append(gain)
    assert checked == result["pair_rows"]
    for row in result["summary"]:
        if row["kind"] == "all":
            fields = ("lag", "condition", "method", "budget")
            contrast = effects[tuple(row[key] for key in fields)]
            stored = row["metrics"]["delta_correct_pp"]
            assert all(abs(stored["by_recording"][key] - fmean(values)) < 1e-12 for key, values in contrast.items())
            assert abs(stored["mean"] - fmean(fmean(v) for v in contrast.values())) < 1e-12
    controls = [dict(lag=lag, condition=c, budget=limit,
                     by_recording={k: fmean(v) for k, v in recs.items()},
                     delta_correct_pp=fmean(fmean(v) for v in recs.values()))
                for (lag, c, limit), recs in controls.items()]
    dev_core.dump(output, dict(status="verified", receipt_sha256=sha(folder / "run.json"),
                  verification_source_sha256=sha(Path(__file__)), paired_rows_recomputed=checked,
                  direct_patch_checks=sampled, recordings_and_lags=len(first_by_source), clean_image_control=controls))
    print(f"Verified {checked} budget rows and {sampled} direct patch correlations.")


if __name__ == "__main__":
    main()
