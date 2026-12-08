"""Rebuild the TUM one-reading comparisons from the published CPU evidence."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from pilot_io import ROOT, TOOLS, dev_core, document
from protocol import CI
from tum_strength import SPEC as STRENGTH_SPEC

sys.path.append(str(TOOLS / "research_round8_20261119"))
from sites import POLICIES, choose_sites


STAGE = "tum-single-reading"
SPEC = Path(__file__).with_name("tum_single_reading_spec.json")
FIXED = ("raw", "half_strength", "strict003")
FIRST_FRAME = "reference_first"
METRICS = (*FIXED, *(f"{p}_{kind}" for p in POLICIES for kind in ("choose", "scale")),
           f"{FIRST_FRAME}_scale", "reference_scale")
LIMIT = 1e-10


def pick_readings(sequence, rgb, raw, strict, sensor, reference_range):
    # The older Round 8 selector uses a clipped depth map for choosing the coordinate.
    coordinates, _, _ = choose_sites(rgb, np.clip(raw, *reference_range))
    rows = []
    for policy, site in coordinates.items():
        y, x = (site[k] for k in ("y", "x"))
        base, corrected = float(raw[y, x]), float(strict[y, x])
        at_point = np.array((base, np.sqrt(base * corrected), corrected))
        observed = float(np.float32(sensor[y, x]) / np.float32(5000))
        valid = reference_range[0] <= observed <= reference_range[1]
        action = int(np.argmin(np.abs(at_point - observed))) if valid else 0
        rows.append(dict(sequence=sequence, policy=policy, x=x, y=y, risk=site["risk"],
                         raw_m=base, half_m=float(at_point[1]), full_m=corrected, reading_m=observed if valid else None,
                         valid=int(valid), action=FIXED[action], scale=observed / base if valid else 1.))
    return rows


def ratios(raw, sensor, limits):
    reference = sensor.astype(np.float32) / np.float32(5000)
    keep = (reference >= limits[0]) & (reference <= limits[1])
    return raw[keep].astype(float) / reference[keep].astype(float)


def absrel_from_parts(k, n, total, below_n, below_sum):
    return (2 * below_n - n + k * (total - 2 * below_sum)) / n


def optimal_scale(values):
    ordered = np.sort(values)[::-1]
    weighted = np.cumsum(ordered)
    return float(1 / ordered[np.searchsorted(weighted, weighted[-1] / 2)])


def ratio_terms(raw, sensor, scales, limits):
    values = ratios(raw, sensor, limits)
    total = float(values.sum())
    result = dict(pixels=len(values), ratio_sum=total)
    for policy, k in scales.items():
        subset = values[k * values < 1]
        n, subtotal = len(subset), float(subset.sum())
        expected = absrel_from_parts(k, len(values), total, n, subtotal)
        np.testing.assert_allclose(expected, np.abs(k * values - 1).mean(), rtol=0, atol=LIMIT)
        result.update({f"{policy}_below_pixels": n, f"{policy}_below_sum": subtotal})
    # A diagnostic optimum with full reference labels on the evaluated frame.
    k = optimal_scale(values)
    result.update(reference_scale=k, reference_scale_absrel=float(np.mean(np.abs(values * k - 1))))
    return result


def _keyed(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keys = {tuple(r[k] for k in columns): r for r in rows}
    assert len(keys) == len(rows), path
    return keys


def restore_crop(values):
    return np.pad(values, ((45, 9), (41, 39)) + ((0, 0),) * (values.ndim - 2), mode="edge")


def audit_inputs(sequences, anchor_book, frame_terms, old_pixels, samples, cfg, mask_cfg):
    limit = mask_cfg["reference_range_m"]
    for name in sequences:
        rgb = restore_crop(samples[f"{name}__anchor_rgb"])
        raw, strict, sensor = (restore_crop(old_pixels[f"{name}__{key}"]) for key in ("raw", "strict", "sensor"))
        recalculated = pick_readings(name, rgb, raw, strict, sensor, limit)
        first_scale = optimal_scale(ratios(raw[CI], sensor[CI], limit))
        multipliers = {anchor["policy"]: anchor["scale"] for anchor in recalculated}
        multipliers[FIRST_FRAME] = first_scale
        for anchor in recalculated:
            saved = anchor_book[name, anchor["policy"]]
            for key, item in anchor.items():
                if isinstance(item, float):
                    np.testing.assert_allclose(float(saved[key]), item, rtol=0, atol=LIMIT)
                else:
                    assert saved[key] == ("" if item is None else str(item)), (name, key)
        frame = frame_terms[name, str(cfg["audit_frame"])]
        for (seq, _), other in frame_terms.items():
            if seq == name:
                np.testing.assert_allclose(float(other["reference_first_multiplier"]), first_scale, rtol=0, atol=LIMIT)
        raw, sensor = (samples[f"{name}__later_{k}"] for k in ("raw", "sensor"))
        r = ratios(raw, sensor, limit)
        assert int(frame["pixels"]) == r.size
        np.testing.assert_allclose(float(frame["ratio_sum"]), r.sum(), rtol=0, atol=LIMIT)
        for policy, k in multipliers.items():
            # Audit on the pixel depths via an equivalent residual expression.
            selected = r < 1 / k
            n, lo = int(frame[f"{policy}_below_pixels"]), float(frame[f"{policy}_below_sum"])
            # Accept an exactly-on-threshold ratio on either side. Its residual is zero.
            assert abs(n - int(selected.sum())) <= np.isclose(r * k, 1, rtol=0, atol=1e-14).sum()
            error = absrel_from_parts(k, r.size, r.sum(), n, lo)
            np.testing.assert_allclose(error, np.abs(k * r - 1).mean(), rtol=0, atol=LIMIT)
        k = float(frame["reference_scale"])
        observed = np.mean(np.abs(k * r - 1))
        np.testing.assert_allclose(observed, float(frame["reference_scale_absrel"]), rtol=0, atol=LIMIT)
        target = 1 / r
        for side in (target < k, target > k):
            assert r[side].sum() <= r.sum() / 2 + LIMIT


def frame_rows(names, anchor_book, components, ledger, cfg, mask_cfg):
    rows = []
    for sequence in names:
        anchors = [anchor_book[sequence, p] for p in POLICIES]
        last = mask_cfg["frames_per_sequence"]
        previous_time = 0.
        for i in range(cfg["anchor_frame"] + 1, last):
            terms = components[sequence, str(i)]
            old = ledger[sequence, str(i)]
            n = int(terms["pixels"])
            assert n == int(old["eval_pixels"])
            elapsed = float(terms["elapsed_s"])
            assert elapsed > previous_time
            previous_time = elapsed
            fixed = {name: float(old[f"{name}_absrel"]) for name in FIXED}
            scores = dict(**fixed, reference_scale=float(terms["reference_scale_absrel"]))
            for anchor in anchors:
                scores[f"{anchor['policy']}_choose"] = fixed[anchor["action"]]
            multipliers = {r["policy"]: float(r["scale"]) for r in anchors}
            multipliers[FIRST_FRAME] = float(terms["reference_first_multiplier"])
            for policy, k in multipliers.items():
                total = float(terms["ratio_sum"])
                below_n = int(terms[f"{policy}_below_pixels"])
                below_sum = float(terms[f"{policy}_below_sum"])
                assert 0 <= below_n <= n and 0 <= below_sum <= total + LIMIT and np.isfinite(k) and k > 0
                scaled = absrel_from_parts(k, n, total, below_n, below_sum)
                if k == 1.:
                    np.testing.assert_allclose(scaled, fixed["raw"], rtol=0, atol=mask_cfg["prior_absrel_tolerance"])
                    scaled = fixed["raw"]
                assert scaled >= scores["reference_scale"] - LIMIT
                scores[f"{policy}_scale"] = scaled
            band = next(j for j, (a, b) in enumerate(cfg["evaluation_bands"], start=1) if a <= i <= b)
            rows.append(dict(sequence=sequence, frame=i, band=band, elapsed_s=elapsed, pixels=n, **scores))
    assert len(rows) == len(components)
    return rows


def summarize(rows, names, limit):
    output = []
    for method in METRICS:
        for band in ("all", 1, 2, 3):
            pool = []
            for name in names:
                data = [r for r in rows if name == r["sequence"] and (band == "all" or r["band"] == band)]
                values = np.array([r[method] for r in data])
                delta = values - np.array([r["raw"] for r in data])
                row = dict(sequence=name, band=band, method=method, frames=len(delta), absrel=float(values.mean()),
                           change_from_raw=float(delta.mean()), improved=int((delta < -LIMIT).sum()),
                           major_regressions=int((delta > limit).sum()))
                pool.append(row)
            output.extend(pool)
            output.append(dict(sequence="equal_recording", band=band, method=method, frames=sum(r["frames"] for r in pool),
                               absrel=float(np.mean([r["absrel"] for r in pool])),
                               change_from_raw=float(np.mean([r["change_from_raw"] for r in pool])),
                               improved=sum(r["improved"] for r in pool), major_regressions=sum(r["major_regressions"] for r in pool)))
    return output


def figure(path, rows, names, choices, samples, policy):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, len(names), figsize=(14, 5.8), layout="constrained",
                             gridspec_kw={"height_ratios": (1.08, 1)}, sharey="row")
    titles = ("xyz", "desk", "structure near", "office")
    for j, (name, title) in enumerate(zip(names, titles, strict=True)):
        image, chart = axes[:, j]
        image.imshow(samples[f"{name}__anchor_rgb"])
        anchor = choices[name, policy]
        image.scatter([int(anchor["x"]) - CI[1].start], [int(anchor["y"]) - CI[0].start],
                      s=165, facecolors="none", edgecolors="#ffe189", linewidth=2.2)
        reading = f"{float(anchor['reading_m']):.2f} m" if anchor["valid"] == "1" else "no reading"
        image.set_title(f"{title} · {reading}")
        image.axis("off")
        observations = [r for r in rows if r["sequence"] == name]
        seconds = [r["elapsed_s"] for r in observations]
        chart.axhline(0, color="#8d99a4", linewidth=.7)
        for method, label, color in ((f"{policy}_choose", "Choose strength", "#286785"),
                                      (f"{policy}_scale", "One-point multiplier", "#b46d49"),
                                      (f"{FIRST_FRAME}_scale", "Full first-image multiplier", "#23836e")):
            y = [100 * (r[method] - r["raw"]) for r in observations]
            chart.plot(seconds, y, marker=".", markersize=3.6, lw=1.4, label=label, color=color)
        chart.set_xlabel("Seconds from reading")
        chart.spines[["top", "right"]].set_visible(False)
    axes[1, 0].set_ylabel("AbsRel change (pp)")
    axes[1, 0].legend(frameon=False, fontsize=8, loc="best")
    fig.savefig(path, dpi=155)
    plt.close(fig)


def write_scores(run_dir, output, past, cfg, mask_cfg):
    names = (*mask_cfg["primary_sequences"], mask_cfg["extra_sequence"])
    anchors = _keyed(run_dir / "anchors.csv", ("sequence", "policy"))
    components = _keyed(run_dir / "frame-terms.csv", ("sequence", "frame"))
    ledger = _keyed(past / "frame-inputs.csv", ("sequence", "frame"))
    assert set(anchors) == {(seq, policy) for seq in names for policy in POLICIES}
    assert len(ledger) == len(names) * mask_cfg["frames_per_sequence"]
    primary = cfg["primary_policy"]
    with (np.load(past / "pixel-samples.npz", allow_pickle=False) as old,
          np.load(run_dir / "audit-samples.npz", allow_pickle=False) as samples):
        audit_inputs(names, anchors, components, old, samples, cfg, mask_cfg)
        rows = frame_rows(names, anchors, components, ledger, cfg, mask_cfg)
        summary = summarize(rows, names, cfg["major_regression_absrel"])
        figure(output / "anchor-comparison.png", rows, names, anchors, samples, primary)
    dev_core.csvout(output / "per-frame.csv", rows)
    dev_core.csvout(output / "summary.csv", summary)
    totals = [r for r in summary if r["sequence"] == "equal_recording"]
    evidence = dict(verified_first_frame_policies=len(anchors), checked_later_full_pixel_frames=len(names),
                    evaluated_later_frames=len(rows), summary_rows=len(summary))
    dev_core.dump(output / "result.json", dict(primary=primary, totals=totals, evidence=evidence))
    for row in totals:
        if row["band"] == "all":
            print(f"{row['method']}: {row['absrel']*100:.3f}% ({row['major_regressions']} large regressions)")


def check_hashes(root, folder, expected):
    for key, value in expected.items():
        path = folder / Path(key).name if root is None else root / key
        assert hashlib.sha256(path.read_bytes()).hexdigest() == value, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cfg = document(SPEC)[STAGE]
    mask_cfg = document(STRENGTH_SPEC)["tum-strength-inputs"]
    past = args.run.parent / f"tum-strength-inputs-{cfg['strength_input_attempt']:03d}"
    receipt = document(args.run / "run.json")
    assert receipt["status"] == "completed" and receipt["stage"] == STAGE
    check_hashes(None, args.run, receipt["output_sha256"])
    parts = (past / "run.json", past / "frame-inputs.csv", past / "pixel-samples.npz", STRENGTH_SPEC)
    check_hashes(ROOT, None, {p.resolve().relative_to(ROOT).as_posix(): receipt["input_sha256"][p.resolve().relative_to(ROOT).as_posix()]
                             for p in parts})
    code = (SPEC, Path(__file__), TOOLS / "research_round8_20261119/sites.py")
    check_hashes(ROOT, None, {p.relative_to(ROOT).as_posix(): receipt["source_sha256"][p.relative_to(ROOT).as_posix()] for p in code})
    args.output.mkdir(parents=True, exist_ok=False)
    write_scores(args.run, args.output, past, cfg, mask_cfg)


if __name__ == "__main__":
    main()
