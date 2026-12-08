"""Verify region support, residual quantiles, and same-point TUM scores on CPU."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.ndimage import binary_dilation


SPEC = Path(__file__).with_name("video_region_motion_spec.json")
OWNERS = ("DAv2", "VDA")
CATEGORIES = ("rgb_interior", "rgb_edge")
SPEEDS = ("under_0_5", "0_5_to_2", "at_least_2")


def doc(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        source = list(csv.DictReader(handle))
    rows = {tuple(row[k] for k in fields): row for row in source}
    assert len(rows) == len(source), path
    return rows


def near(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)


def rank_interval(histogram, fraction):
    prefix = histogram.cumsum()
    rank = (prefix[-1] - 1) * fraction
    j, k = int(np.floor(rank)), int(np.ceil(rank))
    lower, upper = [int(np.count_nonzero(prefix <= i)) for i in (j, k)]
    residual = rank - j
    size = len(histogram) - 1
    lo = ((1-residual)*lower + residual*upper) / size
    hi = ((1-residual)*min(lower+1, size) + residual*min(upper+1, size)) / size
    return lo, hi


def verify_external(run, past, metadata):
    order = metadata["external"]
    old = read(past / "per-pair.csv", ("clip", "frame", "protocol"))
    rows = read(run / "external-pairs.csv", ("clip", "frame", "cell"))
    group_counts = defaultdict(lambda: np.zeros((2, 3, 3), dtype=np.int64))
    old_pairs = [(clip, frame) for clip, frame, arm in old if arm == "backward_common"]
    assert len(rows) == len(old_pairs) * 6
    for clip, frame in old_pairs:
        groups = [rows[clip, frame, str(i)] for i in range(6)]
        counts = np.asarray([[int(r[k]) for k in ("available", "common", "checked")] for r in groups])
        assert (counts[:, 0] >= counts[:, 1]).all() and (counts[:, 1] >= counts[:, 2]).all()
        group_counts[clip] += counts.reshape(2, 3, 3)
        common, checked = (old[clip, frame, f"backward_{arm}"] for arm in ("common", "checked"))
        np.testing.assert_array_equal(counts.sum(axis=0), [int(common["available_pixels"]), int(common["points"]), int(checked["points"])])
    published = read(run / "external-by-clip.csv", ("clip", "region", "speed", "mask"))
    original = read(past / "by-clip.csv", ("clip", "protocol"))
    histograms, bins, reassigned, max_gap = 0, 0, 0, 0
    with (np.load(run / "external-region-hists.npz", allow_pickle=False) as bank,
          np.load(past / "residual-histograms.npz", allow_pickle=False) as prior):
        current, old_hist = bank["counts"], prior["counts"][:, 2:4]
        coarse_bins = old_hist.shape[-1] - 1
        for i, name in enumerate(order):
            for arm_index, arm in enumerate(("common", "checked")):
                for region in ("all", *CATEGORIES):
                    region_ids = range(2) if region == "all" else [CATEGORIES.index(region)]
                    for motion in ("all", *SPEEDS):
                        speed_ids = range(3) if motion == "all" else [SPEEDS.index(motion)]
                        row = published.pop((name, region, motion, arm))
                        available, common, checked = sum(group_counts[name][j, k] for j in region_ids for k in speed_ids)
                        assert [int(row[k]) for k in ("available", "common", "checked")] == [available, common, checked]
                        for mi, model in enumerate(OWNERS):
                            hist = sum(current[i, arm_index, mi, j, k] for j in region_ids for k in speed_ids)
                            assert hist.sum() == int(row["points"])
                            if region == motion == "all":
                                new = np.r_[np.add.reduceat(hist[:-1], np.arange(coarse_bins) * ((len(hist)-1)//coarse_bins)), hist[-1]]
                                difference = new - old_hist[i, arm_index, mi]
                                assert difference.sum() == 0
                                gap = int(np.abs(difference.cumsum()).max())
                                assert gap <= hist.sum() * 1e-5
                                histograms += 1
                                bins += int(np.count_nonzero(difference))
                                reassigned += int(np.abs(difference).sum() // 2)
                                max_gap = max(max_gap, gap)
                            for key, fraction in (("median", .5), ("p95", .95)):
                                if hist.sum() == 0:
                                    assert row[f"{model}_{key}"] == ""
                                    continue
                                lo, hi = rank_interval(hist, fraction)
                                near(float(row[f"{model}_{key}"]), (lo+hi) / 2.)
                                if region == motion == "all":
                                    exact = float(original[name, f"backward_{arm}"][f"{model}_{key}"])
                                    assert lo-1e-12 <= exact <= hi+1e-12
    assert not published
    assert metadata["previous_histograms"] == dict(histograms=histograms, differing_bins=bins,
                                                   reassigned_pixels=reassigned, max_cumulative_gap=max_gap)
    return len(old_pairs), len(rows)


def calculate_depth_band(raw, cfg, interval):
    z = raw.astype(np.float32) / np.float32(5000)
    marked = np.zeros_like(z, dtype=bool)
    for axis in (0, 1):
        lo = np.take(z, np.arange(z.shape[axis] - 1), axis=axis)
        hi = np.take(z, np.arange(1, z.shape[axis]), axis=axis)
        close = np.minimum(lo, hi)
        far = np.maximum(lo, hi)
        jump = (close >= interval[0]) & (far <= interval[1])
        jump &= (far - close >= cfg["tum_depth_edge_absolute_m"]) & (far - close >= close * cfg["tum_depth_edge_relative"])
        slice_left = tuple(slice(0, -1) if i == axis else slice(None) for i in (0, 1))
        slice_right = tuple(slice(1, None) if i == axis else slice(None) for i in (0, 1))
        marked[slice_left] |= jump
        marked[slice_right] |= jump
    r = cfg["tum_depth_edge_radius_px"]
    dy, dx = np.ogrid[-r:r+1, -r:r+1]
    footprint = np.abs(dx) <= np.rint(np.sqrt(r*r-dy*dy))
    return binary_dilation(marked, structure=footprint)


def verify_tum(run, past, metadata, cfg):
    reference = read(past / "model-pairs.csv", ("clip", "first", "last", "input_size", "model", "domain"))
    scores = read(run / "tum-per-pair.csv", ("clip", "first", "last", "region", "domain"))
    tolerance = metadata["retained_tum_point_tolerance_px"]
    n_previous, n_rows, n_audit = 0, 0, 0
    with (np.load(run / "tum-regional-points.npz", allow_pickle=False) as packet,
          np.load(run / "tum-edge-samples.npz", allow_pickle=False) as samples):
        for pair in metadata["tum"]:
            key = pair["key"]
            points = packet[key]
            selected = points[:, 0] == 1
            has_flow = points[:, 1] == 1
            close = has_flow & (points[:, 2] <= tolerance)
            identity = pair["clip"], str(pair["first"]), str(pair["last"])
            for domain, chosen in (("geometry", np.ones(len(points), bool)), ("joint_flow", has_flow), ("flow_close", close)):
                for j, model in enumerate(OWNERS):
                    row = reference.get((*identity, str(cfg["tum_size"]), model, domain))
                    if row is None:
                        assert np.count_nonzero(chosen) < 30
                        continue
                    assert np.count_nonzero(chosen) == int(row["points"])
                    gain, span = pair["fits"][model]
                    values = points[chosen]
                    geom, sense, estimate = values[:, 3], values[:, 4], values[:, 5 + 2*j]
                    near(float(row["physical_error"]), mean(np.abs(estimate * gain - geom)))
                    near(float(row["sensor_error"]), mean(np.abs(estimate * gain - sense)))
                    near(float(row["pose_step_prefix_range"]), mean(np.abs(estimate)) / span)
                    if domain != "geometry":
                        near(float(row["flow_step_prefix_range"]), mean(np.abs(values[:, 6 + 2*j])) / span)
                    n_previous += 1
            for region, choose in (("all", np.ones(len(points), bool)), ("depth_edge", selected), ("depth_interior", ~selected)):
                for domain, mask in (("geometry", choose), ("flow_close", choose & close)):
                    row = scores.pop((*identity, region, domain))
                    assert int(row["points"]) == np.count_nonzero(mask) and int(row["geometry_points"]) == np.count_nonzero(choose)
                    a = points[mask]
                    near(float(row["zero_pose_error_sum"]), sum(abs(a[:, 3])))
                    for j, model in enumerate(OWNERS):
                        gain, span = pair["fits"][model]
                        step = a[:, 5+2*j]
                        fields = {"pose_error": sum(abs(step*gain-a[:,3])),
                                  "sensor_error": sum(abs(step*gain-a[:,4])),
                                  "pose_residual": sum(abs(step))/span}
                        if domain == "flow_close":
                            flow = a[:, 6+2*j]
                            fields.update(flow_error=sum(abs(flow*gain-a[:,3])), flow_residual=sum(abs(flow))/span)
                        for name, value in fields.items():
                            near(float(row[f"{model}_{name}_sum"]), value)
                    n_rows += 1
            if key in metadata["audit_pairs"]:
                original = samples[f"{key}__sensor"]
                uv = np.rint(samples[f"{key}__points"]).astype(int)
                a, b = [calculate_depth_band(frame, cfg, metadata["tum_sensor_range_m"]) for frame in original]
                np.testing.assert_array_equal(a[uv[:, 1], uv[:, 0]] | b[uv[:, 3], uv[:, 2]], selected)
                n_audit += len(uv)
    assert not scores and n_previous == metadata["checked_previous_tum_scores"]
    return n_previous, n_rows, n_audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    run = args.run
    cfg = doc(SPEC)["video-region-motion"]
    receipt = doc(run / "run.json")
    assert receipt["status"] == "completed" and receipt["stage"] == "video-region-motion"
    assert sha(SPEC) == receipt["source_sha256"][f"tools/research_pilots_20261127/{SPEC.name}"]
    for key, digest in receipt["output_sha256"].items():
        assert sha(run / Path(key).name) == digest
    metadata = doc(run / "inputs.json")
    ext = run.parent / f"external-video-flow-{cfg['external_flow_attempt']:03d}"
    tum = run.parent / f"tum-video-truth-{cfg['tum_truth_attempt']:03d}"
    for parent, names in ((ext, ("per-pair.csv", "by-clip.csv", "residual-histograms.npz")), (tum, ("model-pairs.csv",))):
        for name in names:
            path = f"outputs/part3/research-pilots-20261127/{parent.name}/{name}"
            assert sha(parent / name) == receipt["input_sha256"][path]
    pairs, cells = verify_external(run, ext, metadata)
    previous, rows, audit = verify_tum(run, tum, metadata, cfg)
    proof = dict(status="verified", external_frame_pairs=pairs, external_coverage_rows=cells,
                 external_histogram_check=metadata["previous_histograms"],
                 checked_prior_tum_rows=previous, checked_tum_subgroup_rows=rows,
                 independently_checked_edge_assignments=audit, run_sha256=sha(run / "run.json"))
    text = json.dumps(proof, indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
