"""Check whether two-frame VDA position rules transfer to other frame lags."""

from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

from nyu_residual_verify import rows
from pilot_io import ROOT, dev_core, document, fingerprints, run
from protocol import array_digest
from tum_vda_neighbor_scores import anchors_at_start
from tum_vda_short import OUT, forward, prepare, target_maps, upstream
from tum_video_models import model_receipts, model_transform, original_models
from tum_video_review import point_changes, recording_average, sample
from tum_video_truth import paired


STAGE = "tum-vda-lag"
SPEC = Path(__file__).with_name("tum_vda_lag_spec.json")
RULES = ("default", "shift", "gap", "original")
ARMS = (*RULES, "full32")
CALIBRATIONS = ("frozen_prefix", "same_start_frame")
FIELDS = ("physical_error", "sensor_error", "frozen_error", "zero_sensor_error", "signed_prediction", "pose_signed_motion", "mean_predicted_motion")
EFFECTS = {"gap_minus_default": ("gap", "default"), "original_minus_shift": ("original", "shift"),
           "original_minus_gap": ("original", "gap"), "gap_minus_full32": ("gap", "full32")}


def codes(first, last):
    return dict(zip(RULES, ((0, 1), (first, first + 1), (0, last - first), (first, last)), strict=True))


def pair_key(pair):
    return f"{pair['clip']}__{pair['first']}-{pair['last']}"


def select_pairs(support, opt):
    keep = {*opt["new_lags"], opt["replay_lag"]}
    result = []
    for row in support:
        if row["status"] != "scored":
            continue
        first, last, lag, points = (int(row[k]) for k in ("first", "last", "lag", "checked_points"))
        if lag not in keep:
            continue
        assert 6 <= first < last <= 31 and last - first == lag
        meta = {k: row[k] for k in ("clip", "sequence", "kind", "category")}
        early = "early" if first <= opt["early_start_max"] else "late"
        result.append(dict(**meta, first=first, last=last, lag=lag, points=points, seconds=float(row["time_s"]),
                           start_group=early, codes=codes(first, last)))
    assert len({pair_key(r) for r in result}) == len(result)
    return sorted(result, key=lambda row: (row["clip"], row["first"], row["last"]))


def group_tracks(cases, saved, lags, minimum):
    points = {pair_key(case): saved[pair_key(case)] for case in cases}
    by_start = defaultdict(dict)
    for case in cases:
        if case["lag"] in lags:
            by_start[case["first"]][case["lag"]] = pair_key(case)
    subset = {}
    for by_lag in by_start.values():
        if sorted(by_lag) != lags:
            continue
        tags = list(by_lag.values())
        identities = [t[:, 0].astype(int) + 1000 * t[:, 1].astype(int) for t in (points[tag] for tag in tags)]
        hit = np.intersect1d(np.intersect1d(*identities[:2], assume_unique=True), identities[2], assume_unique=True)
        if len(hit) < minimum:
            continue
        anchors = []
        for tag, pixel_ids in zip(tags, identities, strict=True):
            chosen = np.isin(pixel_ids, hit)
            assert chosen.sum() == len(hit)
            subset[tag] = chosen
            anchors.append(points[tag][chosen][:, (0, 1, 4)])
        for anchor in anchors[1:]:
            np.testing.assert_array_equal(anchor, anchors[0])
    return points, subset


def tracks_geometry(points, settings, comparison):
    z0, z1, sensor = points[:, 4:7].T
    actual, measured = 1 / z1 - 1 / z0, 1 / sensor - 1 / z0
    tight = (abs(z1 - sensor) <= comparison["tight_sensor_pose_gap_m"]) & (points[:, 7] <= comparison["tight_roundtrip_px"])
    known = (abs(actual) >= settings["minimum_direction_signal_per_m"]) & (actual * measured > 0)
    return actual, measured, tight, known


def score_read(read, anchors, prefix_gain, reference_span, ref, domains, minimum, info):
    actual, measured, _, known = ref
    start, end = read.T
    raw_delta = end - start
    values = []
    for name, gain in zip(CALIBRATIONS, (prefix_gain, reference_span / anchors), strict=True):
        estimate = raw_delta * gain
        for domain, keep in domains.items():
            count = int(keep.sum())
            if count < minimum:
                continue
            fields = point_changes(estimate, actual, measured, keep)
            compare = gain * raw_delta[known & keep]
            true = actual[known & keep]
            values.append(dict(**info, calibration=name, domain=domain, points=count, scale=gain, **fields,
                               zero_sensor_error=np.mean(abs(measured[keep])), known_points=len(true),
                               correct_direction_points=int((compare * true > 0.).sum())))
    return values


def read_projection(targets, points, anchor_xy):
    p, q = targets
    x, y = points[:, :2].astype(np.intp).T
    fx, fy = anchor_xy.T
    return np.column_stack((p[y, x].astype(float), sample(q, points[:, 2:4]))), p[fy, fx]


def summarize(scores, geometry):
    groups = defaultdict(list)
    for r in scores:
        joint = r["input_size"], r["lag"], r["kind"], r["calibration"], r["domain"]
        groups[(*joint, "all")].append(r)
        groups[(*joint, r["start_group"])].append(r)
    table = []
    for (size, lag, kind, calibration, domain, starts), group in sorted(groups.items()):
        cases = {name: {r["pair"]: r for r in group if r["arm"] == name} for name in ARMS}
        base = cases["default"]
        assert len(group) == len(base) * len(ARMS) and all(a.keys() == base.keys() for a in cases.values())
        means, differences = {}, {}
        for arm, by_pair in cases.items():
            data = list(by_pair.values())
            known = sum(v["known_points"] for v in data)
            means[arm] = dict(**{field: recording_average(data, field)[0] for field in FIELDS},
                              correct_direction_points=sum(v["correct_direction_points"] for v in data), known_points=known,
                              error_by_recording=recording_average(data, "physical_error")[1])
        for name, (a, b) in EFFECTS.items():
            u, v = cases[a], cases[b]
            deltas = [(r, u[k]["physical_error"] - v[k]["physical_error"]) for k, r in base.items()]
            result = paired(deltas, geometry)
            differences[name] = dict(mean=result["mean"], CI95=result["CI95"], by_recording=result["by_recording"],
                                     pairs_improved=sum(d < -1e-12 for _, d in deltas), pairs_worsened=sum(d > 1e-12 for _, d in deltas))
        table.append(dict(input_size=size, lag=lag, kind=kind, calibration=calibration, domain=domain, starts=starts,
                          clips=len({r["clip"] for r in base.values()}), points=sum(r["points"] for r in base.values()),
                          pairs=len(base), recordings=len({r["sequence"] for r in base.values()}), means=means, effects=differences))
    return table


def plot(path, table, size):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), layout="constrained", sharex=True)
    labels = {"default": "Contiguous from 0", "shift": "Contiguous from source start", "gap": "Source gap from 0",
              "original": "Original source positions", "full32": "Full 32-frame window"}
    palette = dict(zip(ARMS, ("#556978", "#a37b51", "#287c70", "#4776a8", "#6b6275"), strict=True))
    for column, kind in enumerate(("push", "rotation")):
        values = [r for r in table if (r["input_size"], r["kind"], r["calibration"], r["domain"], r["starts"]) ==
                  (size, kind, "frozen_prefix", "geometry", "all")]
        lags = [r["lag"] for r in values]
        ax, effect = axes[:, column]
        for arm in ARMS:
            y = [r["means"][arm]["physical_error"] for r in values]
            ax.plot(lags, y, "o-", ms=3, lw=1.3, color=palette[arm], label=labels[arm])
        ax.plot(lags, [r["means"]["full32"]["frozen_error"] for r in values], "--", lw=1.15, color="#343942", label="Zero change")
        ax.set_title("Forward motion" if kind == "push" else "Rotation-dominant clips")
        for field, label, color in (("gap_minus_default", "Gap from zero vs contiguous", "#287c70"),
                                     ("original_minus_shift", "Original vs shifted contiguous", "#4776a8")):
            intervals = np.array([r["effects"][field]["CI95"] for r in values])
            effect.plot(lags, [r["effects"][field]["mean"] for r in values], "o-", ms=3, lw=1.4, color=color, label=label)
            effect.fill_between(lags, *intervals.T, color=color, alpha=.12)
        effect.axhline(0, color="#343942", lw=.8)
        effect.set(xlabel="Source-frame gap", xticks=lags)
        for a in (ax, effect):
            a.grid(axis="y", alpha=.2)
    axes[0, 0].set_ylabel("Change MAE (1/m)")
    axes[1, 0].set_ylabel("Paired error change (1/m)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    import torch

    opt = document(SPEC)[STAGE]
    short = OUT / f"tum-vda-short-{opt['short_attempt']:03d}"
    scored = OUT / f"tum-vda-short-scores-{opt['short_scores_attempt']:03d}"
    positions = OUT / f"tum-vda-short-positions-{opt['short_positions_attempt']:03d}"
    short_spec = short / "source_snapshot/tum_vda_short_spec.json"
    former_config = document(short_spec)["tum-vda-short"]
    _, neighbor_spec, truth, truth_spec, rgbd = upstream(former_config)
    geometry = document(truth_spec)["tum-video-truth"]
    comparison = document(neighbor_spec)["tum-vda-neighbor-scores"]
    full = OUT / f"tum-video-models-{geometry['model_attempt']:03d}"
    cases = select_pairs(rows(truth / "pair-support.csv"), opt)
    clips = sorted({r["clip"] for r in cases})
    sources = defaultdict(list)
    for case in cases:
        sources[case["clip"]].append(case)
    names = [name + ".npz" for name in clips]
    dependency = {rgbd: names, full: ["result.json", *names], truth: ["pair-support.csv", "calibration.csv", "tracks.npz", "model-pairs.csv"],
                  short: ["result.json", "plan.json"], scored: ["motion-by-clip.csv"], positions: ["scores.csv"]}
    owners, weights = model_receipts(fingerprints)
    assert owners == document(short / "result.json")["models"]
    old_source = document(short / "run.json")["source_sha256"]
    code = [Path(sys.modules[name].__file__) for name in ("tum_vda_short", "tum_vda_neighbor_scores", "tum_video_truth", "tum_video_review",
                                                         "tum_video_models", "tum_video_geometry", "models", "vda_windows", "protocol", "camera_math")]
    code.extend(ROOT / name for name in old_source if name.startswith("sources/repositories/video-depth-anything/"))
    files = [short_spec, neighbor_spec, truth_spec, *(ROOT / key for key in weights),
             *(folder / name for folder, contents in dependency.items() for name in ("run.json", *contents))]
    with run(STAGE, Path(__file__), files, code, SPEC) as (out, opt):
        receipt = document(out / "run.json")
        for folder, contents in dependency.items():
            prior = document(folder / "run.json")
            assert prior["status"] == "completed"
            for name in contents:
                key = (folder / name).relative_to(ROOT).as_posix()
                assert receipt["input_sha256"][key] == prior["output_sha256"][key]
        assert all(receipt["source_sha256"][k] == old_source[k] for k in receipt["source_sha256"].keys() & old_source.keys())
        assert all(receipt["input_sha256"][k] == v for k, v in weights.items())
        dev_core.dump(out / "plan.json", cases)
        hashes = {r["clip"]: r for r in document(full / "result.json")["clips"]}
        prefix = {(r["clip"], int(r["input_size"])): float(r["gain"]) for r in rows(truth / "calibration.csv") if r["model"] == "VDA"}
        prior_scores = {(r["clip"], int(r["first"]), int(r["last"]), int(r["input_size"])): r
                        for r in rows(truth / "model-pairs.csv") if r["model"] == "VDA" and r["domain"] == "geometry"}
        remap = {"real_2": "default", "real_2_original_positions": "original"}
        old_short = {(r["clip"], int(r["input_size"]), remap[r["arm"]], r["calibration"], r["domain"]): r
                     for r in rows(scored / "motion-by-clip.csv") if r["arm"] in remap}
        old_short.update({(r["clip"], int(r["input_size"]), "gap" if r["mode"] == "gaps" else "shift", r["calibration"], r["domain"]): r
                          for r in rows(positions / "scores.csv") if r["frames"] == "2"})
        unused, model, transform_280 = original_models()
        del unused
        from video_depth_anything.motion_module.motion_module import PositionalEncoding

        encoders = [m for m in model.modules() if isinstance(m, PositionalEncoding)]
        assert len(encoders) == 8
        embedding_ids = [id(m.pe) for m in encoders]
        torch.cuda.empty_cache()
        transforms = {280: transform_280, 518: model_transform(518)}
        timings, all_scores, checked_full, checked_short = [], [], 0, 0
        random = np.random.default_rng(opt["order_seed"])
        minimum = geometry["minimum_points_per_pair"]
        quantiles = comparison["initial_range_quantiles"]
        with np.load(truth / "tracks.npz", allow_pickle=False) as tracks, torch.inference_mode():
            for index, clip in enumerate(clips):
                cases_by_clip = sources[clip]
                track_by_key, common = group_tracks(cases_by_clip, tracks, opt["new_lags"], minimum)
                with (np.load(rgbd / f"{clip}.npz", allow_pickle=False) as source,
                      np.load(full / f"{clip}.npz", allow_pickle=False) as baseline):
                    rgb = source["rgb"]
                    assert array_digest(rgb) == hashes[clip]["rgb_sha256"]
                    starts = {i: anchors_at_start({"first": i}, source, geometry) for i in sorted({r["first"] for r in cases_by_clip})}
                    arrays = {}
                    for size in opt["input_sizes"]:
                        frames = prepare(rgb, transforms[size])
                        full_output = baseline[f"{size}_VDA"]
                        assert array_digest(full_output) == hashes[clip]["predictions_sha256"][f"{size}_VDA"]
                        if index == 0:
                            warm, _ = forward(model, encoders, frames, dict(source_frames=[6, 7], encoding_positions=[0, 1]))
                            del warm
                        for case in cases_by_clip:
                            key = pair_key(case)
                            points = track_by_key[key]
                            start, stop = case["first"], case["last"]
                            anchors, anchor_reference = starts[start]
                            assert len(points) == case["points"] and set(map(tuple, anchors)).isdisjoint(map(tuple, points[:, :2]))
                            reference_span = np.diff(np.quantile(anchor_reference, quantiles))[0]
                            ref = tracks_geometry(points, geometry, comparison)
                            domains = dict(geometry=np.ones(len(points), bool), tight=ref[2])
                            if key in common:
                                domains["shared_starts_and_points"] = common[key]
                            unique = list(dict.fromkeys(case["codes"].values()))
                            order = {step: dict(source_frames=[start, stop], encoding_positions=list(step), target_slots=[0, 1]) for step in unique}
                            maps = {}
                            for i in random.permutation(len(unique)):
                                step = unique[i]
                                prediction, runtime = forward(model, encoders, frames, order[step])
                                maps[step] = target_maps(prediction, rgb.shape[1:3], order[step])
                                del prediction
                                assert [id(m.pe) for m in encoders] == embedding_ids
                                timings.append(dict(pair=key, input_size=size, lag=case["lag"], kind=case["kind"],
                                                    pos0=step[0], pos1=step[1], **runtime))
                            readout = {method: maps[step] for method, step in case["codes"].items()}
                            readout["full32"] = full_output[[start, stop]]
                            for method, targets in readout.items():
                                reads, anchor_values = read_projection(targets, points, anchors)
                                width = np.diff(np.quantile(anchor_values, quantiles))[0]
                                assert width > 1e-6 and reference_span > 0.
                                arrays[f"{size}/{start}-{stop}/{method}/reads"] = reads
                                arrays[f"{size}/{start}-{stop}/{method}/anchors"] = anchor_values
                                identity = {k: case[k] for k in ("clip", "sequence", "kind", "lag", "first", "last", "start_group")}
                                values = score_read(reads, width, prefix[clip, size], reference_span, ref, domains, minimum,
                                                    dict(**identity, pair=key, arm=method, input_size=size))
                                for row in values:
                                    prior = None
                                    if method == "full32" and row["calibration"] == "frozen_prefix" and row["domain"] == "geometry":
                                        prior = prior_scores[clip, start, stop, size]
                                        checked_full += 1
                                    if method in RULES and case["lag"] == opt["replay_lag"]:
                                        prior = old_short[clip, size, method, row["calibration"], row["domain"]]
                                        checked_short += 1
                                    if prior is not None:
                                        assert int(prior["points"]) == row["points"]
                                        fields = ("physical_error", "sensor_error", "frozen_error", "mean_predicted_motion")
                                        for field in fields:
                                            assert abs(float(prior[field]) - row[field]) <= opt["prior_score_tolerance"], (key, method, field)
                                all_scores.extend(values)
                np.savez_compressed(out / f"{clip}.npz", **arrays)
                print(f"{clip}: {len(cases_by_clip)} reference pairs on two input sizes", flush=True)
        assert checked_full == len(cases) * len(opt["input_sizes"]) and checked_short == len(old_short)
        dev_core.csvout(out / "pair-scores.csv", all_scores)
        dev_core.csvout(out / "runtime.csv", timings)
        table = summarize(all_scores, geometry)
        plot(out / "position-by-frame-gap.png", table, opt["primary_size"])
        dev_core.dump(out / "result.json", dict(protocol=opt["protocol"], gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                      clips=len(clips), pairs=len(cases), point_pairs=sum(r["points"] for r in cases), score_rows=len(all_scores),
                      inference_calls=len(timings), reproduced_full32_rows=checked_full, reproduced_prior_short_rows=checked_short,
                      timing=[dict(size=s, median_forward_ms=np.median([r["forward_ms"] for r in timings if r["input_size"] == s]),
                                   maximum_allocated_mib=max(r["allocated_peak_bytes"] for r in timings if r["input_size"] == s) / 2**20)
                              for s in opt["input_sizes"]], quality=table))


if __name__ == "__main__":
    main()
