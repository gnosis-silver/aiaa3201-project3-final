"""Isolate a shift of timeline position from the gaps between the position codes."""

from collections import defaultdict
from pathlib import Path
import sys

from pilot_io import ROOT, dev_core, document, fingerprints, run
from protocol import array_digest
from nyu_residual_verify import rows
from tum_vda_neighbor_scores import anchors_at_start, CALIBRATIONS
from tum_vda_short import OUT, STAGE as REPLAY, forward, prepare, target_maps, upstream
from tum_vda_short_scores import STAGE as SCORES
from tum_video_models import model_receipts, model_transform, original_models
from tum_video_review import point_changes, recording_average, sample

import numpy as np


STAGE = "tum-vda-short-positions"
SPEC = Path(__file__).with_name("tum_vda_short_positions_spec.json")
INTERVENTIONS = ("shift", "gaps")


def arms_for(case, count):
    source = case["orders"][f"real_{count}"]
    first = case["first"]
    order = {"shift": list(range(first, first + count)), "gaps": [i - first for i in source["source_frames"]]}
    return {name: {**source, "encoding_positions": position} for name, position in order.items()}


def scoring_inputs(case, packet, points, geometry, comparison):
    xy, inverse = anchors_at_start(case, packet, geometry)
    z0, z1, zsensor = points[:, 4:7].T
    pose, sensor = 1 / z1 - 1 / z0, 1 / zsensor - 1 / z0
    tight = (np.abs(zsensor - z1) <= comparison["tight_sensor_pose_gap_m"]) & (points[:, 7] <= comparison["tight_roundtrip_px"])
    quantiles = comparison["initial_range_quantiles"]
    reference_span = np.diff(np.quantile(inverse, quantiles))[0]
    return xy, pose, sensor, tight, reference_span


def results_for(start, end, values, refs, prefix_gain, geometry, comparison, ident):
    _, pose, sensor, tight, reference_span = refs
    span = np.diff(np.quantile(values, comparison["initial_range_quantiles"]))[0]
    assert span > 1e-6
    gains = (prefix_gain, reference_span / span)
    records = []
    for name, gain in zip(CALIBRATIONS, gains, strict=True):
        estimate = (end - start) * gain
        for domain, mask in (("geometry", np.ones_like(tight)), ("tight", tight)):
            if mask.sum() >= geometry["minimum_points_per_pair"]:
                result = point_changes(estimate, pose, sensor, mask)
                records.append(dict(**ident, calibration=name, domain=domain, points=int(mask.sum()), gain=gain,
                                    **result, correct_mean_direction=bool(result["signed_prediction"] * result["pose_signed_motion"] > 0.)))
    return records


def summarize(ledger, main):
    groups = defaultdict(list)
    for row in ledger:
        groups[row["input_size"], row["kind"], row["calibration"], row["domain"], row["frames"]].append(row)
    known = {(r["input_size"], r["kind"], r["calibration"], r["domain"]): r for r in main}
    result = []
    for (size, kind, calibration, domain, frames), values in sorted(groups.items()):
        before = known[size, kind, calibration, domain]
        arms = {}
        for name, code in (("default", f"real_{frames}"), ("original", f"real_{frames}_original_positions")):
            record = before["methods"][code]
            arms[name] = dict(physical_error=record["means"]["physical_error"], sensor_error=record["means"]["sensor_error"],
                              signed_prediction=record["means"]["signed_prediction"], clips_correct=record["clips_correct_direction"])
        for mode in INTERVENTIONS:
            records = [r for r in values if r["mode"] == mode]
            assert len(records) == before["clips"]
            arms[mode] = dict(physical_error=recording_average(records, "physical_error")[0],
                              sensor_error=recording_average(records, "sensor_error")[0],
                              signed_prediction=recording_average(records, "signed_prediction")[0],
                              clips_correct=sum(r["correct_mean_direction"] for r in records),
                              by_recording=recording_average(records, "physical_error")[1])
        result.append(dict(size=size, kind=kind, calibration=calibration, domain=domain, frames=frames, clips=before["clips"], arms=arms))
    return result


def main():
    import torch

    options = document(SPEC)[STAGE]
    replay = OUT / f"{REPLAY}-{options['replay_attempt']:03d}"
    scored = OUT / f"{SCORES}-{options['scores_attempt']:03d}"
    replay_spec = replay / "source_snapshot/tum_vda_short_spec.json"
    base = document(replay_spec)[REPLAY]
    _, neighbor_spec, truth, truth_spec, rgbd = upstream(base)
    comparison = document(neighbor_spec)["tum-vda-neighbor-scores"]
    geometry = document(truth_spec)["tum-video-truth"]
    plan = document(replay / "plan.json")
    owners, weights = model_receipts(fingerprints)
    original = document(replay / "result.json")
    assert original["models"] == owners
    previous_hash = {r["clip"]: r["rgb_sha256"] for r in original["cases"]}
    files = [f"{case['clip']}.npz" for case in plan]
    dependencies = {replay: ["plan.json", "result.json"], scored: ["result.json"], rgbd: files, truth: ["calibration.csv", "tracks.npz"]}
    sources = [Path(sys.modules[key].__file__) for key in ("tum_vda_short", "tum_vda_short_scores", "models", "vda_windows", "tum_video_review",
                                                         "tum_video_geometry", "tum_vda_neighbor_scores")]
    source_bindings = document(replay / "run.json")["source_sha256"]
    sources.extend(ROOT / p for p in source_bindings if p.startswith("sources/repositories/video-depth-anything/"))
    bound_files = [replay_spec, neighbor_spec, truth_spec, *(ROOT / name for name in weights),
                   *(folder / key for folder, names in dependencies.items() for key in ("run.json", *names))]
    with run(STAGE, Path(__file__), bound_files, sources, SPEC) as (out, opts):
        bound = document(out / "run.json")
        for folder, members in dependencies.items():
            receipt = document(folder / "run.json")
            assert receipt["status"] == "completed"
            for name in members:
                k = (folder / name).relative_to(ROOT).as_posix()
                assert bound["input_sha256"][k] == receipt["output_sha256"][k]
        assert all(bound["input_sha256"][k] == v for k, v in weights.items())
        assert all(bound["source_sha256"][p] == source_bindings[p] for p in bound["source_sha256"].keys() & source_bindings.keys())
        prior_gains = {(r["clip"], int(r["input_size"])): float(r["gain"]) for r in rows(truth / "calibration.csv") if r["model"] == "VDA"}
        dav2, model, tr280 = original_models()
        del dav2
        from video_depth_anything.motion_module.motion_module import PositionalEncoding

        encoders = [m for m in model.modules() if isinstance(m, PositionalEncoding)]
        assert len(encoders) == 8
        original_buffers = [id(m.pe) for m in encoders]
        torch.cuda.empty_cache()
        transforms = {280: tr280, 518: model_transform(518)}
        all_scores, input_plan, samples = [], [], {}
        with np.load(truth / "tracks.npz", allow_pickle=False) as tracks, torch.inference_mode():
            for case in plan:
                clip = case["clip"]
                points = tracks[f"{clip}__{case['first']}-{case['last']}"]
                assert len(points) == case["points"]
                x, y = points[:, :2].astype(int).T
                with np.load(rgbd / f"{clip}.npz", allow_pickle=False) as packet:
                    rgb = packet["rgb"]
                    refs = scoring_inputs(case, packet, points, geometry, comparison)
                assert array_digest(rgb) == previous_hash[clip]
                ax, ay = refs[0].T
                for size in base["input_sizes"]:
                    frames = prepare(rgb, transforms[size])
                    for count in (2, 8):
                        for mode, order in arms_for(case, count).items():
                            pred, _ = forward(model, encoders, frames, order)
                            before, after = target_maps(pred, rgb.shape[1:3], order)
                            del pred
                            assert all(id(m.pe) == k for m, k in zip(encoders, original_buffers, strict=True))
                            start, end = before[y, x].astype(float), sample(after, points[:, 2:4])
                            values = before[ay, ax]
                            ident = dict(clip=clip, sequence=case["sequence"], kind=case["kind"], input_size=size, mode=mode, frames=count)
                            key = f"{clip}/{size}_{count}_{mode}"
                            samples[f"{key}/start_end"] = np.column_stack((start, end))
                            samples[f"{key}/anchors"] = values
                            input_plan.append(dict(**ident, **order))
                            all_scores.extend(results_for(start, end, values, refs, prior_gains[clip, size], geometry, comparison, ident))
                print(f"{clip}: separated source spacing and shift", flush=True)
        summary = summarize(all_scores, document(scored / "result.json")["quality"])
        dev_core.dump(out / "positions.json", input_plan)
        np.savez_compressed(out / "point-reads.npz", **samples)
        dev_core.csvout(out / "scores.csv", all_scores)
        dev_core.dump(out / "result.json", dict(protocol=opts["protocol"], clips=len(plan), inference_calls=len(input_plan),
                      score_rows=len(all_scores), summary=summary))


if __name__ == "__main__":
    main()
