"""Build the native TUM frame ledger for an out-of-recording strength test."""

from pathlib import Path
import sys

import numpy as np

from pilot_io import FORMAL, ROOT, dev_core, document, run
from protocol import CI, calibration
from tum_camera_inputs import ARCHIVE_RECEIPT, CAMERAS, OUT, selected_images
from tum_shared_frames import CHECKPOINT, MANIFEST, REPOSITORY, boot, predictions, read_csv, score


STAGE = "tum-strength-inputs"
SPEC = Path(__file__).with_name("tum_strength_spec.json")


def verify_receipt(bound, receipt, paths, field="output_sha256"):
    prior = document(receipt)
    assert prior["status"] == "completed", receipt
    for file in paths:
        key = file.relative_to(ROOT).as_posix()
        assert bound[key] == prior[field][key], key


def frame_ledger(record, sensor, estimates, cfg):
    raw = estimates["raw"][CI]
    lo, hi = cfg["feature_boundaries_m"]
    assert np.isfinite(raw).all() and (raw > 0).all()
    feature = dict(feature_pixels=raw.size, near_pixels=int(np.count_nonzero(raw < lo)),
                   far_pixels=int(np.count_nonzero(raw >= hi)))
    reference = sensor[CI].astype(np.float32) / np.float32(5000)
    a, b = cfg["reference_range_m"]
    valid = (reference >= a) & (reference <= b)
    assert np.count_nonzero(valid) >= 400
    losses = {f"{method}_absrel": score(depth[CI], reference, valid)["absrel"]
              for method, depth in estimates.items()}
    return dict(**{k: record[k] for k in ("sequence", "frame", "block", "rgb_file", "depth_file")},
                **feature, eval_pixels=int(np.count_nonzero(valid)), **losses)


def cached_frames(input_path, cache_path):
    with np.load(input_path, allow_pickle=False) as pack:
        rgb, sensor = pack["rgb"], pack["depth_uint16"]
    with np.load(cache_path, allow_pickle=False) as pack:
        raw = pack["auto_raw"]
    return rgb, sensor, raw


def validate_previous(row, previous, tolerance):
    latest = {}
    for method in ("raw", "half_strength", "strict003"):
        old = previous[row["sequence"], int(row["frame"]), method]
        assert all(row[k] == old[k] for k in ("rgb_file", "depth_file"))
        assert row["eval_pixels"] == int(old["pixels"])
        difference = abs(row[f"{method}_absrel"] - float(old["absrel"]))
        assert difference <= tolerance, (row["sequence"], row["frame"], method, difference)
        latest[method] = difference
    return latest


def main():
    cfg = document(SPEC)[STAGE]
    prepared = OUT / f"tum-camera-inputs-{cfg['input_attempt']:03d}"
    cached = OUT / f"tum-camera-transfer-{cfg['cache_attempt']:03d}"
    shared = OUT / f"tum-shared-frames-{cfg['shared_attempt']:03d}"
    sequences = (*cfg["primary_sequences"], cfg["extra_sequence"])
    roster_path = prepared / "roster.json"
    members_path = prepared / "source_members.json"
    roster, members = document(roster_path), document(members_path)
    archive_metadata = document(ARCHIVE_RECEIPT)["archives"]
    prepared_run, cache_run, shared_run = (d / "run.json" for d in (prepared, cached, shared))
    # Freiburg 3 is already on its native rectified grid. Freiburg 1 must replay its original RGB.
    cache_paths = {}
    for sequence in sequences:
        sources = (prepared / f"{sequence}.npz", cached / f"{sequence}-predictions.npz")
        if not any(CAMERAS[sequence.split("_")[0]][1]) and all(p.is_file() for p in (*sources, cache_run)):
            cache_paths[sequence] = sources
    archives = {seq: ROOT / archive_metadata[seq]["path"] for seq in sequences if seq not in cache_paths}
    checkpoints = [CHECKPOINT / name for name in ("model.safetensors", "config.json")]
    frozen = document(FORMAL / "FROZEN_PLAN.json")
    assert frozen["primary_method"] == "strict003"
    entry = next(item for item in frozen["methods"] if item["id"] == "strict003")
    correction_path = ROOT / entry["source"]
    shared_table = shared / "per-frame.csv"
    previous = {(r["sequence"], int(r["frame"]), r["method"]): r for r in read_csv(shared_table)
                if (r["image_grid"], r["reference"], r["region"]) == ("native", "partner", "all")}
    assert len(previous) == len(cfg["primary_sequences"]) * cfg["frames_per_sequence"] * 3
    inputs = [ARCHIVE_RECEIPT, roster_path, members_path, prepared_run, shared_run, shared_table,
              MANIFEST, correction_path, *archives.values(), *checkpoints]
    if cache_paths:
        inputs.extend([cache_run, *(p for pair in cache_paths.values() for p in pair)])
    code = [Path(sys.modules[key].__file__) for key in
            ("tum_camera_inputs", "tum_shared_frames", "nyu", "protocol", "calibration_models")]
    code.extend(REPOSITORY / name for name in
                ("unidepth/models/unidepthv2/unidepthv2.py", "unidepth/models/unidepthv2/decoder.py", "unidepth/utils/camera.py"))
    with run(STAGE, Path(__file__), inputs, code, SPEC) as (folder, cfg):
        bound = document(folder / "run.json")["input_sha256"]
        verify_receipt(bound, prepared_run, [roster_path, members_path, *(a for a, _ in cache_paths.values())])
        verify_receipt(bound, shared_run, [shared_table])
        verify_receipt(bound, shared_run, [MANIFEST, roster_path, correction_path, *checkpoints], "input_sha256")
        assert bound[entry["source"]] == entry["sha256"]
        for file, name in zip(checkpoints, ("checkpoint", "checkpoint_config"), strict=True):
            assert bound[file.relative_to(ROOT).as_posix()] == frozen["inputs"][name]["sha256"]
        for seq, archive in archives.items():
            assert bound[archive.relative_to(ROOT).as_posix()] == archive_metadata[seq]["sha256"]
        if cache_paths:
            verify_receipt(bound, cache_run, [b for _, b in cache_paths.values()])
            verify_receipt(bound, cache_run, [MANIFEST, correction_path, *checkpoints, *(a for a, _ in cache_paths.values())],
                           "input_sha256")
        model, commit = boot(CHECKPOINT)
        correction = document(correction_path)["model"]
        samples, rows, evidence, previous_deltas = {}, [], {}, []
        for sequence in sequences:
            records = roster[sequence]
            assert len(records) == cfg["frames_per_sequence"]
            if sequence in cache_paths:
                rgb, sensor, cache = cached_frames(*cache_paths[sequence])
            else:
                rgb, sensor, decoded = selected_images(archives[sequence], sequence, records)
                assert decoded == members[sequence]
                cache = None
            assert len(rgb) == len(sensor) == len(records)
            if cache is not None:
                assert cache.shape == sensor.shape
            for i, record in enumerate(records):
                assert record["frame"] == i
                if cache is None:
                    estimates = predictions(model, rgb[i], correction)
                else:
                    raw = cache[i]
                    strict = calibration.apply(raw, correction, rgb[i] if correction.get("requires_rgb") else None)
                    estimates = dict(raw=raw, half_strength=np.sqrt(raw.astype(float) * strict), strict003=strict)
                row = frame_ledger(record, sensor[i], estimates, cfg)
                rows.append(row)
                if sequence in cfg["primary_sequences"]:
                    previous_deltas.extend(validate_previous(row, previous, cfg["prior_absrel_tolerance"]).values())
                if i == 0:
                    for key, value in (("raw", estimates["raw"]), ("strict", estimates["strict003"]), ("sensor", sensor[i])):
                        samples[f"{sequence}__{key}"] = np.ascontiguousarray(value[CI])
            route = "native_replay" if cache is None else "existing_native_prediction"
            evidence[sequence] = dict(frames=len(records), input_route=route)
            print(f"{sequence}: {len(records)} frames via {route}", flush=True)
        np.savez_compressed(folder / "pixel-samples.npz", **samples)
        dev_core.csvout(folder / "frame-inputs.csv", rows)
        dev_core.dump(folder / "result.json", dict(frames=len(rows), recordings=evidence, model_commit=commit,
                      previous_native_scores_compared=len(previous_deltas), maximum_absrel_difference=max(previous_deltas)))


if __name__ == "__main__":
    main()
