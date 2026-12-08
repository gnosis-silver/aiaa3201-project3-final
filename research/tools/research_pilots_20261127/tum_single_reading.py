"""Replay the native TUM predictions and record one-reading evaluation inputs."""

from pathlib import Path
import sys

import numpy as np

from pilot_io import FORMAL, ROOT, TOOLS, dev_core, document, run
from protocol import CI, calibration
from tum_camera_inputs import ARCHIVE_RECEIPT, CAMERAS, OUT, selected_images
from tum_shared_frames import CHECKPOINT, MANIFEST, REPOSITORY, boot, predictions, read_csv
from tum_strength_inputs import SPEC as STRENGTH_SPEC, STAGE as STRENGTH_STAGE, cached_frames, frame_ledger, verify_receipt

sys.path.append(str(TOOLS / "research_round8_20261119"))
import sites
from tum_single_reading_scores import FIRST_FRAME, STAGE, SPEC, optimal_scale, pick_readings, ratio_terms, ratios, write_scores


def previous_inputs(cfg):
    prior = OUT / f"tum-strength-inputs-{cfg['strength_input_attempt']:03d}"
    previous = {(r["sequence"], int(r["frame"])): r for r in read_csv(prior / "frame-inputs.csv")}
    return prior, previous


def compare_previous(row, old, tolerance):
    for key in ("rgb_file", "depth_file", "block", "feature_pixels", "near_pixels", "far_pixels", "eval_pixels"):
        assert str(row[key]) == old[key], (row["sequence"], row["frame"], key)
    difference = max(abs(row[k] - float(old[k])) for k in ("raw_absrel", "half_strength_absrel", "strict003_absrel"))
    assert difference <= tolerance, (row["sequence"], row["frame"], difference)
    return difference


def recording(records, images, sensors, cache, model, correction, cfg, mask_cfg, previous, old_samples):
    choices, components, audit, differences = [], [], {}, []
    first, sample = cfg["anchor_frame"], cfg["audit_frame"]
    for i, record in enumerate(records):
        assert i == record["frame"]
        if cache is None:
            estimates = predictions(model, images[i], correction)
        else:
            raw = cache[i]
            corrected = calibration.apply(raw, correction, images[i] if correction.get("requires_rgb") else None)
            estimates = dict(raw=raw, half_strength=np.sqrt(raw.astype(float) * corrected), strict003=corrected)
        sequence = record["sequence"]
        row = frame_ledger(record, sensors[i], estimates, mask_cfg)
        differences.append(compare_previous(row, previous[sequence, i], mask_cfg["prior_absrel_tolerance"]))
        raw, measured = estimates["raw"][CI], sensors[i][CI]
        if i == first:
            for name, arr in (("raw", raw), ("strict", estimates["strict003"][CI]), ("sensor", measured)):
                np.testing.assert_array_equal(arr, old_samples[f"{sequence}__{name}"])
            choices = pick_readings(sequence, images[i], estimates["raw"], estimates["strict003"], sensors[i],
                                    mask_cfg["reference_range_m"])
            first_scale = optimal_scale(ratios(raw, measured, mask_cfg["reference_range_m"]))
            scales = {r["policy"]: r["scale"] for r in choices}
            scales[FIRST_FRAME] = first_scale
            audit["anchor_rgb"] = images[i][CI]
            continue
        elapsed = record["rgb_time"] - records[first]["rgb_time"]
        assert elapsed > 0
        terms = ratio_terms(raw, measured, scales, mask_cfg["reference_range_m"])
        assert terms["pixels"] == row["eval_pixels"]
        components.append(dict(sequence=sequence, frame=i, elapsed_s=elapsed, reference_first_multiplier=first_scale, **terms))
        if i == sample:
            audit.update(later_raw=raw, later_sensor=measured)
    return choices, components, audit, differences


def main():
    cfg = document(SPEC)[STAGE]
    old, previous = previous_inputs(cfg)
    previous_receipt = old / "run.json"
    strength_cfg = document(STRENGTH_SPEC)[STRENGTH_STAGE]
    prepared = OUT / f"tum-camera-inputs-{strength_cfg['input_attempt']:03d}"
    transfer = OUT / f"tum-camera-transfer-{strength_cfg['cache_attempt']:03d}"
    roster_file, members_file = prepared / "roster.json", prepared / "source_members.json"
    roster, members = document(roster_file), document(members_file)
    names = (*strength_cfg["primary_sequences"], strength_cfg["extra_sequence"])
    cached, archives = {}, {}
    archive_metadata = document(ARCHIVE_RECEIPT)["archives"]
    for name in names:
        pair = prepared / f"{name}.npz", transfer / f"{name}-predictions.npz"
        has_native_cache = not any(CAMERAS[name.split("_")[0]][1]) and all(path.is_file() for path in (*pair, transfer / "run.json"))
        if has_native_cache:
            cached[name] = pair
        else:
            archives[name] = ROOT / archive_metadata[name]["path"]
    plan = document(FORMAL / "FROZEN_PLAN.json")
    assert plan["primary_method"] == "strict003"
    entry = next(m for m in plan["methods"] if m["id"] == "strict003")
    correction_path = ROOT / entry["source"]
    checkpoint_files = [CHECKPOINT / name for name in ("model.safetensors", "config.json")]
    old_ledger, samples = old / "frame-inputs.csv", old / "pixel-samples.npz"
    inherited = [ARCHIVE_RECEIPT, roster_file, members_file, MANIFEST, correction_path, *checkpoint_files]
    cached_files = [p for pair in cached.values() for p in pair]
    prior_input_paths = [*inherited, *cached_files, *([transfer / "run.json"] if cached else [])]
    inputs = [*prior_input_paths, *archives.values(), previous_receipt, old_ledger, samples, STRENGTH_SPEC]
    code = [Path(sys.modules[key].__file__) for key in
            ("tum_camera_inputs", "tum_shared_frames", "tum_strength_inputs", "nyu", "protocol",
             "calibration_models", "sites", "tum_single_reading_scores")]
    code.extend(REPOSITORY / name for name in
                ("unidepth/models/unidepthv2/unidepthv2.py", "unidepth/models/unidepthv2/decoder.py", "unidepth/utils/camera.py"))
    with run(STAGE, Path(__file__), inputs, code, SPEC) as (folder, cfg):
        bound = document(folder / "run.json")["input_sha256"]
        verify_receipt(bound, previous_receipt, [old_ledger, samples])
        verify_receipt(bound, previous_receipt, prior_input_paths, "input_sha256")
        verify_receipt(bound, previous_receipt, [STRENGTH_SPEC], "source_sha256")
        assert bound[entry["source"]] == entry["sha256"]
        for name, archive in archives.items():
            assert bound[archive.relative_to(ROOT).as_posix()] == archive_metadata[name]["sha256"]
        model, commit = boot(CHECKPOINT)
        correction = document(correction_path)["model"]
        anchors, components, arrays, differences = [], [], {}, []
        with np.load(samples, allow_pickle=False) as old_samples:
            for name in names:
                if name in cached:
                    images, sensors, cache = cached_frames(*cached[name])
                else:
                    images, sensors, decoded = selected_images(archives[name], name, roster[name])
                    assert decoded == members[name]
                    cache = None
                assert len(images) == len(sensors) == len(roster[name]) == strength_cfg["frames_per_sequence"]
                if cache is not None:
                    assert cache.shape == sensors.shape
                readings, terms, sample_pack, errors = recording(roster[name], images, sensors, cache, model, correction,
                                                                 cfg, strength_cfg, previous, old_samples)
                anchors.extend(readings)
                components.extend(terms)
                arrays.update({f"{name}__{key}": value for key, value in sample_pack.items()})
                differences.extend(errors)
                print(f"{name}: {len(readings)} single-reading alternatives and {len(terms)} later frames", flush=True)
        dev_core.csvout(folder / "anchors.csv", anchors)
        dev_core.csvout(folder / "frame-terms.csv", components)
        np.savez_compressed(folder / "audit-samples.npz", **arrays)
        meta = dict(model_commit=commit, cache_recordings=list(cached), rerun_recordings=list(archives),
                    checked_previous_strength_scores=3 * len(differences), maximum_strength_score_change=max(differences))
        dev_core.dump(folder / "preparation.json", meta)
        write_scores(folder, folder, old, cfg, strength_cfg)


if __name__ == "__main__":
    main()
