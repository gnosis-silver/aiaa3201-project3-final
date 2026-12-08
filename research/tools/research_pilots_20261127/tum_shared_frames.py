"""Replay strict003 on TUM frames shared with the teammate's full-recording evaluation."""

from collections import defaultdict
import csv
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from pilot_io import FORMAL, ROOT, dev_core, document, run
from protocol import CI, calibration
from tum_camera_inputs import ARCHIVE_RECEIPT, CAMERAS, OUT, rectify, selected_images
from nyu import CHECKPOINT, MANIFEST, REPOSITORY, inference


STAGE = "tum-shared-frames"
SPEC = Path(__file__).with_name("tum_shared_frames_spec.json")
PARTNER = ROOT / "sources/partner-deliveries/2026-11-29-tum/shared-frame-metrics.csv"
RANGES = ("partner", "earlier")
METHODS = ("raw", "strict003", "half_strength")
METRICS = ("absrel", "signed", "rmse", "delta1")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def inputs(cfg):
    prepared = OUT / f"tum-camera-inputs-{cfg['input_attempt']:03d}"
    roster = document(prepared / "roster.json")
    archive_records = document(ARCHIVE_RECEIPT)["archives"]
    archives = {name: ROOT / archive_records[name]["path"] for name in cfg["sequences"]}
    roster = {name: roster[name] for name in archives}
    partner = {(r["sequence"], int(r["frame"])): r for r in read_csv(PARTNER)}
    assert len(partner) == len(archives) * cfg["paired_frames_per_sequence"]
    for name, frames in roster.items():
        assert len(frames) == cfg["paired_frames_per_sequence"]
        for frame in frames:
            original = partner[name, frame["frame"]]
            assert float(original["rgb_time"]) == frame["rgb_time"]
            assert all(original[k] == frame[k] for k in ("rgb_file", "depth_file"))
    frozen = document(FORMAL / "FROZEN_PLAN.json")
    assert frozen["primary_method"] == "strict003"
    method = next(m for m in frozen["methods"] if m["id"] == "strict003")
    return archives, roster, partner, frozen, ROOT / method["source"], method["sha256"]


def boot(checkpoint):
    manifest = document(MANIFEST)
    request = ["git", "-C", str(REPOSITORY)]
    head = subprocess.check_output([*request, "rev-parse", "HEAD"], text=True).strip()
    assert head == manifest["repository_commit"]
    assert not subprocess.check_output([*request, "status", "--porcelain"], text=True).strip()
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(REPOSITORY))
    import torch
    from unidepth.models import UniDepthV2

    assert torch.cuda.is_available()
    return UniDepthV2.from_pretrained(str(checkpoint)).cuda().eval(), head


def score(prediction, truth, keep):
    guess = prediction[keep].astype(float)
    goal = truth[keep].astype(float)
    relative = guess / goal
    return dict(pixels=len(guess), absrel=float(np.abs(relative - 1.).mean()), signed=float((relative - 1.).mean()),
                rmse=float(np.sqrt(np.square(guess - goal).mean())),
                delta1=float(np.mean(np.maximum(relative, 1. / relative) < 1.25)))


def reference_regions(truth, cfg):
    low, high = cfg["depth_boundaries_m"]
    return (("all", np.ones_like(truth, dtype=bool)), ("under_2m", truth < low),
            ("2_to_4m", (truth >= low) & (truth < high)), ("4m_or_more", truth >= high))


def score_grid(metadata, label, projections, sensor, support, cfg):
    truth = sensor[CI].astype(np.float32) / np.float32(5000)
    full = support[CI] if support is not None else np.ones(truth.shape, dtype=bool)
    guesses = {name: p[CI] for name, p in projections.items()}
    regions = reference_regions(truth, cfg)
    window = (cfg["surface_window_px"],) * 2
    box = np.ones(window, np.uint8)
    span = cv2.dilate(truth, box) - cv2.erode(truth, box)
    limit = np.maximum(cfg["surface_span_min_m"], cfg["surface_span_relative"] * truth)
    scores = []
    for weighting, (lo, hi) in cfg["depth_ranges_m"].items():
        good = full & (truth >= lo) & (truth <= hi)
        flat = (span <= limit) & cv2.erode(good.astype(np.uint8), box, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
        domains = (*regions, ("smooth_surface", flat), ("other_valid", ~flat))
        # The teammate's metric evaluates unbounded positive raw predictions.
        estimates = {name: np.clip(p, .001, 10.) for name, p in guesses.items()} if weighting == "earlier" else guesses
        for region, mask in domains:
            keep = good & mask
            if int(keep.sum()) >= cfg["minimum_band_pixels"]:
                scores.extend(dict(**metadata, image_grid=label, reference=weighting, region=region, method=name,
                                   **score(depth, truth, keep)) for name, depth in estimates.items())
    return scores


def predictions(model, image, correction):
    original, _ = inference(model, image)
    corrected = calibration.apply(original, correction, image if correction.get("requires_rgb") else None)
    # Geometric interpolation cuts the log-depth change in half at every point.
    half = np.sqrt(original.astype(float) * corrected)
    return dict(zip(METHODS, (original, corrected, half), strict=True))


def plot_examples(folder, number, sequence, image, sensor, estimates, gain):
    import matplotlib.pyplot as plt

    truth = (sensor.astype(float) / 5000.)[CI]
    valid = (truth >= .001) & (truth <= 10.)
    raw, corrected = [estimates[method][CI] for method in METHODS[:2]]
    good = np.where(valid, truth, np.nan)
    high = np.nanquantile(good, .99)
    error = (np.abs(corrected - good) - np.abs(raw - good)) / good * 100.
    limit = max(float(np.nanquantile(abs(error), .98)), .5)
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.55), layout="constrained")
    axes[0].imshow(image[CI])
    for ax, array in zip(axes[1:4], (good, raw, corrected), strict=True):
        panel = ax.imshow(array, cmap="viridis", vmin=0, vmax=high)
    fig.colorbar(panel, ax=axes[1:4], location="bottom", label="Depth (m)", shrink=.55)
    panel = axes[-1].imshow(error, cmap="RdBu_r", vmin=-limit, vmax=limit)
    fig.colorbar(panel, ax=axes[-1], location="bottom", label="AbsRel change (pp)", shrink=.9)
    for ax, label in zip(axes, ("RGB", "Sensor", "Original", "strict003", "Error change"), strict=True):
        ax.set_title(label)
        ax.axis("off")
    fig.suptitle(f"{sequence}, frame {number:02d}   |   Mean AbsRel change {gain * 100:+.2f} pp")
    path = folder / f"{sequence}-example.png"
    fig.savefig(path, dpi=135)
    plt.close(fig)
    return path.name


def readback_partner(rows, partner):
    output = []
    for row in rows:
        if (row["image_grid"], row["reference"], row["region"]) != ("native", "partner", "all") or row["method"] == "half_strength":
            continue
        side = "raw" if row["method"] == "raw" else "strict"
        reference = partner[row["sequence"], row["frame"]]
        assert int(reference[f"{side}_crop_pixels"]) == row["pixels"]
        info = {k: row[k] for k in ("sequence", "frame", "block", "method", "pixels")}
        differences = {}
        for metric in ("absrel", "rmse", "delta1"):
            previous = float(reference[f"{side}_crop_{metric}"])
            differences[f"partner_{metric}"] = previous
            differences[f"local_minus_partner_{metric}"] = row[metric] - previous
        output.append(dict(**info, **differences))
    return output


def summaries(rows, cfg):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = tuple(row[k] for k in ("sequence", "image_grid", "reference", "region"))
        groups[key][row["method"]][row["frame"]] = row
    output, contrasts = [], []
    for key, arms in sorted(groups.items()):
        meta = dict(zip(("sequence", "image_grid", "reference", "region"), key, strict=True))
        base = arms["raw"]
        for method, frames in arms.items():
            assert frames.keys() == base.keys() and all(r["pixels"] == base[i]["pixels"] for i, r in frames.items())
            means = {metric: float(np.mean([r[metric] for r in frames.values()])) for metric in METRICS}
            output.append(dict(**meta, method=method, frames=len(frames), pixels=sum(r["pixels"] for r in frames.values()), **means))
            if method == "raw":
                continue
            diff = np.array([r["absrel"] - base[i]["absrel"] for i, r in frames.items()])
            blocks = sorted({r["block"] for r in frames.values()})
            by_block = np.array([r["block"] for r in frames.values()])
            sums = np.array([diff[by_block == b].sum() for b in blocks])
            sizes = np.array([np.count_nonzero(by_block == b) for b in blocks])
            if len(blocks) >= 5:
                rng = np.random.default_rng(cfg["bootstrap_seed"])
                draws = rng.integers(0, len(blocks), (cfg["bootstrap_repetitions"], len(blocks)))
                low, high = np.quantile(sums[draws].sum(axis=1) / sizes[draws].sum(axis=1), (.025, .975))
            else:
                low, high = None, None
            limit = cfg["large_frame_change_absrel"]
            contrasts.append(dict(**meta, method=method, blocks=len(blocks), frames=len(diff), absrel_change=float(diff.mean()),
                                  ci_low=low, ci_high=high, improved=int((diff < 0).sum()),
                                  worsened=int((diff > 0).sum()), major_regressions=int((diff > limit).sum())))
    return output, contrasts


def matched_grid(name, camera):
    _, distortion = CAMERAS[name.split("_")[0]]
    if not any(distortion):
        return None, None
    maps = cv2.initUndistortRectifyMap(camera, np.asarray(distortion), None, camera, (640, 480), cv2.CV_32FC1)
    x, y = maps
    common = (x >= CI[1].start) & (x < CI[1].stop - 1) & (y >= CI[0].start) & (y < CI[0].stop - 1)
    return maps, common


def run_sequence(folder, model, correction, sequence, records, archive, cfg):
    images, sensors, members = selected_images(archive, sequence, records)
    rectified, sensor_rect, camera = rectify(sequence, images, sensors)
    maps, common = matched_grid(sequence, camera)
    rows, examples = [], []
    for i, row in enumerate(records):
        info = {k: row[k] for k in ("sequence", "frame", "block", "rgb_file", "depth_file")}
        originals = predictions(model, images[i], correction)
        native = score_grid(info, "native", originals, sensors[i], None, cfg)
        rows.extend(native)
        actual = {r["method"]: r["absrel"] for r in native if r["reference"] == "partner" and r["region"] == "all"}
        examples.append((actual["strict003"] - actual["raw"], originals))
        if maps is not None:
            warped = {key: cv2.remap(values.astype(np.float32), *maps, cv2.INTER_LINEAR) for key, values in originals.items()}
            corrected = predictions(model, rectified[i], correction)
            rows.extend(score_grid(info, "native_resampled", warped, sensor_rect[i], common, cfg))
            rows.extend(score_grid(info, "rectified", corrected, sensor_rect[i], common, cfg))
    picture = None
    if sequence in cfg["examples"]:
        deltas = [pair[0] for pair in examples]
        direction = 1 if cfg["examples"][sequence] == "worsened" else -1
        pool = [i for i, delta in enumerate(deltas) if delta * direction > 0]
        middle = float(np.median([deltas[i] for i in pool]))
        choice = min(pool, key=lambda i: abs(deltas[i] - middle))
        value, depths = examples[choice]
        picture = dict(sequence=sequence, frame=choice, absrel_change=value,
                       file=plot_examples(folder, choice, sequence, images[choice], sensors[choice], depths, value))
    return rows, members, picture


def main():
    cfg = document(SPEC)[STAGE]
    archives, roster, partner, frozen, frozen_path, frozen_sha = inputs(cfg)
    prepared = OUT / f"tum-camera-inputs-{cfg['input_attempt']:03d}"
    upstream = [REPOSITORY / "unidepth/models/unidepthv2" / f"{name}.py" for name in ("unidepthv2", "decoder")]
    upstream.append(REPOSITORY / "unidepth/utils/camera.py")
    sources = [Path(sys.modules[k].__file__) for k in ("tum_camera_inputs", "nyu", "protocol", "calibration_models")]
    paths = [ARCHIVE_RECEIPT, PARTNER, prepared / "roster.json", prepared / "source_members.json", MANIFEST,
             frozen_path, CHECKPOINT / "model.safetensors", CHECKPOINT / "config.json", *archives.values()]
    with run(STAGE, Path(__file__), paths, [*sources, *upstream], SPEC) as (folder, cfg):
        bound = document(folder / "run.json")["input_sha256"]
        assert bound[frozen_path.relative_to(ROOT).as_posix()] == frozen_sha
        for file, name in (("model.safetensors", "checkpoint"), ("config.json", "checkpoint_config")):
            assert bound[(CHECKPOINT / file).relative_to(ROOT).as_posix()] == frozen["inputs"][name]["sha256"]
        receipts = document(ARCHIVE_RECEIPT)["archives"]
        for name, path in archives.items():
            assert bound[path.relative_to(ROOT).as_posix()] == receipts[name]["sha256"]
        model, commit = boot(CHECKPOINT)
        correction = document(frozen_path)["model"]
        verified_members = document(prepared / "source_members.json")
        scores, figures = [], []
        for name, archive in archives.items():
            records, members, figure = run_sequence(folder, model, correction, name, roster[name], archive, cfg)
            assert members == verified_members[name], name
            scores.extend(records)
            if figure is not None:
                figures.append(figure)
            print(f"Scored {len(roster[name])} shared frames from {name}.", flush=True)
        partner_check = readback_partner(scores, partner)
        assert len(partner_check) == 2 * len(partner)
        methods, pairs = summaries(scores, cfg)
        for name, entries in (("per-frame", scores), ("partner-check", partner_check),
                              ("summary", methods), ("paired", pairs)):
            dev_core.csvout(folder / f"{name}.csv", entries)
        dev_core.dump(folder / "result.json", dict(frames=len(partner), recordings=len(archives), methods=METHODS,
                      model_commit=commit, model_sha256=frozen_sha, figures=figures, score_rows=len(scores),
                      summary_rows=len(methods), comparison_rows=len(pairs),
                      partner_max_absrel_gap=max(abs(r["local_minus_partner_absrel"]) for r in partner_check)))


if __name__ == "__main__":
    main()
