"""Compare monocular misses with real two-view evidence on frozen thin strips."""

from collections import Counter
import csv
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import warnings

import cv2
import numpy as np

from pilot_io import FORMAL, ROOT, dev_core, document, run

ROUND_TOOLS = ROOT / "tools/research_round33_20261120"
import os
TEAM = Path(os.environ.get("AIAA3201_TEAM_REPO", Path(__file__).resolve().parents[4]))
sys.path[:0] = [str(ROUND_TOOLS), str(TEAM / "src")]
from aiaa3201_depth.part1_stereo import build_matcher
from freeze_sites import ASPECTS, strips
from phase_paths import CHECKPOINT, MANIFEST, OUT, REPOSITORY, calibration, decode_pfm, read_rgb, scene_files
from predict import CANVASES, Runner, k_at
from score import EDGE, FRACTION, SECTION_FOOT, binoc_edges, profiles


STAGE = "stereo-thin-structure"
SPEC = Path(__file__).with_name("stereo_thin_structure_spec.json")
REFERENCE_RECEIPT = ROOT / "outputs/part3/round11-20261119/score-006/result.json"
METHODS = ("legacy_high", "direct_high", "stereo_work", "stereo_high", "stereo_native")


def strip_center(site):
    along = np.median(site["line"])
    across = np.median((np.asarray(site["lo"]) + site["hi"]) / 2)
    return np.array((across, along) if site["axis"] == "x" else (along, across))


def profile_pixels(site):
    length = max(b - a for a, b in zip(site["lo"], site["hi"], strict=True)) + 1 + 2 * SECTION_FOOT
    along = site["line"]
    across = [range(lo - SECTION_FOOT, lo - SECTION_FOOT + length) for lo in site["lo"]]
    return {(i, j) if site["axis"] == "x" else (j, i) for j, row in zip(along, across, strict=True) for i in row}


def independent_strips(rgb, disparity, original, cfg):
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255., cv2.COLOR_RGB2LAB)
    # The Round 33 selector expects a visibility map. A constant mask removes that ranking and filter.
    neutral = np.ones(disparity.shape, dtype=bool)
    extra = []
    for kind in ("rod", "print"):
        prior = [s for s in original if s["kind"] == kind]
        used = [strip_center(s) for s in prior]
        occupied = set.union(set(), *(profile_pixels(s) for s in prior))
        count = 0
        queue = [r for axis in ASPECTS for r in strips(disparity, neutral, lab, axis, kind)]
        for _, _, site in sorted(queue, key=lambda row: -row[0]):
            center = strip_center(site)
            if any(np.linalg.norm(center - prior) < cfg["extra_site_spacing_work_px"] for prior in used):
                continue
            pixels = profile_pixels(site)
            if not pixels.isdisjoint(occupied):
                continue
            site.pop("right_fraction")
            extra.append(site)
            used.append(center)
            occupied.update(pixels)
            count += 1
            if count == cfg["extra_sites_per_kind_and_scene"]:
                break
    return extra


def centers(size, extent):
    return np.floor((np.arange(size) + .5) * extent / size).astype(int)


def reference_centers(left, right, x, y):
    truth = left[y, x].astype(np.float64)
    valid = np.isfinite(truth) & (truth > 0)
    target = x - np.where(valid, truth, 0.)
    inside = valid & (target >= 0) & (target < right.shape[1] - 1)
    column = np.clip(np.floor(target), 0, right.shape[1] - 2).astype(int)
    low, high = (right[y, column + i].astype(np.float64) for i in (0, 1))
    available = inside & np.isfinite(low) & np.isfinite(high) & (low > 0) & (high > 0)
    low, high = np.where(available, low, 0.), np.where(available, high, 0.)
    comparable = available & (abs(high - low) <= 1.5)
    other = low + (target - column) * (high - low)
    gap = other - truth
    limit = np.minimum(1.5, .015 * truth)
    labels = np.select((~valid, ~inside, ~available, ~comparable, abs(gap) <= limit, gap > limit),
                       ("invalid_left", "outside", "unknown_right", "right_edge", "covisible", "nearer_right"),
                       default="inconsistent")
    return truth, target, labels


def real_windows(disparity, direction, radius):
    h, w = disparity.shape
    y, x = np.ogrid[:h, :w]
    target = x + direction * disparity
    return ((disparity > 0) & (x >= radius) & (x < w - radius) & (y >= radius) & (y < h - radius)
            & (target >= radius) & (target <= w - 1 - radius))


def sgbm(left, right, disparity_count, block):
    """Use the team's matcher in both directions and require real patch support."""
    inputs = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in (left, right)]
    matcher, settings = build_matcher("sgbm", {"ndisp": disparity_count})
    assert block == settings["blockSize"]
    radius = block // 2
    pad = settings["numDisparities"] + radius

    def search(a, b):
        padded = [cv2.copyMakeBorder(im, 0, 0, pad, 0, cv2.BORDER_REFLECT101) for im in (a, b)]
        return matcher.compute(*padded)[:, pad:].astype(np.float32) / 16

    start = perf_counter()
    a, b = inputs
    forward = search(a, b)
    reverse = np.ascontiguousarray(search(b[:, ::-1], a[:, ::-1])[:, ::-1])
    y, x = np.indices(forward.shape, dtype=np.float32)
    target_x = x - forward
    reverse_real = real_windows(reverse, 1, radius)
    reverse_value = cv2.remap(reverse, target_x, y, cv2.INTER_LINEAR)
    reverse_support = cv2.remap(reverse_real.astype(np.float32), target_x, y, cv2.INTER_LINEAR) > .999
    real = real_windows(forward, -1, radius)
    kept = real & reverse_support & (abs(forward - reverse_value) <= 1.)
    return np.where(real, forward, np.nan), np.where(kept, forward, np.nan), perf_counter() - start


def down_sample_disparity(disp, shape, sx):
    rows, cols = (centers(n, size) for n, size in zip(shape, disp.shape, strict=True))
    return disp[np.ix_(rows, cols)].astype(np.float64) / sx


def run_direct_mono(runner, resized, native, native_k):
    height, width = CANVASES[1]
    if native.shape[0] > native.shape[1]:
        height, width = width, height
    h, w = resized.shape[:2]
    top, left = (height - h) // 2, (width - w) // 2
    canvas = np.pad(resized, ((top, height - h - top), (left, width - w - left), (0, 0)), mode="reflect")
    box = (left, top, w, h)
    camera = k_at(native_k, box, native)
    pads, after = runner.get_paddings(canvas.shape[:2], runner.model.shape_constraints["ratio_bounds"])
    bounds = runner.model.shape_constraints
    factor, model_size = runner.get_resize_factor(after, (bounds["pixels_min"], bounds["pixels_max"]))
    assert pads == (0, 0, 0, 0) and factor == 1 and model_size == canvas.shape[:2]
    torch = runner.torch
    tensor = torch.from_numpy(canvas).permute(2, 0, 1).contiguous()
    runner.seen = None
    torch.cuda.synchronize()
    start = perf_counter()
    with torch.inference_mode():
        predicted = runner.model.infer(tensor, camera=torch.tensor(camera, dtype=torch.float32))
    torch.cuda.synchronize()
    seconds = perf_counter() - start
    assert runner.seen == canvas.shape[:2]
    depth = predicted["depth"][0, 0, top:top + h, left:left + w].float().cpu().numpy()
    assert depth.shape == (h, w) and np.isfinite(depth).all() and (depth > 0).all()
    return depth, seconds


def longest(flags):
    run_length = best = 0
    for flag in flags:
        run_length = run_length + 1 if flag else 0
        best = max(best, run_length)
    return best


def section_edges(profile, site, flank_minimum):
    width = np.asarray(site["hi"]) - site["lo"] + 1
    foot = SECTION_FOOT
    rows = np.arange(len(width))[:, None]
    columns = np.arange(profile.shape[-1])
    center_mask = abs(columns - foot - (width[:, None] - 1) / 2.) <= np.maximum(.5, (width[:, None] - 1) * .24)
    near_side = profile[:, 1:6]
    far_side = profile[rows, foot - 1 + width[:, None] + np.arange(3, 8)]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="All-NaN slice encountered")
        positive_area_height = np.nanmedian(np.where(center_mask, profile, np.nan), axis=1)
        surround = np.maximum(np.nanmedian(near_side, axis=1), np.nanmedian(far_side, axis=1))
    change = np.diff(profile, axis=1)
    up = change[:, foot - 3:foot + 2]
    down = -change[rows, foot - 1 + width[:, None] + np.arange(-2, 3)]
    lead = (up >= EDGE).any(axis=1)
    trail = (down >= EDGE).any(axis=1)
    supported = (np.isfinite(near_side).sum(axis=1) >= flank_minimum) & (np.isfinite(far_side).sum(axis=1) >= flank_minimum)
    height = positive_area_height - surround
    return lead, trail, supported & lead & trail & (height >= np.log1p(.03))


def counts(rows):
    summary = []
    for roster in ("original", "left_only", "all"):
        in_roster = [r for r in rows if roster == "all" or r["roster"] == roster]
        for method in METHODS:
            uses_stereo = method.startswith("stereo_")
            selected = [r for r in in_roster if r["method"] == method]
            rods = [r for r in selected if r["kind"] == "rod"]
            planes = [r for r in selected if r["kind"] == "print"]
            comparison = "legacy_high" if method in ("legacy_high", "direct_high", "stereo_work") else "direct_high"
            after_miss = [r for r in rods if not r[f"{comparison}_detected"]]
            accepted = [r for r in after_miss if r["certified" if uses_stereo else "detected"]]
            summary.append(dict(roster=roster, method=method, reference_mono=comparison, rods=len(rods),
                                profiles_detected=sum(r["detected"] for r in rods),
                                certified=sum(r["certified"] for r in rods) if uses_stereo else None,
                                comparison_missed=len(after_miss),
                                missed_covisible=sum(r["covisible_continuous"] for r in after_miss),
                                missed_center_correct=sum(r["correct_continuous"] for r in after_miss) if uses_stereo else None,
                                missed_restored=len(accepted), restored_sites=[r["site"] for r in accepted],
                                restored_scenes=sorted({r["scene"] for r in accepted}),
                                print_strips=len(planes), false_profiles=sum(r["detected"] for r in planes),
                                new_false_profiles=sum(r["detected"] and not r[f"{comparison}_detected"] for r in planes)))
    return summary


def prepare_runner(receipts):
    commit = subprocess.check_output(["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"], text=True).strip()
    assert commit == document(MANIFEST)["repository_commit"]
    assert not subprocess.check_output(["git", "-C", str(REPOSITORY), "status", "--porcelain"], text=True).strip()
    for filename, key in (("config.json", "checkpoint_config"), ("model.safetensors", "checkpoint")):
        path = (CHECKPOINT / filename).relative_to(ROOT).as_posix()
        assert receipts[path] == document(FORMAL / "FROZEN_PLAN.json")["inputs"][key]["sha256"]
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(REPOSITORY))
    import torch
    from unidepth.models import UniDepthV2
    from unidepth.models.unidepthv2 import unidepthv2

    warnings.filterwarnings("ignore", message="!! self.resolution_level not set, using default bounds !!")
    model = UniDepthV2.from_pretrained(str(CHECKPOINT)).cuda().eval()
    return Runner(model, torch, unidepthv2)


def scene_data(name, working, k, retained_high, runner, cfg):
    files = scene_files(name)
    camera = calibration(files["calib.txt"])
    ndisp = next(line for line in files["calib.txt"].read_text().splitlines() if line.startswith("ndisp="))
    ndisp = int(ndisp.split("=", 1)[1])
    left, right = [read_rgb(files[f"im{i}.png"]) for i in (0, 1)]
    dh, dw = working.shape[:2]
    h, w = left.shape[:2]
    refs = tuple(decode_pfm(files[f"disp{i}.pfm"].read_bytes())[0] for i in (0, 1))
    assert left.shape == right.shape and (h, w) == refs[0].shape == refs[1].shape
    c = camera["left"]
    assert c == camera["right"] and camera["doffs_px"] == 0
    assert (w, h) == (c.width, c.height) or (name == "ladder1" and (h, w) == (c.width, c.height))
    native_k = np.array([[c.fx, 0., c.cx], [0., c.fy, c.cy], [0., 0., 1.]])
    fb = camera["baseline_m"] * c.fx
    np.testing.assert_array_equal(cv2.resize(left, (dw, dh), interpolation=cv2.INTER_AREA), working)
    high_size = round(dw * 1.4), round(dh * 1.4)
    high_rgb = [cv2.resize(im, high_size, interpolation=cv2.INTER_AREA) for im in (left, right)]
    direct, seconds = run_direct_mono(runner, high_rgb[0], left, native_k)
    times = {"scene": name, "direct_high_gpu_seconds": seconds, "legacy_high_replayed": retained_high is None}
    if retained_high is None:
        retained_high, *_ = runner(working, k, 0, 0, "reflect", "given", high=True)
    depth = {"legacy_high": retained_high, "direct_high": cv2.resize(direct, (dw, dh), interpolation=cv2.INTER_LINEAR)}
    forward, kept = {}, {}
    pairings = (("stereo_work", working, cv2.resize(right, (dw, dh), interpolation=cv2.INTER_AREA)),
                ("stereo_high", *high_rgb), ("stereo_native", left, right))
    for method, a, b in pairings:
        sx = a.shape[1] / w
        raw, accepted, elapsed = sgbm(a, b, int(np.ceil(ndisp * sx)), cfg["sgbm_window"])
        forward[method], kept[method] = [down_sample_disparity(d, (dh, dw), sx) for d in (raw, accepted)]
        depth[method] = fb / kept[method]
        times[method + "_seconds"] = elapsed
    return depth, forward, kept, refs, times, fb


def score_site(name, identifier, site, roster, depth, forward, kept, refs, cfg):
    lo, hi, line = (np.asarray(site[k]) for k in ("lo", "hi", "line"))
    mid = (lo + hi) // 2
    y, x = (line, mid) if site["axis"] == "x" else (mid, line)
    h, w = refs[0].shape
    dh, dw = depth["legacy_high"].shape
    native_y, native_x = centers(dh, h)[y], centers(dw, w)[x]
    truth, rx, visibility = reference_centers(*refs, native_x, native_y)
    assert np.isfinite(truth).all() and (truth > 0).all()
    n = len(line)
    threshold = int(np.ceil(FRACTION * n))
    visible = visibility == "covisible"
    records, section_rows, packet = [], [], {}
    for method, prediction in depth.items():
        profile = profiles(prediction, site)
        packet[method] = profile
        lead, trail, edges = section_edges(profile, site, cfg["minimum_flank_samples"])
        measured = kept[method][y, x] if method in kept else np.full(n, np.nan)
        raw = forward[method][y, x] if method in forward else np.full(n, np.nan)
        tolerance = cfg["native_center_error_px"]
        correct = visible & (abs(measured - truth) <= tolerance)
        good_raw = visible & (abs(raw - truth) <= tolerance)
        good_relaxed = visible & (abs(measured - truth) <= cfg["native_center_sensitivity_px"])
        if method in ("legacy_high", "direct_high"):
            previous = binoc_edges(profile, site)
            assert float(previous["continuity03"]) == longest(edges) / n
        values = dict(scene=name, site=identifier, roster=roster, kind=site["kind"], axis=site["axis"],
                      width_work_px=site["width_px"], sections=n, method=method)
        records.append(dict(**values, center_covisible=int(visible.sum()), center_kept=int(np.isfinite(measured).sum()),
                            center_correct=int(correct.sum()), center_correct_before_lr=int(good_raw.sum()),
                            both_edge_sections=int(edges.sum()), certified_sections=int((correct & edges).sum()),
                            covisible_continuous=longest(visible) >= threshold, correct_continuous=longest(correct) >= threshold,
                            detected=longest(edges) >= threshold, certified=longest(correct & edges) >= threshold,
                            certified_relaxed=longest(good_relaxed & edges) >= threshold))
        for i in range(n):
            section_rows.append(dict(**values, index=i, left_x_native=int(native_x[i]), y_native=int(native_y[i]),
                                     right_x_ref_native=float(rx[i]), reference_disparity_native=float(truth[i]),
                                     reference_visibility=visibility[i], forward_disparity_native=float(raw[i]),
                                     kept_disparity_native=float(measured[i]), leading_edge=bool(lead[i]), trailing_edge=bool(trail[i]),
                                     both_edges_and_contrast=bool(edges[i]), center_correct=bool(correct[i]),
                                     center_correct_relaxed=bool(good_relaxed[i])))
    for record in records:
        for comparison in records[:2]:
            record[comparison["method"] + "_detected"] = comparison["detected"]
    return records, section_rows, packet


def main():
    frozen, inference, scoring = (OUT / "freeze-002", OUT / "inference-001", OUT / "score-001")
    original = [r for r in document(frozen / "sites.json") if r["domain"] == "stereo"]
    paths = {r["scene"]: scene_files(r["scene"]) for r in original}
    cached = {r["scene"]: inference / f"{r['scene']}.npz" for r in original if r["sites"]}
    attached = {frozen: [frozen / "sites.json", *[frozen / f"{n}.npz" for n in paths]], inference: list(cached.values()),
                scoring: [scoring / "per_site.csv"]}
    refs = [REFERENCE_RECEIPT, MANIFEST, CHECKPOINT / "config.json", CHECKPOINT / "model.safetensors"]
    refs.extend(p for files in paths.values() for p in files.values())
    for folder, files in attached.items():
        refs.extend([folder / "run.json", *files])
    sources = [Path(sys.modules[k].__file__) for k in ("freeze_sites", "phase_paths", "predict", "score", "paths31",
                                                       "research_round17_20261119.correspondences", "protocol", "dev_core")]
    team = [Path(sys.modules[k].__file__) for k in ("aiaa3201_depth.part1_stereo", "aiaa3201_depth.common")]
    team_hashes = {p.name: dev_core.legacy.sha(p) for p in team}
    cv2.setNumThreads(2)
    with run(STAGE, Path(__file__), refs, sources, SPEC) as (folder, cfg):
        receipts = document(folder / "run.json")["input_sha256"]
        for source, files in attached.items():
            receipt = document(source / "run.json")
            assert receipt["status"] == "completed"
            for path in files:
                key = path.relative_to(ROOT).as_posix()
                assert receipts[key] == receipt["output_sha256"][key]
        asset_hashes = document(REFERENCE_RECEIPT)["input_sha256"]
        assert all(receipts[p.relative_to(ROOT).as_posix()] == asset_hashes[p.relative_to(ROOT).as_posix()]
                   for files in paths.values() for p in files.values())
        with attached[scoring][0].open(encoding="utf-8", newline="") as stream:
            expected = {(row["scene"], int(row["site"])): row["high3"] == "True"
                        for row in csv.DictReader(stream) if row["domain"] == "stereo"}
        roster = {}
        for row in original:
            name, fixed = row["scene"], row["sites"]
            with np.load(frozen / f"{name}.npz", allow_pickle=False) as packet:
                extra = independent_strips(packet["rgb"], packet["disparity"], fixed, cfg)
            roster[name] = {"original": fixed, "left_only": extra}
        dev_core.dump(folder / "sites.json", roster)
        print("Frozen new sites:", Counter(s["kind"] for lists in roster.values() for s in lists["left_only"]), flush=True)
        runner = prepare_runner(receipts)
        scores, sections, profiles_to_save, timings = [], [], {}, []
        for name, cohorts in roster.items():
            if not any(cohorts.values()):
                continue
            with np.load(frozen / f"{name}.npz", allow_pickle=False) as packet:
                working, k, reference = packet["rgb"], packet["k"], packet["disparity"]
            retained_high = None
            if name in cached:
                with np.load(cached[name], allow_pickle=False) as packet:
                    retained_high = packet["high"]
            depth, forward, kept, references, times, fb = scene_data(name, working, k, retained_high, runner, cfg)
            h, w = references[0].shape
            dh, dw = working.shape[:2]
            native = references[0][np.ix_(centers(dh, h), centers(dw, w))].astype(np.float64)
            native[~np.isfinite(native) | (native <= 0)] = np.nan
            np.testing.assert_array_equal(native, reference)
            timings.append(times)
            for label, sites in cohorts.items():
                for j, site in enumerate(sites):
                    tag = f"{name}-{label}-{j:02d}"
                    rows, cross, packet = score_site(name, tag, site, label, depth, forward, kept, references, cfg)
                    if label == "original":
                        assert rows[0]["detected"] == expected[name, j], tag
                    scores.extend(rows)
                    sections.extend(cross)
                    profiles_to_save.update({f"{tag}/{k}": v for k, v in packet.items()})
                    profiles_to_save[f"{tag}/ref"] = profiles(fb / native, site)
            print(f"{name}: {len(cohorts['original'])} original and {len(cohorts['left_only'])} left-only profiles", flush=True)
        assert team_hashes == {p.name: dev_core.legacy.sha(p) for p in team}
        assert len(expected) == sum(len(cohorts["original"]) for cohorts in roster.values())
        dev_core.csvout(folder / "site-scores.csv", scores)
        dev_core.csvout(folder / "sections.csv", sections)
        dev_core.csvout(folder / "timings.csv", timings)
        np.savez_compressed(folder / "profiles.npz", **profiles_to_save)
        dev_core.dump(folder / "result.json", dict(protocol=cfg["protocol"], site_rows=len(scores), section_rows=len(sections),
                      historical_high_checks=len(expected), team_sha256=team_hashes, summary=counts(scores)))


if __name__ == "__main__":
    main()
