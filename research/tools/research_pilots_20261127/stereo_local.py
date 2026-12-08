"""Measure the cost of rerunning native SGBM only near the Middlebury left strip."""

import os
import platform
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

import cv2
import numpy as np

from pilot_io import ROOT, dev_core, document, run

TEAM = Path(
    os.environ.get(
        "AIAA3201_TEAM_REPO",
        Path(__file__).resolve().parents[3],
    )
)
sys.path.insert(0, str(TEAM / "src"))
from aiaa3201_depth import common as team_common, part1_stereo as team_matcher

from stereo import consistency
from stereo_border_control import BASE, inputs_for
from stereo_metric import real_window
from stereo_metric_resolution import read_native
from stereo_local_scores import VARIANTS, SPEC, STAGE, write_csv, write_scores


def crop_sizes(w, strip, disparity_width, radius, context):
    assert 0 < strip < w and context >= radius + 2
    forward = min(w, strip + context)
    reverse = min(w, strip + disparity_width + context)
    assert forward >= min(w, strip + radius + 2)
    assert reverse >= min(w, strip + disparity_width + radius + 2)
    return dict(zip(VARIANTS[1:], ((w, w), (reverse, reverse), (forward, reverse)), strict=True))


def match_strip(left, right, camera, low_width, widths, cfg):
    scale, window = cfg["mobile_scale"], cfg["native_window_px"]
    strip = low_width * scale
    matcher, settings = team_matcher.build_matcher("sgbm", dict(camera, ndisp=strip))
    assert matcher.getMinDisparity() == 0 and settings["numDisparities"] == strip
    matcher.setBlockSize(window)
    matcher.setP1(8 * window ** 2)
    matcher.setP2(32 * window ** 2)
    matcher.setDisp12MaxDiff(settings["disp12MaxDiff"] * scale)
    matcher.setSpeckleWindowSize(settings["speckleWindowSize"] * scale ** 2)
    matcher.setSpeckleRange(settings["speckleRange"] * scale)
    radius = window // 2
    border = strip + radius

    def predict(a, b):
        a, b = (cv2.copyMakeBorder(im, 0, 0, border, 0, cv2.BORDER_REFLECT_101) for im in (a, b))
        return matcher.compute(a, b)[:, border:]

    fwd, rev = widths
    forward = np.ascontiguousarray(predict(left[:, :fwd], right[:, :fwd])[:, :strip], dtype=np.float32) / 16.
    backward = predict(right[:, :rev][:, ::-1], left[:, :rev][:, ::-1])[:, ::-1][:, :strip]
    reverse = np.ascontiguousarray(backward, dtype=np.float32) / 16.
    # Positive disparity keeps the reverse lookup within the same left prefix.
    lr, _, active = consistency(forward, reverse, left[:, :strip], right[:, :strip], camera)
    keep = active & (lr <= scale) & real_window(forward, left.shape, radius)
    sample = np.s_[1::scale, 1:strip:scale]
    return np.where(keep[sample], forward[sample] / scale, -1.).astype(np.float32)


def team_fingerprint():
    commit = subprocess.check_output(["git", "-C", str(TEAM), "rev-parse", "HEAD"], text=True).strip()
    modules = (team_common, team_matcher)
    files = [Path(m.__file__).resolve() for m in modules]
    assert all(file.is_relative_to(TEAM.resolve() / "src") for file in files)
    return commit, {file.name: dev_core.legacy.sha(file) for file in files}


def scene_matches(scene, archived, cfg, rng):
    left, right, native = read_native(scene)
    height, width = left.shape
    scale, radius = cfg["mobile_scale"], cfg["native_window_px"] // 2
    low_width = scene["left_width"]
    strip = low_width * scale
    assert (height, width) == tuple(v * scale for v in scene["image_hw"])
    sizes = crop_sizes(width, strip, strip, radius, cfg["context_px"])
    predictions = {method: match_strip(left, right, native, low_width, sizes[method], cfg) for method in sizes}
    np.testing.assert_array_equal(predictions["full_native"], archived)
    seconds = []
    for repeat in range(cfg["timed_repetitions"]):
        for order, method in enumerate(rng.permutation(list(sizes)).tolist()):
            begin = perf_counter_ns()
            estimate = match_strip(left, right, native, low_width, sizes[method], cfg)
            elapsed = (perf_counter_ns() - begin) / 1e6
            np.testing.assert_array_equal(estimate, predictions[method])
            seconds.append(dict(scene=scene["scene"], repetition=repeat+1, order_in_repetition=order+1,
                                variant=method, matching_ms=elapsed))
    row = dict(scene=scene["scene"], native_height=height, native_width=width, strip_width_native=strip,
               disparity_width_native=strip, real_window_radius=radius, reflected_border_width=strip+radius,
               focal_baseline_quarter_m_px=float(native["focal_px"] * native["baseline"] / (1000 * scale)),
               doffs_quarter_px=float(native["doffs"] / scale),
               crops=[dict(variant=method, forward_width=fwd, reverse_width=rev,
                           padded_input_pixels=2 * height * (fwd + rev + 2 * (strip + radius)))
                      for method, (fwd, rev) in sizes.items()],
               ground_truth_sample_start_xy=[1, 1], sampling_step=scale, archived_full_exact=True)
    return row, predictions, seconds


def main():
    cfg = document(SPEC)[STAGE]
    cv2.setNumThreads(cfg["cpu_threads"])
    assert cv2.getNumThreads() == cfg["cpu_threads"]
    border = BASE / f"stereo-border-{cfg['border_attempt']:03d}"
    native = BASE / f"stereo-metric-resolution-{cfg['native_attempt']:03d}"
    mix = BASE / f"stereo-metric-review-{cfg['mix_review_attempt']:03d}"
    border_results = border / "result.json"
    registered = document(border_results)
    prior_native = native / "native-on-reference-grid.npz"
    prior_mix = mix / "coverage-preserving-mix.csv"
    plans = [row for row in registered["scenes"] if row["cohort"] == "mobile"]
    assert len(plans) == 11
    assert document(native / "result.json")["native_variants"] == [5, cfg["native_window_px"]]
    parent_files = ((border, [border_results, *(border / s["output"] for s in plans)]),
                    (native, [prior_native, native / "result.json", native / "settings.json"]),
                    (mix, [prior_mix, mix / "result.json"]))
    input_files = [*(f for root, assets in parent_files for f in (root / "run.json", *assets)),
                   *(f for scene in plans for f in inputs_for(scene))]
    sources = [Path(sys.modules[name].__file__) for name in ("stereo", "stereo_border_control", "stereo_metric",
               "stereo_metric_resolution", "stereo_local_scores", "stereo_pilots")]
    with run(STAGE, Path(__file__), input_files, sources, SPEC) as (folder, cfg):
        input_sha = document(folder / "run.json")["input_sha256"]
        for parent, assets in parent_files:
            receipt = document(parent / "run.json")
            assert receipt["status"] == "completed"
            for path in assets:
                key = path.relative_to(ROOT).as_posix()
                assert input_sha[key] == receipt["output_sha256"][key]
        prior_input_sha = document(native / "run.json")["input_sha256"]
        for plan in plans:
            for path in inputs_for(plan):
                key = path.relative_to(ROOT).as_posix()
                assert input_sha[key] == prior_input_sha[key]
        team = team_fingerprint()
        assert team == (registered["team_commit"], registered["team_source_sha256"])

        metadata, times, matched = [], [], {}
        rng = np.random.default_rng(cfg["order_seed"])
        with np.load(prior_native, allow_pickle=False) as archived:
            for plan in plans:
                name = plan["scene"]
                old = archived[f"{name}_{cfg['native_window_px']}"]
                setup, estimates, trace = scene_matches(plan, old, cfg, rng)
                with np.load(border / plan["output"], allow_pickle=False) as before:
                    for key in ("reference", "visible", "outside", "inside_unconfirmed"):
                        matched[f"{name}__{key}"] = before[key]
                    matched[f"{name}__quarter"] = before["reflect_full_lr"]
                matched.update({f"{name}__{k}": data for k, data in estimates.items()})
                metadata.append(setup)
                times.extend(trace)
                print(f"{name}: exact whole-image replay, {len(trace)} timed runs", flush=True)

        assert team == team_fingerprint()
        np.savez_compressed(folder / "matches.npz", **matched)
        dev_core.dump(folder / "scenes.json", dict(scenes=metadata, cv_version=cv2.__version__, cv_threads=cv2.getNumThreads(),
                      numpy_version=np.__version__, cpu=platform.processor(), os=platform.platform(),
                      variants=list(VARIANTS), matcher_commit=team[0], matcher_files_sha256=team[1]))
        write_csv(folder / "timings.csv", times)
        write_scores(folder, folder, cfg, prior_mix=prior_mix)


if __name__ == "__main__":
    main()
