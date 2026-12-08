"""Measure independent native SGBM tiles on the existing Middlebury left strip."""

from pathlib import Path
import sys
from time import perf_counter_ns

import cv2
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from stereo_local import match_strip, team_fingerprint
from stereo import match
from stereo_border_control import BASE, image_pair, inputs_for
from stereo_border_support import BORDER_SPEC
from stereo_local_scores import SPEC as LOCAL_SPEC, STAGE as LOCAL_STAGE, allowed, write_csv
from stereo_metric import depth_risk, real_window, remap_error
from stereo_metric_resolution import read_native
from stereo_budget_scores import SPEC, STAGE, write_scores


def bands(height, step, cfg):
    tile_count = cfg["tiles"]
    margin = cfg["vertical_context_native_px"]
    core = height // tile_count
    assert height == core * tile_count and core % step == 0 and margin % step == 0
    extent = core + 2 * margin
    result = []
    for tile in range(tile_count):
        top, bottom = tile * core, (tile + 1) * core
        start = min(max(top - margin, 0), height - extent)
        stop = start + extent
        assert start % step == stop % step == 0
        assert top - start >= min(top, margin) and stop - bottom >= min(height - bottom, margin)
        result.append(dict(tile=tile, native_core_start=top, native_core_stop=bottom, native_crop_start=start,
                           native_crop_stop=stop, quarter_start=top//step, quarter_stop=bottom//step))
    return result


def match_band(left, right, camera, low_width, widths, tile, native_cfg):
    if tile is None:
        return match_strip(left, right, camera, low_width, widths, native_cfg)
    a, b = tile["native_crop_start"], tile["native_crop_stop"]
    scale = native_cfg["mobile_scale"]
    values = match_strip(left[a:b], right[a:b], camera, low_width, widths, native_cfg)
    line = a // scale
    return values[tile["quarter_start"]-line:tile["quarter_stop"]-line].copy()


def quarter_signals(plan, parent, border_cfg):
    left, right, camera = image_pair(plan, border_cfg)
    width = plan["left_width"]
    radius = border_cfg["window"] // 2
    coarse, parameters = match(left, right, camera, "reflect101")
    assert parameters["numDisparities"] == width
    coarse = np.ascontiguousarray(coarse[:, :width])
    lr, backward, active = remap_error(left, right, coarse, camera, "reflect101")
    observed = active & (lr <= border_cfg["left_right_threshold_px"]) & real_window(coarse, left.shape, radius)
    np.testing.assert_array_equal(np.where(observed, coarse, -1.), parent)
    np.testing.assert_array_equal(observed, allowed(parent, camera["doffs"]))

    y, x = np.indices(coarse.shape, dtype=np.float32)
    target = cv2.remap(right, x-coarse, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    gx = cv2.Sobel(left, cv2.CV_32F, 1, 0, ksize=3)[:, :width]
    cm_risk = np.zeros(coarse.shape, dtype=np.float32)
    cm_risk[observed] = depth_risk(coarse[observed], lr[observed], backward[observed], camera)
    photo = np.where(observed, abs(left[:, :width].astype(float) - target)/255., 0.).astype(np.float32)
    gradient = np.where(observed, np.abs(gx)/(4*255.), 0.).astype(np.float32)
    return dict(lr_risk_cm=cm_risk, photo=photo, gradient=gradient)


def measure_scene(plan, info, previous, cfg, native_cfg, border_cfg, rng):
    left, right, camera = read_native(plan)
    low_width = plan["left_width"]
    h, w = left.shape
    assert (h, w) == (info["native_height"], info["native_width"])
    scale = native_cfg["mobile_scale"]
    tiles = bands(h, scale, cfg)
    crop = next(r for r in info["crops"] if r["variant"] == "shared_crop")
    widths = crop["forward_width"], crop["reverse_width"]
    assert widths[0] == widths[1] and min(widths) > info["strip_width_native"]
    pixels_per_row = crop["padded_input_pixels"] // h
    for tile in tiles:
        tile["padded_input_pixels"] = (tile["native_crop_stop"] - tile["native_crop_start"]) * pixels_per_row
    assert len({r["padded_input_pixels"] for r in tiles}) == 1
    tasks = [None, *tiles]
    initial = [match_band(left, right, camera, low_width, widths, tile, native_cfg) for tile in tasks]
    np.testing.assert_array_equal(initial[0], previous["shared_crop"])
    trace = []
    for repeat in range(1, cfg["timed_repetitions"]+1):
        for order, i in enumerate(rng.permutation(len(tasks)).tolist(), start=1):
            now = perf_counter_ns()
            values = match_band(left, right, camera, low_width, widths, tasks[i], native_cfg)
            elapsed = (perf_counter_ns() - now) / 1e6
            np.testing.assert_array_equal(values, initial[i])
            trace.append(dict(scene=plan["scene"], repeat=repeat, order=order, tile=i-1, matching_ms=elapsed))
    stitched = np.concatenate(initial[1:], axis=0)
    assert stitched.shape == previous["quarter"].shape
    signals = quarter_signals(plan, previous["quarter"], border_cfg)
    assert all(np.isfinite(v).all() and (v >= 0).all() for v in signals.values())
    fields = dict(tiled_native=stitched, **signals)
    details = dict(scene=plan["scene"], full_padded_input_pixels=crop["padded_input_pixels"], native_height=h,
                   shared_width=widths[0], quarter_width=low_width, step=scale, tiles=tiles,
                   full_height_exact=True, quarter_exact=True)
    return fields, details, trace


def main():
    cfg = document(SPEC)[STAGE]
    native_cfg = document(LOCAL_SPEC)[LOCAL_STAGE]
    border_cfg = document(BORDER_SPEC)["stereo-border"]
    cv2.setNumThreads(native_cfg["cpu_threads"])
    assert cv2.getNumThreads() == native_cfg["cpu_threads"]
    assert cfg["vertical_context_native_px"] > native_cfg["native_window_px"] // 2
    parent = BASE / f"stereo-local-resolution-{cfg['local_attempt']:03d}"
    border = BASE / f"stereo-border-{cfg['border_attempt']:03d}"
    parent_files = [parent / f for f in ("scenes.json", "matches.npz", "by-scene.csv")]
    registered = document(border / "result.json")
    plans = {v["scene"]: v for v in registered["scenes"] if v["cohort"] == "mobile"}
    assets = [f for plan in plans.values() for f in inputs_for(plan)]
    inputs = [*parent_files, parent / "run.json", border / "run.json", border / "result.json", LOCAL_SPEC, BORDER_SPEC, *assets]
    dependencies = [Path(sys.modules[k].__file__) for k in ("stereo_budget_scores", "stereo_local", "stereo_local_scores", "stereo",
                    "stereo_border_control", "stereo_metric", "stereo_metric_resolution", "stereo_pilots")]
    with run(STAGE, Path(__file__), inputs, dependencies, SPEC) as (folder, cfg):
        bound = document(folder / "run.json")["input_sha256"]
        native_receipt = document(parent / "run.json")
        assert native_receipt["status"] == "completed" and native_receipt["stage"] == LOCAL_STAGE
        for f in parent_files:
            key = f.relative_to(ROOT).as_posix()
            assert bound[key] == native_receipt["output_sha256"][key]
        for f in assets:
            key = f.relative_to(ROOT).as_posix()
            assert bound[key] == native_receipt["input_sha256"][key]
        for f in (LOCAL_SPEC, Path(sys.modules["stereo_local"].__file__)):
            assert dev_core.legacy.sha(f) == native_receipt["source_sha256"][f.relative_to(ROOT).as_posix()]
        border_receipt = document(border / "run.json")
        for f, ledger in ((BORDER_SPEC, border_receipt["source_sha256"]), (border / "result.json", border_receipt["output_sha256"])):
            key = f.relative_to(ROOT).as_posix()
            assert bound[key] == ledger[key]
        matcher = team_fingerprint()
        assert matcher == (registered["team_commit"], registered["team_source_sha256"])
        meta, arrays, timing = [], {}, []
        previous = document(parent / "scenes.json")
        assert set(plans) == {x["scene"] for x in previous["scenes"]}
        rng = np.random.default_rng(cfg["timing_order_seed"])
        with np.load(parent / "matches.npz", allow_pickle=False) as saved:
            for setup in previous["scenes"]:
                scene = setup["scene"]
                old = {key: saved[f"{scene}__{key}"] for key in ("quarter", "shared_crop")}
                field, details, trace = measure_scene(plans[scene], setup, old, cfg, native_cfg, border_cfg, rng)
                arrays.update({f"{scene}__{key}": value for key, value in field.items()})
                meta.append(details)
                timing.extend(trace)
                print(f"{scene}: prior matches reproduced, {len(details['tiles'])} tiles, {len(trace)} timed runs", flush=True)
        assert matcher == team_fingerprint()
        np.savez_compressed(folder / "tiles.npz", **arrays)
        dev_core.dump(folder / "setup.json", dict(scenes=meta, cv_version=cv2.__version__, cv_threads=cv2.getNumThreads(),
                      prior_run=parent.relative_to(ROOT).as_posix(), matcher_commit=matcher[0], matcher_files_sha256=matcher[1]))
        write_csv(folder / "timings.csv", timing)
        write_scores(folder, parent, folder, cfg)


if __name__ == "__main__":
    main()
