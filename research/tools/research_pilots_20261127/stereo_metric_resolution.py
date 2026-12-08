"""Test whether higher sampling or finer disparity quantization restores centimeter accuracy."""

from collections import defaultdict
from pathlib import Path
import sys
from time import perf_counter

from pilot_io import dev_core, document, run
from stereo import build_matcher, consistency, usable
from stereo_border_control import BASE, inputs_for
from stereo_border_support import BORDER_SPEC, parse_middlebury_calibration
from stereo_metric import make_score, measures, range_reference, real_window, summarize_totals

import cv2
import numpy as np


SPEC = Path(__file__).with_name("stereo_metric_resolution_spec.json")


def rematch(left, right, camera, low_width, scale, window):
    matcher, params = build_matcher("sgbm", dict(camera, ndisp=low_width * scale))
    assert params["numDisparities"] == low_width * scale
    matcher.setBlockSize(window)
    matcher.setP1(8 * window * window)
    matcher.setP2(32 * window * window)
    matcher.setDisp12MaxDiff(params["disp12MaxDiff"] * scale)
    matcher.setSpeckleWindowSize(params["speckleWindowSize"] * scale**2)
    matcher.setSpeckleRange(params["speckleRange"] * scale)
    radius = window // 2
    border = params["numDisparities"] + radius

    def predict(a, b):
        padded = [cv2.copyMakeBorder(im, 0, 0, border, 0, cv2.BORDER_REFLECT_101) for im in (a, b)]
        result = matcher.compute(*padded)
        return result[:, border:].astype(np.float32) / 16

    forward = predict(left, right)
    reverse = np.ascontiguousarray(predict(right[:, ::-1], left[:, ::-1])[:, ::-1])
    lr, _, active = consistency(forward, reverse, left, right, camera)
    keep = active & (lr <= scale) & real_window(forward, left.shape, radius)
    bounds = np.s_[1::scale, 1:low_width * scale:scale]
    output = np.where(keep[bounds], forward[bounds] / scale, -1.).astype(np.float32)
    return output, dict(search_width_px=matcher.getNumDisparities(), P1=matcher.getP1(), P2=matcher.getP2(),
                        speckle_window_size=matcher.getSpeckleWindowSize(), speckle_range_px=matcher.getSpeckleRange(), lr_limit_px=scale)


def read_native(scene):
    a, b, path = inputs_for(scene)
    images = []
    for path_input in (a, b):
        rgb = cv2.imread(str(path_input), cv2.IMREAD_COLOR)
        assert rgb is not None
        images.append(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY))
    assert images[0].shape == images[1].shape
    return *images, parse_middlebury_calibration(path)


def summarize_paired(rows, cfg):
    tally = defaultdict(list)
    for row in rows:
        if row["visible"] == 0 or row["positions"] != "common":
            continue
        tally[(row["window_px"], row["band"], row["method"])].append(row)
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    effects = []
    for (window, band, method), items in tally.items():
        if method == "native":
            for other in ("quarter", "native_quantized_to_quarter"):
                base = tally[window, band, other]
                assert [r["scene"] for r in items] == [r["scene"] for r in base]
                assert all(a["visible"] == b["visible"] for a, b in zip(items, base, strict=True))
                for cm in cfg["depth_tolerance_cm"]:
                    key = f"good_{cm}cm"
                    difference = np.array([(a[key] - b[key]) / b["visible"] for a, b in zip(items, base, strict=True)])
                    indices = rng.integers(0, len(base), (cfg["bootstrap_repetitions"], len(base)))
                    effects.append(dict(window_px=window, band=band, comparison=f"native_minus_{other}", cm=cm, scenes=len(base),
                                        mean=float(difference.mean()), CI95=np.quantile(difference[indices].mean(axis=1), [.025, .975]),
                                        pooled_extra_correct=sum(x[key] - y[key] for x, y in zip(items, base, strict=True)),
                                        better_scenes=int((difference > 0).sum()), worse_scenes=int((difference < 0).sum())))
    return effects


def main():
    args = document(SPEC)["stereo-metric-resolution"]
    parent = BASE / f"stereo-metric-{args['metric_attempt']:03d}"
    border = BASE / f"stereo-border-{args['border_attempt']:03d}"
    registered = document(border / "result.json")
    plans = [r for r in registered["scenes"] if r["cohort"] == "mobile"]
    assert len(plans) == 11
    paths = [BORDER_SPEC, parent / "run.json", parent / "result.json", border / "run.json", border / "result.json"]
    for plan in plans:
        files = inputs_for(plan)
        paths.extend([*files, files[-1].with_name("disp0.pfm"), border / plan["output"]])
    source = [Path(sys.modules[k].__file__) for k in ("stereo_metric", "stereo", "stereo_border_support", "stereo_border_control", "stereo_pilots")]
    with run("stereo-metric-resolution", Path(__file__), paths, source, SPEC) as (folder, cfg):
        run_hashes = document(folder / "run.json")["input_sha256"]
        for prior in (parent, border):
            receipt = document(prior / "run.json")
            assert receipt["status"] == "completed"
            for field in ("input_sha256", "output_sha256"):
                assert all(run_hashes[k] == v for k, v in receipt[field].items() if k in run_hashes)
        team_paths = [Path(sys.modules[name].__file__) for name in ("aiaa3201_depth.common", "aiaa3201_depth.part1_stereo")]
        team_digests = {p.name: dev_core.legacy.sha(p) for p in team_paths}
        assert registered["team_source_sha256"] == team_digests
        scale = document(BORDER_SPEC)["stereo-border"]["mobile_scale"]
        results, counts, settings, archive = [], [], [], {}
        bands = [("all", -np.inf, np.inf)]
        limits = [0., *cfg["distance_band_upper_m"], np.inf]
        bands.extend((f"{low:g}-{high:g}m", low, high) for low, high in zip(limits[:-1], limits[1:], strict=True))
        for scene in plans:
            name = scene["scene"]
            left, right, native = read_native(scene)
            width = scene["left_width"]
            assert all(a == b * scale for a, b in zip(left.shape, scene["image_hw"], strict=True))
            camera = dict(native, focal_px=native["focal_px"] / scale, doffs=native["doffs"] / scale)
            with np.load(border / scene["output"], allow_pickle=False) as z:
                arrays = {k: z[k] for k in ("reference", "visible", "outside", "inside_unconfirmed")}
                quarter = z["reflect_full_lr"]
            reference = range_reference(scene, arrays["reference"], arrays["visible"], camera, scale)
            original = make_score(arrays, quarter, camera, reference)
            old = usable(quarter, camera).ravel()
            for window in cfg["native_windows_px"]:
                start = perf_counter()
                high, controls = rematch(left, right, native, width, scale, window)
                assert high.shape == quarter.shape
                quantized = np.where(high > 0, np.round(high * 16) / 16, -1.).astype(np.float32)
                new = usable(high, camera).ravel()
                assert np.array_equal(new, usable(quantized, camera).ravel())
                both = old & new
                choice = {"quarter": original, "native": make_score(arrays, high, camera, reference),
                          "native_quantized_to_quarter": make_score(arrays, quantized, camera, reference)}
                info = dict(cohort=scene["cohort"], scene=name, family=name, window_px=window)
                for band, lo, hi in bands:
                    truth = original["truth_m"]
                    zone = np.ones(len(truth), bool) if band == "all" else (truth >= lo) & (truth < hi)
                    eligible = np.flatnonzero(both & zone)
                    for method, data in choice.items():
                        only = old & ~new if method == "quarter" else new & ~old
                        all_output = old if method == "quarter" else new
                        for support, points in (("common", eligible), ("all_output", np.flatnonzero(all_output & zone)),
                                                ("unique", np.flatnonzero(only & zone))):
                            values = measures(data, points, cfg)
                            results.append(dict(**info, band=band, method=method, positions=support,
                                                reference=int((original["visible"] & zone).sum()), **values))
                counts.append(dict(**info, quarter_outputs=int(old.sum()), native_outputs=int(new.sum()), common_outputs=int(both.sum()),
                                   quarter_only=int((old & ~new).sum()), native_only=int((new & ~old).sum()), elapsed_s=perf_counter()-start))
                settings.append(dict(**info, **controls))
                archive[f"{name}_{window}"] = high
            print(f"{name}: native SGBM replayed at both window sizes", flush=True)
        assert team_digests == {p.name: dev_core.legacy.sha(p) for p in team_paths}
        np.savez_compressed(folder / "native-on-reference-grid.npz", **archive)
        dev_core.csvout(folder / "per-scene.csv", results)
        dev_core.csvout(folder / "output-overlap.csv", counts)
        dev_core.dump(folder / "settings.json", settings)
        dev_core.dump(folder / "result.json", dict(scenes=len(plans), native_variants=cfg["native_windows_px"],
                      metrics=summarize_totals(results, ("window_px", "band", "positions", "method")),
                      paired=summarize_paired(results, cfg), team_source_sha256=team_digests,
                      scope="Matched source-pixel coordinates, fixed 2021 left strip and structure-light reference. Native 5 and 21 px "
                            "windows are fixed controls rather than tuned methods. Quantization occurs after selection and only changes the assigned depth."))


if __name__ == "__main__":
    main()
