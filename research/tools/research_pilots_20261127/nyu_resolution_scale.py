"""Transfer default-size scale to larger UniDepthV2 predictions on unseen scenes."""

from collections import Counter
from pathlib import Path
import sys
from time import perf_counter
import warnings

import cv2
import h5py
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from nyu_precision_resolution import CHECKPOINT, DATA, DEVELOPMENT, EDGE_COUNTS, MANIFEST, OUT, REPOSITORY, SCORES
from nyu_precision_resolution import Inference, STAGE as PRECISION, baseline_rows, boundary_scores, reference_edges
from nyu_scoring_protocol import CV
from protocol import CI, OLD_INPUTS, array_digest, calibration, cv_tables, scene_sample
from evaluate_nyu import evaluate_image


STAGE = "nyu-resolution-scale"
SPEC = Path(__file__).with_name("nyu_resolution_scale_spec.json")
DEFAULT, LARGE = "default_amp", "larger_amp"
ARMS = ("default", "larger", "larger_fixed", "larger_default_scale", "larger_flat_scale", "default_strict")
PAIRS = (
    ("larger", "default"),
    ("larger_fixed", "larger"),
    ("larger_fixed", "default"),
    ("larger_default_scale", "larger"),
    ("larger_default_scale", "larger_fixed"),
    ("larger_default_scale", "default"),
    ("larger_flat_scale", "larger_default_scale"),
    ("larger_default_scale", "default_strict"),
)


def freeze_factor(prior, design):
    factors = []
    for item in design:
        i = item["image_id"]
        with np.load(prior / f"{i:04}.npz", allow_pickle=False) as f:
            a, b = (f[f"depth_{name}"][CI].astype(np.float64) for name in (DEFAULT, LARGE))
        assert np.isfinite(a).all() and np.isfinite(b).all() and min(a.min(), b.min()) > 0
        factors.append(dict(**item, log_factor=np.mean(np.log(a) - np.log(b))))
    return float(np.exp(np.median([r["log_factor"] for r in factors]))), factors


def timed_predictions(raw, large, fixed, rgb, model, cfg):
    estimates, overhead = {"default": raw, "larger": large}, {}
    start = perf_counter()
    estimates["larger_fixed"] = large * fixed
    overhead["larger_fixed"] = (perf_counter() - start) * 1000

    begin = perf_counter()
    a, b = (np.log(p[CI].astype(float)) for p in (raw, large))
    ratios = a - b
    image_factor = float(np.exp(ratios.mean()))
    shared_seconds = perf_counter() - begin
    estimates["larger_default_scale"] = large * image_factor
    overhead["larger_default_scale"] = (perf_counter() - begin) * 1000

    flat_start = perf_counter()
    kernel = np.ones((cfg["flat_window_px"],) * 2, dtype=np.uint8)
    threshold = np.log(cfg["flat_depth_ratio"])
    flat = (cv2.dilate(a, kernel) - cv2.erode(a, kernel) <= threshold)
    flat &= (cv2.dilate(b, kernel) - cv2.erode(b, kernel) <= threshold)
    support = float(flat.mean())
    use_full = support < cfg["flat_min_fraction"]
    flat_factor = image_factor if use_full else float(np.exp(ratios[flat].mean()))
    estimates["larger_flat_scale"] = large * flat_factor
    overhead["larger_flat_scale"] = (shared_seconds + (perf_counter() - flat_start)) * 1000

    start = perf_counter()
    estimates["default_strict"] = calibration.apply(raw, model, rgb if model.get("requires_rgb") else None)
    overhead["default_strict"] = (perf_counter() - start) * 1000
    return estimates, overhead, dict(fixed_factor=fixed, paired_factor=image_factor, flat_factor=flat_factor,
                                     flat_fraction=support, flat_fallback=use_full)


def jump_sites(filled, direct, cfg):
    """Fix paired depth jumps at the exact same horizontal or vertical neighbors."""
    common = dev_core.valid_gt(filled) & dev_core.valid_gt(direct)
    u, v = (np.log(np.where(common, array, 1.).astype(float)) for array in (filled, direct))
    threshold = np.log(cfg["edge_ratio"])
    actual = direct.astype(float)
    for axis in (0, 1):
        keep = np.moveaxis(common, axis, 0)
        keep = np.moveaxis(keep[:-1] & keep[1:], 0, axis)
        a, b = (np.diff(image, axis=axis) for image in (u, v))
        passed = keep & (np.abs(a) >= threshold) & (np.abs(b) >= threshold) & (a * b > 0)
        yield axis, passed, np.diff(actual, axis=axis)[passed]


def score(info, estimates, filled, direct, edge_cfg):
    filled_crop, direct_crop = filled[CI], direct[CI]
    valid, reference, confirmed, band = reference_edges(filled_crop, direct_crop, edge_cfg)
    jumps = list(jump_sites(filled_crop, direct_crop, edge_cfg))
    rows = []
    for arm in ARMS:
        depth = estimates[arm]
        p = depth[CI]
        metrics = evaluate_image(depth, filled)
        edges = boundary_scores(p, reference, confirmed, valid, edge_cfg)
        jump_error, jump_n = 0., 0
        for axis, keep, expected in jumps:
            actual = np.diff(p.astype(float), axis=axis)[keep]
            jump_error += np.abs(actual - expected).sum()
            jump_n += len(expected)
        error = np.abs(np.clip(p[band], .001, 10.).astype(float) / filled_crop[band].astype(float) - 1.)
        rows.append(dict(**info, arm=arm, **metrics, **edges, jump_pairs=jump_n, jump_abs_error_sum_m=jump_error,
                         edge_band_pixels=int(band.sum()), edge_band_absrel=float(error.mean()) if len(error) else None))
    return rows


def summarize(by_image, costs, factors, cfg):
    methods, contrasts = [], []
    table = {}
    for arm in ARMS:
        values = [r for r in by_image if r["arm"] == arm]
        table[arm] = {r["image_id"]: r for r in values}
        timings = [r for r in costs if r["arm"] == arm]
        edges = {key: sum(r[key] for r in values) for key in EDGE_COUNTS}
        jump_pairs = sum(r["jump_pairs"] for r in values)
        metrics = {key: float(np.mean([r[key] for r in values])) for key in SCORES}
        methods.append(dict(arm=arm, images=len(values), **metrics, **edges, jump_pairs=jump_pairs,
                            jump_mae_m=sum(r["jump_abs_error_sum_m"] for r in values) / jump_pairs,
                            edge_band_absrel=np.mean([r["edge_band_absrel"] for r in values if r["edge_band_absrel"] is not None]),
                            edge_precision=edges["correct_predicted_edges"] / edges["predicted_edges"],
                            edge_recall=edges["found_reference_edges"] / edges["reference_edges"],
                            confirmed_recall=edges["found_sensor_confirmed_edges"] / edges["sensor_confirmed_edges"],
                            median_processing_ms=np.median([r["processing_ms"] for r in timings]),
                            median_cpu_adjust_ms=np.median([r["adjust_ms"] for r in timings]),
                            peak_allocated_mib=max(r["peak_allocated_bytes"] for r in timings) / 2**20))
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    for aim, base in PAIRS:
        assert table[aim].keys() == table[base].keys()
        delta = np.array([row["AbsRel"] - table[base][key]["AbsRel"] for key, row in table[aim].items()])
        draw = rng.integers(len(delta), size=(cfg["bootstrap_repetitions"], len(delta)))
        contrasts.append(dict(arm=aim, baseline=base, absrel_difference=float(delta.mean()),
                              scene_ci95=np.quantile(delta[draw].mean(axis=1), (.025, .975)),
                              improved=int((delta < -1e-10).sum()), worse=int((delta > 1e-10).sum()),
                              worse_by_2pp=int((delta > cfg["large_regression_absrel"]).sum())))
    ratio = np.array([r["paired_factor"] for r in factors])
    ratios = dict(paired_factor_quantiles=np.quantile(ratio, (.1, .5, .9)),
                  flat_fraction_median=np.median([r["flat_fraction"] for r in factors]),
                  flat_fallbacks=int(sum(r["flat_fallback"] for r in factors)))
    return methods, contrasts, ratios


def plot(folder, methods, contrasts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    titles = ("Default", "Larger", "Larger + fixed factor", "Larger + default scale",
              "Larger + flat-area scale", "Default + strict003")
    y = np.arange(len(titles))
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 5.1), layout="constrained")
    colors = ("#8394a1", "#ae6949", "#948051", "#28766e", "#609088", "#665b80")
    values = [100 * r["AbsRel"] for r in methods]
    left.barh(y, values, color=colors, height=.58)
    left.set(yticks=y, yticklabels=titles, xlabel="Course AbsRel (%)", title="Absolute depth")
    left.set_xlim(0, max(values) * 1.18)
    left.invert_yaxis()
    for i, value in enumerate(values):
        left.text(value + .14, i, f"{value:.2f}", va="center", fontsize=8.5)

    comparisons = [(a, b) for a, b in PAIRS if b == "default"]
    shown = [r for r in contrasts if (r["arm"], r["baseline"]) in comparisons]
    names = [titles[ARMS.index(r["arm"])] for r in shown]
    estimates = [100 * r["absrel_difference"] for r in shown]
    limits = [np.asarray(r["scene_ci95"]) * 100 for r in shown]
    q = np.arange(len(names))
    for i, value, limit, record in zip(q, estimates, limits, shown, strict=True):
        color = colors[ARMS.index(record["arm"])]
        right.plot(limit, [i, i], color=color, lw=2)
        right.plot(value, i, "o", color=color)
    right.set(yticks=q, yticklabels=names, xlabel="AbsRel change vs default (percentage points)", title="Paired by scene")
    right.axvline(0, color="#575c62", lw=.85)
    right.invert_yaxis()
    for ax in (left, right):
        ax.grid(axis="x", alpha=.18)
    fig.savefig(folder / "resolution-scale-tradeoff.png", dpi=168)
    plt.close(fig)


def cached_replay(info, estimated, baseline, filled, cfg):
    cached = dev_core.legacy.pred(info["image_id"])
    difference = abs(cached - estimated)
    max_error = float(difference.max())
    mean_error = float(difference.mean())
    change = evaluate_image(estimated, filled)["AbsRel"] - float(baseline["AbsRel"])
    assert max_error <= cfg["cache_max_error_m"] and mean_error <= cfg["cache_mean_error_m"]
    assert abs(change) <= cfg["cache_absrel_tolerance"]
    return dict(**info, exact=not difference.any(), max_error_m=max_error, mean_error_m=mean_error, absrel_change=change)


def main():
    import torch

    cfg = document(SPEC)[STAGE]
    attempt = cfg["precision_attempt"]
    parent = OUT / f"{PRECISION}-{attempt:03d}"
    parent_receipt = document(parent / "run.json")
    parent_qa = OUT / f"{PRECISION}-verification-{attempt:03d}.json"
    checked = document(parent_qa)
    assert parent_receipt["status"] == "completed" and checked["status"] == "verified"
    assert checked["receipt_sha256"] == dev_core.legacy.sha(parent / "run.json")
    prior = document(parent / "result.json")
    hardware = document(MANIFEST)
    assert prior["torch"] == str(torch.__version__) and prior["checkpoint_sha256"] == hardware["checkpoint_sha256"]
    parent_cfg = prior["settings"]
    ids, scenes, folds, models, _ = cv_tables()
    design = document(parent / "sample.json")
    reference_ids = [r["image_id"] for r in design]
    assert len(reference_ids) == parent_cfg["scene_count"] and set(reference_ids) <= set(ids)
    design_scenes = {scenes[i] for i in reference_ids}
    holdout = scene_sample(ids, scenes, folds, len(set(scenes.values()) - design_scenes), excluded=reference_ids)
    assert not {scenes[i] for i in holdout} & design_scenes and len({scenes[i] for i in holdout}) == len(holdout)
    dev_core.legacy.assert_development(holdout)
    base, _ = baseline_rows()
    manifest = document(OLD_INPUTS)
    prediction_files = {i: DEVELOPMENT / "raw_predictions" / f"{i:04d}.npy" for i in holdout}
    archives = [parent / f"{i:04d}.npz" for i in reference_ids]
    parent_outputs = [parent / "sample.json", parent / "result.json", *archives]
    weights = CHECKPOINT / "model.safetensors"
    files = [parent / "run.json", parent_qa, *parent_outputs, DATA, dev_core.legacy.SPLITS, MANIFEST, OLD_INPUTS,
             weights, CHECKPOINT / "config.json", DEVELOPMENT / "per_image_metrics.csv", CV / "outer_models.json",
             CV / "risk_strict.csv", *prediction_files.values()]
    sources = {ROOT / path for path in parent_receipt["source_sha256"]}
    sources.add(Path(calibration.__file__))
    with run(STAGE, Path(__file__), files, sorted(sources), SPEC) as (folder, cfg):
        receipt = document(folder / "run.json")
        bound = receipt["input_sha256"]
        for path in parent_outputs:
            key = path.relative_to(ROOT).as_posix()
            assert bound[key] == parent_receipt["output_sha256"][key]
        for key in bound.keys() & parent_receipt["input_sha256"].keys():
            assert bound[key] == parent_receipt["input_sha256"][key]
        for key, digest in parent_receipt["source_sha256"].items():
            assert receipt["source_sha256"][key] == digest
        for image_id, path in prediction_files.items():
            assert bound[path.relative_to(ROOT).as_posix()] == manifest["prediction_sha256"][str(image_id)]
        fixed, design_log = freeze_factor(parent, design)
        cases = [dict(image_id=i, scene=scenes[i], fold=folds[i]) for i in holdout]
        dev_core.dump(folder / "frozen-scale.json", dict(factor=fixed, fit_scenes=design_log, holdout=cases))
        shapes = {r["mode"]: (r["encoder_height"], r["encoder_width"]) for r in prior["modes"]}
        assert torch.cuda.is_available()
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        sys.path.insert(0, str(REPOSITORY))
        from unidepth.models import UniDepthV2

        warnings.filterwarnings("ignore", message="!! self.resolution_level not set, using default bounds !!")
        model = UniDepthV2.from_pretrained(str(CHECKPOINT), local_files_only=True).cuda().eval()
        assert not hasattr(model, "resolution_level") and all(p.dtype == torch.float32 for p in model.parameters())
        run_inference = Inference(model, torch, parent_cfg["larger_resolution_level"])
        rng = np.random.default_rng(cfg["inference_seed"])
        by_image, timed, factors, calls, replays = [], [], [], [], []
        try:
            with h5py.File(DATA, "r") as h:
                warm = h["images"][holdout[0]].transpose(2, 1, 0).copy()
                warm = torch.from_numpy(warm).permute(2, 0, 1)
                for mode in (DEFAULT, LARGE):
                    for _ in range(parent_cfg["warmups_per_mode"]):
                        run_inference(warm, mode)
                for index, info in enumerate(cases, 1):
                    i = info["image_id"]
                    rgb = h["images"][i].transpose(2, 1, 0).copy()
                    tensor = torch.from_numpy(rgb).permute(2, 0, 1)
                    outputs, times = {}, {}
                    for ordinal, mode in enumerate(rng.permutation((DEFAULT, LARGE)).tolist(), 1):
                        start = perf_counter()
                        outputs[mode], _, elapsed = run_inference(tensor, mode)
                        observed = (perf_counter() - start) * 1000
                        assert shapes[mode] == (elapsed["encoder_height"], elapsed["encoder_width"])
                        times[mode] = dict(**info, mode=mode, ordinal=ordinal, wall_ms=observed, **elapsed)
                        calls.append(times[mode])
                    raw, larger = outputs[DEFAULT], outputs[LARGE]
                    mapping = models[str(info["fold"])]["risk_strict"]
                    estimates, adjustment, factor = timed_predictions(raw, larger, fixed, rgb, mapping, cfg)
                    factors.append(dict(**info, **factor))
                    for arm in ARMS:
                        modes = (DEFAULT,) if arm.startswith("default") else (
                            (DEFAULT, LARGE) if arm in {"larger_default_scale", "larger_flat_scale"} else (LARGE,))
                        net = sum(times[mode]["wall_ms"] for mode in modes)
                        overhead = adjustment.get(arm, 0.)
                        timed.append(dict(**info, arm=arm, calls=len(modes), adjust_ms=overhead, processing_ms=net + overhead,
                                          peak_allocated_bytes=max(times[mode]["peak_allocated_bytes"] for mode in modes)))
                    filled, direct = (h[name][i].T for name in ("depths", "rawDepths"))
                    replay = cached_replay(info, raw, base[i], filled, parent_cfg)
                    replays.append(dict(**replay, rgb_sha256=array_digest(rgb)))
                    by_image.extend(score(info, estimates, filled, direct, parent_cfg))
                    np.savez_compressed(folder / f"{i:04d}.npz", default=raw, larger=larger)
                    if index % 25 == 0 or index == len(cases):
                        print(f"{index}/{len(cases)} new development scenes", flush=True)
        finally:
            run_inference.close()
        methods, contrasts, ratios = summarize(by_image, timed, factors, cfg)
        for name, values in (("per-image-scores.csv", by_image), ("per-image-factors.csv", factors),
                             ("processing.csv", timed), ("inference.csv", calls), ("cache-replay.csv", replays)):
            dev_core.csvout(folder / name, values)
        plot(folder, methods, contrasts)
        dev_core.dump(folder / "result.json", dict(settings=cfg, edge_protocol={key: parent_cfg[key] for key in
                      ("edge_ratio", "edge_tolerance_px")}, design_images=len(design), images=len(cases),
                      fold_counts=dict(Counter(r["fold"] for r in cases)), fixed_factor=fixed,
                      exact_cache_replays=int(sum(r["exact"] for r in replays)), actual_inferences=len(calls),
                      gpu=torch.cuda.get_device_name(), tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                      tf32_cudnn=torch.backends.cudnn.allow_tf32, methods=methods, contrasts=contrasts, **ratios))


if __name__ == "__main__":
    main()
