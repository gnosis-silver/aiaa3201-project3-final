"""Cross inference precision and encoder size on frozen NYUv2 development scenes."""

from collections import defaultdict
from inspect import unwrap
from pathlib import Path
import subprocess
import sys
from time import perf_counter
import warnings

import h5py
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from protocol import array_digest, CI, DATA, DEVELOPMENT, OLD_INPUTS, cv_tables, scene_sample
from evaluate_nyu import evaluate_image
from nyu import CHECKPOINT, MANIFEST, REPOSITORY
from nyu_boundary_audit import confirmed_links, dilate, field, pixels
from nyu_scoring_protocol import baseline_rows


STAGE = "nyu-precision-resolution"
SPEC = Path(__file__).with_name("nyu_precision_resolution_spec.json")
OUT = ROOT / "outputs/part3/research-pilots-20261127"
MODES = ("default_amp", "default_fp32", "larger_amp", "larger_fp32")
CONTRASTS = {
    "precision_at_default": ("default_amp", "default_fp32"),
    "precision_at_larger": ("larger_amp", "larger_fp32"),
    "size_at_amp": ("default_amp", "larger_amp"),
    "size_at_fp32": ("default_fp32", "larger_fp32"),
}
SCORES = ("AbsRel", "RMSE", "delta1")
EDGE_COUNTS = ("reference_edges", "sensor_confirmed_edges", "predicted_edges", "correct_predicted_edges",
               "found_reference_edges", "found_sensor_confirmed_edges")


class Inference:
    def __init__(self, model, torch, level):
        self.model = model
        self.torch = torch
        self.level = level
        self.fp32_infer = unwrap(type(model).infer)
        self.encoder_hook = model.pixel_encoder.register_forward_pre_hook(self.trace_input)
        self.projection_hook = model.pixel_encoder.patch_embed.proj.register_forward_hook(self.trace_projection)

    def trace_input(self, _, inputs):
        self.shape = tuple(inputs[0].shape[-2:])
        self.amplified = self.torch.is_autocast_enabled("cuda")

    def trace_projection(self, _, inputs, output):
        self.dtype = str(output.dtype)

    def close(self):
        self.encoder_hook.remove()
        self.projection_hook.remove()

    def __call__(self, tensor, mode):
        torch, model = self.torch, self.model
        use_amp = mode.endswith("_amp")
        if mode.startswith("larger"):
            model.resolution_level = self.level
        elif hasattr(model, "resolution_level"):
            del model.resolution_level
        self.shape = self.dtype = self.amplified = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        begin = perf_counter()
        with torch.inference_mode():
            if use_amp:
                result = model.infer(tensor)
            else:
                with torch.autocast("cuda", enabled=False):
                    result = self.fp32_infer(model, tensor)
        torch.cuda.synchronize()
        duration = perf_counter() - begin
        peak = torch.cuda.max_memory_allocated()
        assert len(self.shape) == 2 and self.amplified == use_amp
        assert self.dtype == ("torch.float16" if use_amp else "torch.float32")
        depth = result["depth"][0, 0].detach().float().cpu().numpy()
        camera = result["intrinsics"][0].detach().float().cpu().numpy()
        assert depth.shape == (480, 640) and np.isfinite(depth).all() and (depth > 0).all()
        assert camera.shape == (3, 3) and np.isfinite(camera).all() and (camera.diagonal() > 0).all()
        return depth, camera, dict(encoder_height=self.shape[0], encoder_width=self.shape[1],
                                   projection_dtype=self.dtype, autocast=use_amp, inference_ms=duration * 1000,
                                   peak_allocated_bytes=peak)


def reference_edges(filled, sensor, cfg):
    valid = dev_core.valid_gt(filled)
    common = valid & dev_core.valid_gt(sensor)
    log_jump = np.log(cfg["edge_ratio"])
    reference = field(filled, valid)
    confirmed = confirmed_links(reference, field(sensor, common), log_jump, cfg["edge_tolerance_px"])
    band = dilate(pixels(confirmed, filled.shape), cfg["edge_tolerance_px"]) & valid
    return valid, reference, confirmed, band


def boundary_scores(prediction, reference, confirmed, valid, cfg):
    jump = np.log(cfg["edge_ratio"])
    radius = cfg["edge_tolerance_px"]
    counts = np.zeros(len(EDGE_COUNTS), dtype=int)
    for found, target, backed in zip(field(prediction, valid), reference, confirmed, strict=True):
        for sign in (1, -1):
            wanted = sign * target >= jump
            seen = sign * found >= jump
            supported = wanted & backed
            available = dilate(seen, radius)
            counts += (wanted.sum(), supported.sum(), seen.sum(), (seen & dilate(wanted, radius)).sum(),
                       (wanted & available).sum(), (supported & available).sum())
    return dict(zip(EDGE_COUNTS, counts, strict=True))


def geometry_change(first, second, valid, band):
    log_ratio = np.log(second[valid].astype(np.float64)) - np.log(first[valid].astype(np.float64))
    scale = float(log_ratio.mean())
    residual = (log_ratio - scale) ** 2
    edge = band[valid]
    return dict(scale_log=scale, total_log_mse=float(np.mean(log_ratio ** 2)), residual_log_mse=float(residual.mean()),
                edge_pixels=int(edge.sum()), edge_residual_log_mse=float(residual[edge].mean()) if edge.any() else None,
                interior_residual_log_mse=float(residual[~edge].mean()) if (~edge).any() else None)


def score_image(observation, filled, sensor, outputs, intrinsics, cfg):
    valid, reference, confirmed, band = reference_edges(filled[CI], sensor[CI], cfg)
    scores, pairs = [], []
    by_mode = {}
    for name, depth in outputs.items():
        by_mode[name] = evaluate_image(depth, filled)
        edges = boundary_scores(depth[CI], reference, confirmed, valid, cfg)
        scores.append(dict(**observation, mode=name, **by_mode[name], **edges))
    for contrast, (left, right) in CONTRASTS.items():
        a, b = outputs[left], outputs[right]
        residuals = geometry_change(a[CI], b[CI], valid, band)
        factor = np.exp(residuals["scale_log"])
        scaled = evaluate_image(a * factor, filled)
        a_camera, b_camera = intrinsics[left], intrinsics[right]
        focal_change = .5 * np.log(np.diag(b_camera)[:2].astype(float) / np.diag(a_camera)[:2]).sum()
        pairs.append(dict(**observation, contrast=contrast, first=left, second=right,
                          **{metric: by_mode[right][metric] - by_mode[left][metric] for metric in SCORES},
                          scale_only_absrel_change=scaled["AbsRel"] - by_mode[left]["AbsRel"],
                          focal_change_log=focal_change, **residuals))
    return scores, pairs


def mean_field(rows, key):
    return float(np.mean([r[key] for r in rows if r[key] is not None]))


def summary_scores(rows, times, image_pairs, cfg):
    by_mode = defaultdict(list)
    by_times = defaultdict(list)
    for r in rows:
        by_mode[r["mode"]].append(r)
    for r in times:
        by_times[r["mode"]].append(r)
    modes, pairs = [], []
    for mode in MODES:
        measurements = by_times[mode]
        entries = by_mode[mode]
        shape = {(r["encoder_height"], r["encoder_width"], r["projection_dtype"]) for r in measurements}
        assert len(shape) == 1
        h, w, dtype = next(iter(shape))
        edges = {name: sum(r[name] for r in entries) for name in EDGE_COUNTS}
        modes.append(dict(mode=mode, images=len(entries), encoder_height=h, encoder_width=w, projection_dtype=dtype,
                          median_inference_ms=float(np.median([r["inference_ms"] for r in measurements])),
                          peak_allocated_mib=max(r["peak_allocated_bytes"] for r in measurements) / 2**20,
                          edge_precision=edges["correct_predicted_edges"] / edges["predicted_edges"],
                          edge_recall=edges["found_reference_edges"] / edges["reference_edges"],
                          confirmed_recall=edges["found_sensor_confirmed_edges"] / edges["sensor_confirmed_edges"],
                          **edges, **{k: mean_field(entries, k) for k in SCORES}))
    rng = np.random.default_rng(cfg["order_seed"])
    for name in CONTRASTS:
        entries = [r for r in image_pairs if r["contrast"] == name]
        delta = np.array([r["AbsRel"] for r in entries])
        boots = rng.integers(len(entries), size=(cfg["bootstrap_repetitions"], len(entries)))
        scale = np.array([r["scale_log"] for r in entries])
        focal = np.array([r["focal_change_log"] for r in entries])
        total, residual = (mean_field(entries, key) for key in ("total_log_mse", "residual_log_mse"))
        scale_mse = (scale ** 2).mean()
        np.testing.assert_allclose(total, residual + scale_mse, rtol=1e-9, atol=1e-12)
        pairs.append(dict(contrast=name, first=entries[0]["first"], second=entries[0]["second"],
                          **{k: mean_field(entries, k) for k in SCORES},
                          absrel_ci95=np.quantile(delta[boots].mean(axis=1), (.025, .975)),
                          better_images=(delta < -1e-12).sum(), worse_images=(delta > 1e-12).sum(),
                          rms_log_change=np.sqrt(total), rms_log_residual=np.sqrt(residual),
                          rms_log_scale=np.sqrt(scale_mse), scale_fraction=scale_mse / total,
                          edge_rms_log_residual=np.sqrt(mean_field(entries, "edge_residual_log_mse")),
                          interior_rms_log_residual=np.sqrt(mean_field(entries, "interior_residual_log_mse")),
                          edge_images=sum(r["edge_pixels"] > 0 for r in entries),
                          scale_only_absrel_change=mean_field(entries, "scale_only_absrel_change"),
                          median_scale_percent=100 * np.median(np.expm1(scale)),
                          median_focal_percent=100 * np.median(np.expm1(focal)),
                          focal_scale_correlation=np.corrcoef(scale, focal)[0, 1]))
    return modes, pairs


def plot(folder, modes, pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("Default\nAMP FP16", "Default\nFP32", "Larger\nAMP FP16", "Larger\nFP32")
    x = np.arange(len(labels))
    fig, (left, middle, right) = plt.subplots(1, 3, figsize=(12.5, 4.25), layout="constrained",
                                               gridspec_kw={"width_ratios": [1, 1, 1.6]})
    left.plot(x, [100 * r["AbsRel"] for r in modes], "o-", color="#3d716a", linewidth=1.3)
    left.set(xticks=x, xticklabels=labels, ylabel="Course AbsRel (%)", title="Depth error")
    for i, r in enumerate(modes):
        left.annotate(f"{100*r['AbsRel']:.2f}", (i, 100*r["AbsRel"]), xytext=(0, 8), textcoords="offset points",
                      ha="center", fontsize=8)
    left.margins(y=.25)
    middle.plot(x, [100 * r["confirmed_recall"] for r in modes], "o-", color="#8b634b", linewidth=1.3)
    middle.set(xticks=x, xticklabels=labels, ylabel="Signed edge recall (%)", title="Sensor-confirmed reference")
    ylabels = ("Precision at default size", "Precision at larger size", "Size with AMP FP16", "Size with FP32")
    yy = np.arange(len(ylabels))
    right.barh(yy - .16, [100 * r["rms_log_scale"] for r in pairs], .28, label="Image-wide scale", color="#7996ae")
    right.barh(yy + .16, [100 * r["rms_log_residual"] for r in pairs], .28, label="Residual shape", color="#38776d")
    right.set(yticks=yy, yticklabels=ylabels, xlabel="RMS log-depth component ×100", title="What changed in the same pixels")
    right.invert_yaxis()
    right.legend(frameon=False, fontsize=8, loc="lower right")
    for ax in (left, middle):
        ax.grid(axis="y", alpha=.22)
    right.grid(axis="x", alpha=.22)
    fig.savefig(folder / "precision-and-size.png", dpi=170)
    plt.close(fig)


def main():
    import torch

    cfg = document(SPEC)[STAGE]
    ids, scenes, folds, _, _ = cv_tables()
    selected = scene_sample(ids, scenes, folds, cfg["scene_count"])
    dev_core.legacy.assert_development(selected)
    assert len({scenes[i] for i in selected}) == len(selected)
    baseline, earlier = baseline_rows()
    manifest, declared = document(MANIFEST), document(OLD_INPUTS)
    evaluator = Path(sys.modules["evaluate_nyu"].__file__)
    weights = CHECKPOINT / "model.safetensors"
    revision = subprocess.check_output(["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"], text=True).strip()
    assert revision == manifest["repository_commit"]
    assert not subprocess.check_output(["git", "-C", str(REPOSITORY), "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    assert earlier["arguments"]["resolution_level"] is None and earlier["torch"] == torch.__version__
    cached_predictions = {i: DEVELOPMENT / "raw_predictions" / f"{i:04d}.npy" for i in selected}
    inputs = [DATA, dev_core.legacy.SPLITS, OLD_INPUTS, MANIFEST, weights, CHECKPOINT / "config.json",
              DEVELOPMENT / "per_image_metrics.csv", DEVELOPMENT / "run.json", *cached_predictions.values()]
    sources = [evaluator, Path(dev_core.legacy.__file__)]
    sources.extend(Path(sys.modules[name].__file__) for name in ("protocol", "nyu", "nyu_boundary_audit", "nyu_scoring_protocol"))
    sources.extend(sorted((REPOSITORY / "unidepth").rglob("*.py")))
    with run(STAGE, Path(__file__), inputs, sources, SPEC) as (folder, cfg):
        receipt = document(folder / "run.json")
        bound = receipt["input_sha256"]
        assert bound[DATA.relative_to(ROOT).as_posix()] == declared["data_sha256"] == manifest["dataset_sha256"]
        assert bound[weights.relative_to(ROOT).as_posix()] == manifest["checkpoint_sha256"]
        assert bound[dev_core.legacy.SPLITS.relative_to(ROOT).as_posix()] == declared["split_sha256"]
        assert receipt["source_sha256"][evaluator.relative_to(ROOT).as_posix()] == manifest["evaluator_sha256"]
        records = [dict(image_id=i, scene=scenes[i], fold=folds[i]) for i in selected]
        dev_core.dump(folder / "sample.json", records)
        for image_id, path in cached_predictions.items():
            assert bound[path.relative_to(ROOT).as_posix()] == declared["prediction_sha256"][str(image_id)]
        assert torch.cuda.is_available()
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        sys.path.insert(0, str(REPOSITORY))
        from unidepth.models import UniDepthV2

        warnings.filterwarnings("ignore", message="!! self.resolution_level not set, using default bounds !!")
        model = UniDepthV2.from_pretrained(str(CHECKPOINT), local_files_only=True).cuda().eval()
        assert not hasattr(model, "resolution_level") and all(p.dtype == torch.float32 for p in model.parameters())
        runner = Inference(model, torch, cfg["larger_resolution_level"])
        rng = np.random.default_rng(cfg["order_seed"])
        all_scores, timings, all_pairs, replays = [], [], [], []
        try:
            with h5py.File(DATA, "r") as handle:
                initial = handle["images"][selected[0]].transpose(2, 1, 0).copy()
                warm = torch.from_numpy(initial).permute(2, 0, 1)
                for name in MODES:
                    for _ in range(cfg["warmups_per_mode"]):
                        runner(warm, name)
                for index, info in enumerate(records, 1):
                    i = info["image_id"]
                    rgb = handle["images"][i].transpose(2, 1, 0).copy()
                    tensor = torch.from_numpy(rgb).permute(2, 0, 1)
                    filled, direct = (handle[name][i].T for name in ("depths", "rawDepths"))
                    predictions, cameras = {}, {}
                    for ordinal, name in enumerate(rng.permutation(MODES).tolist(), 1):
                        depth, camera, time = runner(tensor, name)
                        predictions[name], cameras[name] = depth, camera
                        timings.append(dict(**info, mode=name, ordinal=ordinal, **time))
                    cached = dev_core.legacy.pred(i)
                    delta = abs(predictions["default_amp"] - cached)
                    now = evaluate_image(predictions["default_amp"], filled)
                    old_absrel = float(baseline[i]["AbsRel"])
                    assert delta.max() <= cfg["cache_max_error_m"] and delta.mean() <= cfg["cache_mean_error_m"]
                    assert abs(now["AbsRel"] - old_absrel) <= cfg["cache_absrel_tolerance"]
                    replays.append(dict(**info, exact=bool(np.array_equal(predictions["default_amp"], cached)),
                                        max_error_m=delta.max(), mean_error_m=delta.mean(), absrel_change=now["AbsRel"] - old_absrel,
                                        rgb_sha256=array_digest(rgb), depth_sha256=array_digest(predictions["default_amp"])))
                    scores, pairs = score_image(info, filled, direct, predictions, cameras, cfg)
                    all_scores.extend(scores)
                    all_pairs.extend(pairs)
                    arrays = {f"depth_{name}": predictions[name] for name in MODES}
                    arrays.update({f"intrinsics_{name}": cameras[name] for name in MODES})
                    np.savez_compressed(folder / f"{i:04d}.npz", **arrays)
                    if index % 10 == 0:
                        print(f"{index}/{len(selected)} scenes with four precision/size settings", flush=True)
        finally:
            runner.close()
        modes, contrasts = summary_scores(all_scores, timings, all_pairs, cfg)
        assert (modes[0]["encoder_height"], modes[0]["encoder_width"]) == (modes[1]["encoder_height"], modes[1]["encoder_width"])
        rest = modes[2:]
        assert (rest[0]["encoder_height"], rest[0]["encoder_width"]) == (rest[1]["encoder_height"], rest[1]["encoder_width"])
        assert rest[0]["encoder_height"] * rest[0]["encoder_width"] > modes[0]["encoder_height"] * modes[0]["encoder_width"]
        dev_core.csvout(folder / "per-image-scores.csv", all_scores)
        dev_core.csvout(folder / "per-image-contrasts.csv", all_pairs)
        dev_core.csvout(folder / "runtime.csv", timings)
        dev_core.csvout(folder / "cache-replay.csv", replays)
        plot(folder, modes, contrasts)
        dev_core.dump(folder / "result.json", dict(settings=cfg, images=len(records), runs=len(all_scores),
                      checkpoint_sha256=manifest["checkpoint_sha256"], repository_commit=revision, torch=str(torch.__version__),
                      gpu=torch.cuda.get_device_name(), tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                      tf32_cudnn=torch.backends.cudnn.allow_tf32, exact_replays=sum(r["exact"] for r in replays),
                      cache_max_difference=max(r["max_error_m"] for r in replays), modes=modes, contrasts=contrasts))


if __name__ == "__main__":
    main()
