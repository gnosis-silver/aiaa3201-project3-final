"""Evaluate what a different frozen monocular model adds on the same development images."""

from collections import defaultdict
from pathlib import Path
import sys
from time import perf_counter

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pilot_io import ROOT, document, dev_core, run
from nyu_boundary_audit import load_maps
from nyu_precision_resolution import SCORES, boundary_scores, reference_edges
from protocol import CI, DATA, OLD, OLD_INPUTS, cv_tables
from evaluate_nyu import evaluate_image


STAGE = "nyu-model-complement"
SPEC = Path(__file__).with_name("nyu_model_complement_spec.json")
MODEL = ROOT / "sources/checkpoints/depth-pro-hf"
LARGER = ROOT / "outputs/part3/research-pilots-20261127/nyu-resolution-scale-001"


def choose_cases(cfg, groups, folds, excluded=()):
    cached = np.array(sorted(int(p.stem) for p in LARGER.glob("*.npz")))
    assert len(cached) == len({groups[i] for i in cached})
    cached = np.array([i for i in cached if groups[i] not in excluded])
    rng = np.random.default_rng(cfg["seed"])
    per_fold = cfg["scene_sample"] // 5
    return sorted(int(i) for fold in range(5) for i in
                  rng.choice([i for i in cached if folds[i] == fold], per_fold, replace=False))


def bounded_detail(base, donor, cfg, corroboration=None):
    donor_log = np.log(donor)
    base_log = np.log(base)
    low_pass = lambda image: cv2.GaussianBlur(image, (0, 0), cfg["local_sigma_px"])
    residual = donor_log - base_log
    high_pass = residual - low_pass(residual)
    cap = np.log(cfg["bounded_ratio"])
    within = np.zeros_like(base, dtype=bool)
    within[CI] = True
    positions = np.flatnonzero(within)
    top = int(len(positions) * cfg["same_budget_pixel_fraction"])
    weights = abs(high_pass).ravel()[positions]
    if corroboration is not None:
        weights *= corroboration.ravel()[positions]
    strongest = positions[np.argsort(-weights, kind="stable")[:top]]
    output = base.copy()
    output.ravel()[strongest] *= np.exp(high_pass.ravel()[strongest].clip(-cap, cap))
    return output


def corroboration_mask(rgb, base, donor, large, cfg):
    sigma = cfg["local_sigma_px"]
    gradient = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.
    edges = np.hypot(cv2.Sobel(gradient, cv2.CV_32F, 1, 0), cv2.Sobel(gradient, cv2.CV_32F, 0, 1))
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
    base_log = np.log(base)
    delta = np.log(donor) - base_log
    control = np.log(large) - base_log
    a = delta - cv2.GaussianBlur(delta, (0, 0), sigma)
    b = control - cv2.GaussianBlur(control, (0, 0), sigma)
    agree = np.sign(a) == np.sign(b)
    return (1 + np.minimum(edges / .4, 1)) * (1 + agree.astype(np.float32))


def complement_rows(donor, larger, ref, confirmed, valid, cfg, tags):
    from nyu_boundary_audit import dilate, field

    jump = np.log(cfg["edge_ratio"])
    rad = cfg["edge_tolerance_px"]
    tallies = defaultdict(int)
    for new, prior, ref0, support in zip(field(donor, valid), field(larger, valid), ref, confirmed, strict=True):
        for sign in (1., -1.):
            direct = (sign * ref0 >= jump) & support
            new_hit = dilate(sign * new >= jump, rad)
            prior_hit = dilate(sign * prior >= jump, rad)
            tallies["confirmed"] += int(direct.sum())
            tallies["both"] += int((direct & new_hit & prior_hit).sum())
            tallies["pro_only"] += int((direct & new_hit & ~prior_hit).sum())
            tallies["larger_only"] += int((direct & prior_hit & ~new_hit).sum())
            tallies["neither"] += int((direct & ~prior_hit & ~new_hit).sum())
    return dict(**tags, **tallies)


def plot(folder, digest):
    names = {"default":"UniDepth", "larger":"UniDepth large", "strict003":"strict003",
             "depth_pro":"Depth Pro", "depth_pro_detail":"Pro detail", "larger_detail":"Large detail",
             "corroborated_detail":"Corroborated Pro"}
    variants = list(digest)
    labels = [names[key] for key in variants]
    data = [digest[v] for v in variants]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), constrained_layout=True)
    for ax, key, name in ((axes[0], "sensor_recall", "Measured edge recall"), (axes[1], "precision", "Filled-reference edge precision")):
        palette = ["#7f939d"]*3 + ["#356e85","#bc7758","#c6a379","#367e69"]
        ax.barh(labels, [100*d[key] for d in data], color=palette[:len(labels)])
        ax.set(title=name, xlabel="Percent", xlim=(0, 100))
        ax.invert_yaxis()
    fig.savefig(folder / "edge-complement.png", dpi=150)
    plt.close(fig)


def main(specification=SPEC, stage=STAGE):
    import torch
    from transformers import DepthProForDepthEstimation, DepthProImageProcessor
    import transformers

    spec = document(specification)[stage]
    _, groups, folds, models, _ = cv_tables()
    before = ROOT / spec["previous_result"] if "previous_result" in spec else None
    excluded = {groups[i] for i in document(before)["ids"]} if before else set()
    cases = choose_cases(spec, groups, folds, excluded)
    input_paths = [DATA, OLD_INPUTS, dev_core.legacy.SPLITS, OLD / "calibration-risk-003/outer_models.json",
                   LARGER / "run.json", *(MODEL / file for file in ("source.json", "model.safetensors", "config.json",
                                                                  "preprocessor_config.json"))]
    input_paths.extend(LARGER / f"{idx:04d}.npz" for idx in cases)
    if before:
        input_paths.append(before)
    support = [Path(sys.modules[name].__file__) for name in
               ("nyu_boundary_audit", "nyu_precision_resolution", "protocol", "evaluate_nyu",
                DepthProForDepthEstimation.__module__, DepthProImageProcessor.__module__)]
    # Only local project modules are stored in the normal project receipt.
    externals = [item for item in support if not item.resolve().is_relative_to(ROOT)]
    project_sources = [item.resolve() for item in support if item.resolve().is_relative_to(ROOT)]
    allowed = document(MODEL / "source.json")
    with run(stage, Path(__file__), input_paths, project_sources, specification) as (out, cfg):
        hashes = document(out / "run.json")["input_sha256"]
        assert hashes[(MODEL / "model.safetensors").relative_to(ROOT).as_posix()] == allowed["sha256"]
        processor = DepthProImageProcessor.from_pretrained(MODEL, local_files_only=True)
        model = DepthProForDepthEstimation.from_pretrained(MODEL, torch_dtype=torch.float16,
                    attn_implementation="sdpa", local_files_only=True).cuda().eval()
        score, overlap, timing = [], [], []
        forecasts = {}
        with h5py.File(DATA, "r") as file, torch.inference_mode():
            for idx in cases:
                raster, raw, strict, filled, sensor = load_maps(file, idx, models[str(folds[idx])]["risk_strict"])
                with np.load(LARGER / f"{idx:04d}.npz", allow_pickle=False) as cached:
                    np.testing.assert_allclose(raw, cached["default"], atol=.001, rtol=0.)
                    larger = cached["larger"]
                rgb = np.ascontiguousarray(raster)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                begin = perf_counter()
                inputs = processor(images=rgb, return_tensors="pt")
                output = model(inputs.pixel_values.cuda().half())
                target = processor.post_process_depth_estimation(output, target_sizes=[rgb.shape[:2]])[0]
                donor = target["predicted_depth"].float().cpu().numpy()
                torch.cuda.synchronize()
                timing.append(dict(id=idx, seconds=perf_counter()-begin, peak_bytes=torch.cuda.max_memory_allocated()))
                assert donor.shape == raw.shape and np.isfinite(donor).all() and (donor > 0).all()
                forecasts[str(idx)] = donor
                valid, ref, confirmed, _ = reference_edges(filled[CI], sensor[CI], cfg)
                y, x = np.indices(raw[CI].shape)
                step = cfg["aligned_grid_size"]
                anchor = valid & (y % step == 0) & (x % step == 0)
                aligned_eval = valid & ~anchor
                tags = dict(id=idx, scene=groups[idx], fold=folds[idx])
                options = {
                    "default": raw, "larger": larger, "strict003": strict, "depth_pro": donor,
                    "depth_pro_detail": bounded_detail(strict, donor, cfg),
                    "larger_detail": bounded_detail(strict, larger, cfg),
                }
                if before:
                    weights = corroboration_mask(rgb, strict, donor, larger, cfg)
                    options["corroborated_detail"] = bounded_detail(strict, donor, cfg, weights)
                for name, image in options.items():
                    depth = image[CI]
                    native = evaluate_image(image, filled)
                    factor = float(np.median(filled[CI][anchor] / depth[anchor]))
                    gain = float(np.mean(np.abs((depth[aligned_eval] * factor) - filled[CI][aligned_eval]) / filled[CI][aligned_eval]))
                    values = boundary_scores(depth, ref, confirmed, valid, cfg)
                    score.append(dict(**tags, method=name, **{k: native[k] for k in SCORES}, aligned_absrel=gain,
                                      scale=factor, anchors=int(anchor.sum()), **values))
                overlap.append(complement_rows(donor[CI], larger[CI], ref, confirmed, valid, cfg, tags))
                print(f"NYUv2 development image {idx} ({len(overlap)}/{len(cases)})", flush=True)
        np.savez_compressed(out / "depth-pro-maps.npz", **forecasts)
        dev_core.csvout(out / "scores.csv", score)
        dev_core.csvout(out / "complement.csv", overlap)
        dev_core.csvout(out / "runtime.csv", timing)
        variants = options.keys()
        results = {}
        for name in variants:
            picked = [row for row in score if row["method"] == name]
            results[name] = {k: float(np.mean([r[k] for r in picked])) for k in (*SCORES, "aligned_absrel")}
            numerator = sum(r["found_sensor_confirmed_edges"] for r in picked)
            denom = sum(r["sensor_confirmed_edges"] for r in picked)
            results[name]["sensor_recall"] = numerator / denom
            results[name]["precision"] = (sum(r["correct_predicted_edges"] for r in picked) /
                                          sum(r["predicted_edges"] for r in picked))
        by_fold = {}
        for fold in range(5):
            subset = [r for r in overlap if r["fold"] == fold]
            by_fold[str(fold)] = {k: sum(r[k] for r in subset) for k in ("both", "pro_only", "larger_only", "neither", "confirmed")}
        fit_rng = np.random.default_rng(cfg["seed"])
        sampled = fit_rng.integers(len(cases), size=(cfg["bootstrap_repetitions"], len(cases)))
        paired = {}
        indexed = {(r["method"], r["id"]): r for r in score}
        pairs = [("depth_pro", "larger"), ("depth_pro_detail", "strict003"),
                 ("depth_pro_detail", "larger_detail")]
        if before:
            pairs += [("corroborated_detail", "strict003"), ("corroborated_detail", "larger_detail")]
        for a, b in pairs:
            changes = np.array([indexed[a, idx]["AbsRel"] - indexed[b, idx]["AbsRel"] for idx in cases])
            lo, hi = np.quantile(changes[sampled].mean(axis=1), (.025, .975))
            paired[f"{a}_minus_{b}"] = dict(mean=float(changes.mean()), interval=[float(lo), float(hi)],
                                            improved=int((changes < 0).sum()))
        dev_core.dump(out / "result.json", dict(images=len(cases), ids=cases, models=results, complement_by_fold=by_fold,
                  paired_absrel=paired,
                  transformers=transformers.__version__, torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                  weights=allowed, library_sha256={p.name: dev_core.legacy.sha(p) for p in externals},
                  timing_median_seconds=float(np.median([row["seconds"] for row in timing])),
                  peak_mib=max(row["peak_bytes"] for row in timing) / (1 << 20)))
        plot(out, results)


if __name__ == "__main__":
    main()
