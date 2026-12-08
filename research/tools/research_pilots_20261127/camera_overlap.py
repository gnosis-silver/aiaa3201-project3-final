"""Compare frozen and matched distance maps with automatic and nominal camera input."""

import os
from pathlib import Path
import subprocess
import sys

from pilot_io import ROOT, SPEC, dev_core, document, run
from nyu import CAMERA, CHECKPOINT, MANIFEST, REPOSITORY, camera_matrix, inference
from protocol import DATA, DEVELOPMENT, OLD, OLD_INPUTS, calibration, cv_tables, scene_sample
from depth_curve import apply_map, fit_curve, fit_scale

import h5py
import matplotlib.pyplot as plt
import numpy as np


OVERLAP = Path(__file__).with_name("camera_overlap_spec.json")
FOCAL = Path(__file__).with_name("focal_spec.json")
OLD_FOLD = OLD / "calibration-risk-003"
MODES = ("auto", "nominal")
ACTIONS = ("raw", "strict", "scale", "curve")
METRICS = ("AbsRel", "RMSE", "delta1")
BANDS = {"near": (0, 2), "middle": (2, 4), "far": (4, 10.0001)}


def load_image(data, image_id, model, nominal, cached):
    rgb = data["images"][image_id].transpose(2, 1, 0)
    gt = data["depths"][image_id].T.astype(np.float32, copy=False)
    auto, _ = inference(model, rgb)
    assert np.array_equal(auto, np.load(cached, allow_pickle=False)), f"Automatic prediction {image_id} differs from cache"
    # The returned matrix is the model's estimate. The input matrix supplies the decoder rays.
    known, _ = inference(model, rgb, nominal)
    return rgb, gt, {"auto": auto, "nominal": known}


def fit_maps(fit_ids, pixels, rng, read_image, config):
    indices = []
    reference = []
    predicted = {mode: [] for mode in MODES}
    for image_id in fit_ids:
        _, gt, depths = read_image(image_id)
        crop = dev_core.crop(gt).ravel()
        chosen = rng.choice(np.flatnonzero(dev_core.valid_gt(crop)), pixels, replace=False)
        indices.append(chosen.astype(np.int32))
        reference.append(crop[chosen])
        for mode, depth in depths.items():
            predicted[mode].append(dev_core.crop(depth).ravel()[chosen])
    gt = np.asarray(reference, dtype=np.float64)
    fitted = {}
    for mode, values in predicted.items():
        depth = np.asarray(values, dtype=np.float64)
        curve, info = fit_curve(depth, gt, **config)
        assert info["success"] and info["feasible"], (mode, info)
        fitted[mode] = dict(scale=dict(kind="scale", scale=fit_scale(depth, gt)), curve=curve, fit_info=info)
    return fitted, np.stack(indices)


def metrics(depth, gt):
    result = dev_core.metrics(depth, gt)
    crop, reference = dev_core.crop(depth), dev_core.crop(gt)
    valid = dev_core.valid_gt(reference)
    truth = reference[valid].astype(np.float64)
    signed = np.clip(crop[valid], .001, 10).astype(np.float64) / truth - 1
    for band, (low, high) in BANDS.items():
        select = (truth >= low) & (truth < high)
        result[f"{band}_signed"] = float(signed[select].mean()) if select.any() else None
        result[f"{band}_pixels"] = int(select.sum())
    assert sum(result[f"{band}_pixels"] for band in BANDS) == result["valid_pixels"]
    return result


def verify_existing(row, saved):
    assert row["valid_pixels"] == int(saved["valid_pixels"])
    differences = []
    for name in (*METRICS, *(f"{b}_AbsRel" for b in BANDS)):
        if row[name] is None:
            assert saved[name] == ""
        else:
            differences.append(abs(row[name] - float(saved[name])))
    largest = max(differences)
    assert largest < 1e-8, (row["image_id"], largest)
    return largest


def delta_interval(delta, samples):
    return dict(mean=float(delta.mean()), CI95=np.quantile(delta[samples].mean(axis=1), [.025, .975]))


def statistics(rows, score_ids, rng, config):
    samples = rng.integers(0, len(score_ids), size=(config["bootstrap_repetitions"], len(score_ids)))
    threshold = config["harm_threshold_absrel"]
    scores, losses, effects = {}, {}, {}
    for mode in MODES:
        for action in ACTIONS:
            name = f"{mode}_{action}"
            subset = [row for row in rows if row["method"] == name]
            assert [row["image_id"] for row in subset] == score_ids
            losses[name] = np.array([row["AbsRel"] for row in subset])
            values = {key: float(np.mean([row[key] for row in subset])) for key in METRICS}
            for band in BANDS:
                present = [row for row in subset if row[f"{band}_pixels"]]
                values[band] = {"scenes": len(present)}
                for measure in ("AbsRel", "signed"):
                    key = f"{band}_{measure}"
                    values[band][measure] = float(np.mean([row[key] for row in present])) if present else None
            scores[name] = values

    pairs = [(f"{m}_{action}", f"{m}_raw") for m in MODES for action in ACTIONS[1:]]
    pairs.extend((f"{m}_curve", f"{m}_scale") for m in MODES)
    pairs.extend((f"nominal_{action}", f"auto_{action}") for action in ACTIONS)
    pairs.extend((("nominal_raw", "auto_strict"), ("nominal_curve", "nominal_strict")))
    for method, control in pairs:
        delta = losses[method] - losses[control]
        worst = int(delta.argmax())
        effects[f"{method}_minus_{control}"] = dict(
            **delta_interval(delta, samples), improved=int((delta < 0).sum()),
            worsened=int((delta > 0).sum()), worsened_gt_threshold=int((delta > threshold).sum()),
            p95=float(np.quantile(delta, .95)), worst=float(delta[worst]), worst_image_id=score_ids[worst],
        )
    interactions = {}
    for action in ACTIONS[1:]:
        nominal_delta = losses[f"nominal_{action}"] - losses["nominal_raw"]
        auto_delta = losses[f"auto_{action}"] - losses["auto_raw"]
        interactions[action] = delta_interval(nominal_delta - auto_delta, samples)
    return scores, effects, interactions


def figure(path, scores, effects):
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.4), constrained_layout=True)
    labels = ("Raw", "Existing\nmap", "Refit\nscale", "Refit\ncurve")
    colors = {"auto": "#325b83", "nominal": "#238473"}
    names = {"auto": "Automatic K", "nominal": "Nominal RGB K"}
    x = np.arange(len(ACTIONS))
    for mode, offset in (("auto", -.18), ("nominal", .18)):
        color = colors[mode]
        means = [100 * scores[f"{mode}_{action}"]["AbsRel"] for action in ACTIONS]
        bars = axes[0].bar(x + offset, means, width=.33, color=color, label=names[mode])
        axes[0].bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
        axes[2].plot(x, [100 * scores[f"{mode}_{a}"]["near"]["signed"] for a in ACTIONS],
                     "o-", color=color, label=f"{names[mode]}, <2 m")
        axes[2].plot(x, [100 * scores[f"{mode}_{a}"]["far"]["signed"] for a in ACTIONS],
                     "s--", color=color, label=f"{names[mode]}, ≥4 m")
        for i, action in enumerate(ACTIONS[1:]):
            item = effects[f"{mode}_{action}_minus_{mode}_raw"]
            lo, hi = item["CI95"]
            axes[1].errorbar(100 * item["mean"], i + offset, color=color, fmt="o", capsize=3,
                             xerr=[[100 * (item["mean"] - lo)], [100 * (hi - item["mean"])]])
    axes[0].set(title="Same 80 development scenes", xticks=x, xticklabels=labels, ylabel="Mean AbsRel (%)")
    axes[0].margins(y=.16)
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set(title="Benefit relative to each raw input", yticks=np.arange(3),
                yticklabels=("Existing map", "Refit scale", "Refit curve"), xlabel="AbsRel change (percentage points)")
    axes[1].invert_yaxis()
    axes[1].axvline(0, color="#666", linewidth=.8)
    axes[2].set(title="Opposite errors can cancel in the mean", xticks=x, xticklabels=labels,
                ylabel="Mean signed relative error (%)")
    axes[2].axhline(0, color="#666", linewidth=.8)
    axes[2].legend(frameon=False, fontsize=7)
    for ax in axes:
        ax.grid(axis="x" if ax is axes[1] else "y", alpha=.2)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    config = document(OVERLAP)["camera-overlap"]
    ids, groups, folds, existing, saved = cv_tables()
    previous = document(SPEC)["nyu"]["development_python_ids"] + document(FOCAL)["camera"]["development_python_ids"]
    fit_ids = scene_sample(ids, groups, folds, config["fit_scenes"], excluded=previous)
    score_ids = scene_sample(ids, groups, folds, config["score_scenes"], excluded=previous + fit_ids)
    selected = fit_ids + score_ids
    old_groups = {groups[i] for i in previous}
    assert len(old_groups) == 44 and len({groups[i] for i in previous + selected}) == len(previous + selected)
    assert set(selected) <= set(ids)
    cache = {i: DEVELOPMENT / "raw_predictions" / f"{i:04d}.npy" for i in selected}
    inputs = [DATA, CAMERA, MANIFEST, OLD_INPUTS, dev_core.legacy.SPLITS, SPEC, FOCAL,
              OLD_FOLD / "outer_models.json", OLD_FOLD / "risk_strict.csv",
              CHECKPOINT / "model.safetensors", CHECKPOINT / "config.json", *cache.values()]
    sources = [Path(sys.modules[name].__file__) for name in
               ("nyu", "protocol", "depth_curve", "dev_core", "calibration_models", "evaluate_nyu")]
    sources.extend([Path(dev_core.legacy.__file__), REPOSITORY / "unidepth/utils/camera.py"])
    sources.extend(REPOSITORY / f"unidepth/models/unidepthv2/{name}.py" for name in ("unidepthv2", "decoder"))
    with run("camera-overlap", Path(__file__), inputs, sources, OVERLAP) as (folder, config):
        members = [dict(image_id=i, scene=groups[i], fold=folds[i], role="fit" if i in fit_ids else "score")
                   for i in selected]
        dev_core.dump(folder / "roster.json", dict(
            members=members, prior_camera_scene_groups=sorted(old_groups),
            eligible_scene_groups=len(set(groups.values()) - old_groups),
        ))
        manifest = document(MANIFEST)
        git = ["git", "-C", str(REPOSITORY)]
        assert subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == manifest["repository_commit"]
        assert not subprocess.check_output([*git, "status", "--porcelain"], text=True).strip()
        assert dev_core.legacy.sha(CHECKPOINT / "model.safetensors") == manifest["checkpoint_sha256"]
        assert DATA.stat().st_size == manifest["dataset_bytes"]
        os.environ["HF_HUB_OFFLINE"] = "1"
        sys.path.insert(0, str(REPOSITORY))
        import torch
        from unidepth.models import UniDepthV2

        assert torch.cuda.is_available()
        model = UniDepthV2.from_pretrained(str(CHECKPOINT)).cuda().eval()
        nominal = camera_matrix()
        rng = np.random.default_rng(config["sampling_seed"])
        rows, predictions = [], {}
        max_difference = 0.
        with h5py.File(DATA, "r") as data:
            def read_image(image_id):
                rgb, gt, depths = load_image(data, image_id, model, nominal, cache[image_id])
                predictions[f"nominal_{image_id}"] = depths["nominal"]
                if len(predictions) % 10 == 0:
                    print(f"Paired camera inference {len(predictions)}/{len(selected)}", flush=True)
                return rgb, gt, depths

            fitted, indices = fit_maps(fit_ids, config["pixels_per_fit_image"], rng, read_image, config["curve"])
            dev_core.dump(folder / "fitted-maps.json", dict(fit_ids=fit_ids, models=fitted))
            print("Fitted both camera modes. Scoring the held-out roster.", flush=True)
            for i in score_ids:
                rgb, gt, depths = read_image(i)
                fold_model = existing[str(folds[i])]["risk_strict"]
                for mode, depth in depths.items():
                    choices = dict(raw=depth, strict=calibration.apply(depth, fold_model, rgb),
                                   scale=apply_map(depth, fitted[mode]["scale"]),
                                   curve=apply_map(depth, fitted[mode]["curve"]))
                    for action, value in choices.items():
                        row = dict(image_id=i, scene=groups[i], fold=folds[i], method=f"{mode}_{action}",
                                   **metrics(value, gt))
                        if mode == "auto" and action == "strict":
                            max_difference = max(max_difference, verify_existing(row, saved[i]))
                        rows.append(row)

        dev_core.csvout(folder / "per-scene.csv", rows)
        np.savez_compressed(folder / "nominal-depths.npz", fit_crop_flat_indices=indices, **predictions)
        scores, effects, interactions = statistics(rows, score_ids, rng, config)
        figure(folder / "camera-overlap.png", scores, effects)
        dev_core.dump(folder / "result.json", dict(
            fit_scenes=len(fit_ids), score_scenes=len(score_ids), pixels_per_fit_image=config["pixels_per_fit_image"],
            nominal_K=nominal, auto_cache_exact=len(selected), saved_auto_strict_rechecked=len(score_ids),
            largest_saved_metric_difference=max_difference, device=torch.cuda.get_device_name(0),
            scores=scores, paired_absrel_changes=effects, interaction_absrel_changes=interactions,
            harm_threshold_absrel=config["harm_threshold_absrel"],
            direction="Changed minus control. A positive interaction means calibration helped less after providing K.",
            bootstrap="Paired resampling over the scoring scenes, conditional on the fitted maps.",
            scope="NYUv2 official development scenes. Refit maps held out from the scoring scenes; old maps use their saved outer fold.",
        ))


if __name__ == "__main__":
    main()
