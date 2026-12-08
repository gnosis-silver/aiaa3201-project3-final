"""Hold RGB fixed and separate a focal intervention into a learned radius and ray angle."""
from pathlib import Path
import math
import os
import subprocess
import sys

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pilot_io import ROOT, SPEC, dev_core, document, run
from nyu import CAMERA, CHECKPOINT, MANIFEST, REPOSITORY, camera_matrix, inference
from protocol import CI, DATA, DEVELOPMENT, OLD, OLD_INPUTS, calibration, cv_tables, scene_sample

FOCAL_SPEC = Path(__file__).with_name("focal_spec.json")
PILOT = ROOT / "outputs/part3/research-pilots-20261127/nyu-001"


def replay_camera(model, image, K, capture):
    capture.clear()
    z, inferred = inference(model, image, K)
    ray_z = capture["ray_z"]
    radius = capture["radius"]
    assert z.shape == (480, 640) and ray_z.shape == radius.shape
    assert np.all(ray_z > 0) and np.all(radius > 0)
    return {"z": z, "K": inferred, "ray_z": ray_z, "radius": radius, "native_z": capture["z"]}


def ray_and_radius(decoder, args, output, saved):
    del decoder
    height, width = args[0]["image"].shape[-2:]
    radius = output["radius"][0, 0]
    z_ray = output["rays"][0, :, 2].reshape(height, width)
    native_z = (radius * z_ray).float().cpu().numpy()
    saved.update(radius=radius.float().cpu().numpy(), ray_z=z_ray.float().cpu().numpy(), z=native_z)


def split_response(low, high, mask, divisor):
    radius = np.log(high["radius"][mask] / low["radius"][mask]) / divisor
    ray = np.log(high["ray_z"][mask] / low["ray_z"][mask]) / divisor
    axial_rounded = np.log(high["native_z"][mask] / low["native_z"][mask]) / divisor
    # The forward path stores a rounded native product when running with autocast.
    assert np.max(abs(radius + ray - axial_rounded)) <= .003 / abs(divisor)
    return dict(radius=float(radius.mean()), ray_z=float(ray.mean()),
                axial=float((radius + ray).mean()))


def picture(folder, response, score_rows, modes):
    fig, ax = plt.subplots(1, 3, figsize=(15.2, 4.9), constrained_layout=True)
    names = ["Automatic", "Existing\ncorrection", "Nominal K", "Full focal\nratio", "Power\nresponse", "Fixed\nscale"]
    means = [np.mean([r["AbsRel"] for r in score_rows if r["method"] == mode]) for mode in modes]
    ax[0].bar(names, means, color=["#929697", "#246a82", "#268769", "#c16b40", "#5b81a0", "#9b8b77"])
    ax[0].set(title="24 additional development scenes", ylabel="Scene-average AbsRel")
    ax[0].tick_params(axis="x", labelsize=8)
    for axis, label, color in (("center", "Center", "#185674"), ("outer", "Outer", "#bf6239")):
        x = [r[f"{axis}_radius"] for r in response]
        y = [r[f"{axis}_ray_z"] for r in response]
        ax[1].scatter(x, y, color=color, alpha=.73, label=label)
    ax[1].set(title="Fixed RGB and principal point", xlabel="Range response to log focal length",
              ylabel="Response due to ray's axial component")
    ax[1].legend(frameon=False)
    ratios = np.array([r["focal_ratio"] for r in response])
    scales = np.array([r["measured_nominal_scale"] for r in response])
    limits = np.linspace(min(ratios.min(), scales.min()) - .015, max(ratios.max(), scales.max()) + .015, 100)
    ax[2].plot(limits, limits, "--", color="#777", lw=1.25, label="Full focal ratio")
    ax[2].plot(limits, limits ** document(FOCAL_SPEC)["camera"]["frozen_response_exponent"],
               color="#185674", lw=1.25, label="Pilot power response")
    ax[2].scatter(ratios, scales, color="#268769", marker="o", label="Nominal K inference")
    ax[2].set(title="Did the extra scenes follow the pilot?", xlabel="Nominal / estimated focal length",
              ylabel="Median nominal / automatic depth")
    ax[2].legend(fontsize=8, frameon=False)
    for a in ax:
        a.grid(axis="y", alpha=.2)
    fig.savefig(folder / "focal-response.png", dpi=150)
    plt.close(fig)


def main():
    cfg = document(FOCAL_SPEC)["camera"]
    previous = document(SPEC)["nyu"]["development_python_ids"]
    ids, group, folds, models, _ = cv_tables()
    selected = cfg["development_python_ids"]
    assert selected == scene_sample(ids, group, folds, 24, excluded=previous)
    assert len({group[i] for i in previous + selected}) == 44
    per_image = {i: DEVELOPMENT / "raw_predictions" / f"{i:04}.npy" for i in selected}
    sources = [REPOSITORY / f"unidepth/models/unidepthv2/{name}.py"
               for name in ("unidepthv2", "decoder")]
    sources.extend([REPOSITORY / "unidepth/utils/camera.py", Path(sys.modules["nyu"].__file__)])
    paths = [
        DATA, CAMERA, MANIFEST, OLD_INPUTS, OLD / "calibration-risk-003/outer_models.json",
        CHECKPOINT / "model.safetensors", CHECKPOINT / "config.json",
        SPEC, PILOT / "result.json", PILOT / "camera.csv", *per_image.values(),
    ]
    with run("camera", Path(__file__), paths, sources, FOCAL_SPEC) as (folder, config):
        import csv

        with (PILOT / "camera.csv").open(encoding="utf-8", newline="") as f:
            pilot_rows = list(csv.DictReader(f))
        pilot_ratios = [(math.log(float(r["focal_ratio"])), float(r["best_uniform_median_ratio"]))
                        for r in pilot_rows]
        alpha = float(np.median([math.log(z) / f for f, z in pilot_ratios if abs(f) >= math.log(1.03)]))
        fixed = float(np.median([z for _, z in pilot_ratios]))
        assert math.isclose(alpha, config["frozen_response_exponent"]) and math.isclose(fixed, config["frozen_global_scale"])
        assert dev_core.legacy.sha(CHECKPOINT / "model.safetensors") == document(MANIFEST)["checkpoint_sha256"]
        assert subprocess.check_output(["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"],
                                       text=True).strip() == document(MANIFEST)["repository_commit"]
        os.environ["HF_HUB_OFFLINE"] = "1"
        sys.path.insert(0, str(REPOSITORY))
        import torch
        from unidepth.models import UniDepthV2

        model = UniDepthV2.from_pretrained(str(CHECKPOINT)).cuda().eval()
        nominal = camera_matrix()
        shapes = {}
        handle = model.pixel_decoder.register_forward_hook(lambda m, args, out: ray_and_radius(m, args, out, shapes))
        response_rows, score_rows, maps = [], [], {}
        modes = ("auto", "strict", "nominal", "full_ratio", "power_ratio", "fixed_scale")
        lo, hi = config["focal_sweep_factors"]
        with h5py.File(DATA, "r") as data:
            for image_id in selected:
                rgb = data["images"][image_id].transpose(2, 1, 0)
                gt = data["depths"][image_id].T[CI]
                keep = dev_core.valid_gt(gt)
                old = np.load(per_image[image_id], allow_pickle=False)
                auto = replay_camera(model, rgb, None, shapes)
                assert np.array_equal(auto["z"], old)
                known = replay_camera(model, rgb, nominal, shapes)
                only_focal = auto["K"].copy()
                only_focal[0, 0], only_focal[1, 1] = nominal[0, 0], nominal[1, 1]
                focal = replay_camera(model, rgb, only_focal, shapes)
                sweep = []
                for scale in (lo, hi):
                    K = nominal.copy()
                    K[0, 0] *= scale
                    K[1, 1] *= scale
                    sweep.append(replay_camera(model, rgb, K, shapes))
                shape = known["ray_z"].shape
                yy, xx = np.indices(shape)
                radial = np.hypot((xx + .5) / shape[1] - .5, (yy + .5) / shape[0] - .5)
                # Fixed normalized image-center and outer bands on the native network grid.
                mask_all = (radial < .52) & (xx > .06*shape[1]) & (xx < .94*shape[1]) & (yy > .09*shape[0]) & (yy < .91*shape[0])
                bands = {"overall": mask_all, "center": mask_all & (radial <= .15),
                         "outer": mask_all & (radial >= .35)}
                response = dict(image_id=image_id, scene=group[image_id], fold=folds[image_id])
                for name, band in bands.items():
                    parts = split_response(sweep[0], sweep[1], band, math.log(hi / lo))
                    response.update({f"{name}_{key}": value for key, value in parts.items()})
                ratio = float(np.sqrt(np.prod(nominal.diagonal()[:2] / auto["K"].diagonal()[:2])))
                nominal_depth_ratio = known["z"][CI][keep] / old[CI][keep]
                focal_depth_ratio = focal["z"][CI][keep] / old[CI][keep]
                scale = float(np.median(nominal_depth_ratio))
                response.update(
                    focal_ratio=ratio, measured_nominal_scale=scale,
                    focal_only_scale=float(np.median(focal_depth_ratio)),
                    focal_plus_center_residual_p90=float(np.quantile(abs(nominal_depth_ratio / focal_depth_ratio - 1), .90)),
                    post_scale_residual_p90=float(np.quantile(abs(nominal_depth_ratio / scale - 1), .90)),
                )
                response_rows.append(response)
                strict = calibration.apply(old, models[str(folds[image_id])]["risk_strict"], rgb)
                choices = dict(zip(modes, (old, strict, known["z"], old*ratio, old*ratio**alpha, old*fixed), strict=True))
                for method, values in choices.items():
                    q = np.clip(values[CI][keep], .001, 10)
                    error = abs(q - gt[keep]) / gt[keep]
                    score_rows.append(dict(image_id=image_id, method=method, AbsRel=float(error.mean(dtype=np.float64)),
                                           pixels=int(keep.sum())))
                maps[f"{image_id}_low_z"] = sweep[0]["z"][CI]
                maps[f"{image_id}_high_z"] = sweep[1]["z"][CI]
                maps[f"{image_id}_parameters"] = np.stack([auto["K"], nominal, only_focal])
                print(f"focal response {image_id:04d}: {response['overall_axial']:.3f}", flush=True)
        handle.remove()
        for label, rows in (("focal-response", response_rows), ("score", score_rows)):
            dev_core.csvout(folder / f"{label}.csv", rows)
        np.savez_compressed(folder / "focal-interventions.npz", **maps)
        picture(folder, response_rows, score_rows, modes)
        base = {r["image_id"]: r["AbsRel"] for r in score_rows if r["method"] == "auto"}
        scores = {}
        rng = np.random.default_rng(32011127)
        sample = rng.integers(0, len(selected), (4000, len(selected)))
        for mode in modes:
            current = [r for r in score_rows if r["method"] == mode]
            delta = np.asarray([r["AbsRel"] - base[r["image_id"]] for r in current])
            scores[mode] = dict(mean_AbsRel=float(np.mean([r["AbsRel"] for r in current])),
                                improved=int((delta < 0).sum()), harmed=int((delta > 0).sum()),
                                mean_delta_CI=np.quantile(delta[sample].mean(axis=1), [.025, .975]),
                                worst_delta=float(delta.max()))
        dev_core.dump(folder / "result.json", dict(
            development_scenes=selected, pilot_scene_overlap=0, exponent=alpha, fixed_scale=fixed,
            source_grid_shape_hw=shape, sweep=[lo, hi], scores=scores,
            median_response={k: float(np.median([r[k] for r in response_rows]))
                             for k in response_rows[0] if k not in ("image_id", "scene", "fold")},
            scope="Fixed-RGB camera-input intervention in a previously unused panel of NYUv2 development scene groups for this study.",
        ))


if __name__ == "__main__":
    main()
