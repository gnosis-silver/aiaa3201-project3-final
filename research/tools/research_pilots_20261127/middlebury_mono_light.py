"""Compare fixed-geometry monocular depth under two real Middlebury light changes."""

import os
from pathlib import Path
import subprocess
import sys
import warnings

import cv2
import numpy as np

from pilot_io import FORMAL, ROOT, TOOLS, dev_core, document, run
from nyu import CHECKPOINT, MANIFEST, REPOSITORY
from nyu_boundary_audit import dilate, field, pixels
from nyu_precision_resolution import boundary_scores, geometry_change

sys.path.insert(0, str(TOOLS / "research_round11_20261119"))
from stereo import calibration, decode_pfm, depth_from_disparity


STAGE = "middlebury-mono-light"
SPEC = Path(__file__).with_name("middlebury_mono_light_spec.json")
OUT = ROOT / "outputs/part3/research-pilots-20261127"
DATASET = ROOT / "sources/datasets/middlebury-pilot"
ARMS = ("original", "alternate", "global_render", "global_compensated", "local_edit")
CAMERAS = ("auto", "registered")


def source_paths(scene):
    return [DATASET / root / scene / name for root, name in (
        ("data", "im0.png"), ("data", "im1.png"), ("data", "calib.txt"),
        ("gt", "disp0GT.pfm"), ("gt", "mask0nocc.png"),
    )]


def rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Could not read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def right_reference(disparity, visibility, calib, cfg):
    height, width = disparity.shape
    labeled = np.isfinite(disparity) & (disparity > 0) & np.isin(visibility, (128, 255))
    y, x = np.nonzero(labeled)
    d = disparity[y, x].astype(np.float64)
    u = x - d
    known_visible = visibility[y, x] == 255
    # Verify the offset and depth convention with an explicit 3D baseline translation.
    left, right = calib["left"], calib["right"]
    assert (left.width, left.height) == (right.width, right.height) == (width, height)
    assert (left.fx, left.fy, left.cy) == (right.fx, right.fy, right.cy)
    np.testing.assert_allclose(right.cx - left.cx, calib["doffs_px"], atol=1e-6, rtol=0)
    z = depth_from_disparity(d, calib)
    projected = right.fx * (((x - left.cx) / left.fx) * z - calib["baseline_m"]) / z + right.cx
    np.testing.assert_allclose(projected, u, atol=1e-9, rtol=0)

    def collapse(x_right, weight, source):
        inside = (x_right >= 0) & (x_right < width) & (weight > 1e-6)
        index = y[source[inside]] * width + x_right[inside]
        values, mass = d[source[inside]], weight[inside]
        nearest = np.full(height * width, -np.inf)
        np.maximum.at(nearest, index, values)
        chosen = known_visible[source[inside]] & (values >= nearest[index] - cfg["reference_surface_disagreement_px"])
        total = np.bincount(index[chosen], weights=mass[chosen], minlength=nearest.size)
        weighted = np.bincount(index[chosen], weights=mass[chosen] * values[chosen], minlength=nearest.size)
        estimate = np.divide(weighted, total, out=np.full_like(weighted, np.nan),
                             where=total >= cfg["reference_minimum_splat_weight"])
        return estimate.reshape(height, width)

    ids = np.arange(len(u))
    lower = np.floor(u).astype(int)
    remainder = u - lower
    splat = collapse(np.r_[lower, lower + 1], np.r_[1 - remainder, remainder], np.tile(ids, 2))
    nearest = collapse(np.rint(u).astype(int), np.ones_like(u), ids)
    sw, nn = (depth_from_disparity(values, calib) for values in (splat, nearest))
    common = np.isfinite(sw) & np.isfinite(nn)
    assert common.sum() > height * width / 2
    return {"weighted": sw, "nearest": nn}, dict(left_nonoccluded=int(known_visible.sum()),
                right_weighted_support=int(np.isfinite(sw).sum()), right_nearest_support=int(np.isfinite(nn).sum()),
                common_right_support=int(common.sum()), right_reference_difference_p95_cm=float(100 * np.quantile(np.abs(sw[common] - nn[common]), .95)))


def registration(before, after, cfg):
    cv2.setRNGSeed(32011409)
    detector = cv2.SIFT_create(nfeatures=1800)
    a, b = [detector.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), None) for im in (before, after)]
    pairs = cv2.BFMatcher().knnMatch(a[1], b[1], k=2)
    good = [m for m, n in pairs if m.distance < .75 * n.distance]
    src, dst = [np.float32([points[getattr(match, field_name)].pt for match in good])
                for points, field_name in ((a[0], "queryIdx"), (b[0], "trainIdx"))]
    transform, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.)
    mask = inliers.ravel().astype(bool)
    assert mask.sum() >= cfg["registration_inliers"]
    displacement = np.linalg.norm(src[mask] - dst[mask], axis=1)
    median, p95 = np.quantile(displacement, (.5, .95))
    assert p95 <= cfg["registration_p95_px"]
    return dict(matches=len(good), inliers=int(mask.sum()), median_original_grid_px=float(median),
                p95_original_grid_px=float(p95), estimated_similarity=transform.tolist())


def quantize(image):
    return np.rint(image).clip(0, 255).astype(np.uint8)


def variants(original, alternate, cfg):
    a, b = (image.astype(np.float64) for image in (original, alternate))
    fit_before, fit_after = a[::2, ::2].reshape(-1, 3), b[::2, ::2].reshape(-1, 3)
    centered = fit_before - fit_before.mean(axis=0)
    gain = np.mean(centered * (fit_after - fit_after.mean(axis=0)), axis=0) / np.mean(centered ** 2, axis=0)
    bias = fit_after.mean(axis=0) - gain * fit_before.mean(axis=0)
    assert (gain > 0).all()
    mapped = quantize(a * gain + bias)
    normalized = quantize((b - bias) / gain)
    residual = np.abs(b - mapped.astype(np.float64)).mean(axis=2)
    count = cfg["patch_grid"]
    grid = [np.linspace(0, size, count + 1, dtype=int) for size in original.shape[:2]]
    tiles = [(y, yend, x, xend) for y, yend in zip(grid[0][:-1], grid[0][1:], strict=True)
             for x, xend in zip(grid[1][:-1], grid[1][1:], strict=True)]
    y, yend, x, xend = max(tiles, key=lambda box: residual[box[0]:box[1], box[2]:box[3]].mean())
    gy, gx = np.indices((yend - y, xend - x))
    margin = np.minimum.reduce((gy + 1, gx + 1, yend - y - gy, xend - x - gx))
    alpha = .5 * (1 - np.cos(np.pi * np.minimum(1., margin / cfg["patch_feather_px"])))
    edited = original.copy()
    tile = np.s_[y:yend, x:xend]
    edited[tile] = quantize((1 - alpha[..., None]) * a[tile] + alpha[..., None] * b[tile])
    local_changed = np.any(edited != original, axis=2)
    outside_tile = np.ones_like(local_changed)
    outside_tile[tile] = False
    assert not local_changed[outside_tile].any()
    index = np.indices(local_changed.shape)
    dy = np.maximum(np.maximum(y - index[0], index[0] - (yend - 1)), 0)
    dx = np.maximum(np.maximum(x - index[1], index[1] - (xend - 1)), 0)
    distant = np.hypot(dx, dy) >= cfg["outside_patch_margin_px"]
    radii = 2 * cfg["local_comparison_radius_px"] + 1
    rgb_change = np.abs(a - b).max(axis=2).astype(np.uint8)
    steady = cv2.dilate(rgb_change, np.ones((radii, radii), np.uint8)) <= cfg["steady_rgb_codes"]
    info = dict(gain_rgb=gain.tolist(), offset_rgb_codes=bias.tolist(),
                full_pair_rgb_mae=float(np.mean(np.abs(b[1::2, 1::2] - a[1::2, 1::2]))),
                affine_holdout_rgb_mae=float(residual[1::2, 1::2].mean()),
                original_white_fraction=float(np.any(original >= 254, axis=2).mean()),
                alternate_white_fraction=float(np.any(alternate >= 254, axis=2).mean()),
                patch_box_xyxy=[int(t) for t in (x, y, xend, yend)], local_edit_pixels=int(local_changed.sum()),
                unchanged_distant_rgb_pixels=int(distant.sum()), steady_rgb_pixels=int(steady.sum()))
    images = dict(zip(ARMS, (original, alternate, mapped, normalized, edited), strict=True))
    masks = dict(near_constant_patch=steady, local_changed=local_changed, far_from_edit=distant)
    return images, masks, info


def measures(depth, target, mask):
    error = depth[mask].astype(np.float64) - target[mask]
    return dict(absrel=float(np.mean(np.abs(error) / target[mask])), mae_cm=float(100 * np.mean(np.abs(error))),
                signed_cm=float(100 * np.mean(error)))


def score_scene(scene, predictions, references, photo_masks, cfg):
    rows, edges = [], []
    for reference, target in references.items():
        valid = np.isfinite(target)
        links = field(target, valid)
        confirmed = tuple(np.abs(gradient) >= np.log(cfg["edge_ratio"]) for gradient in links)
        band = dilate(pixels(confirmed, target.shape), cfg["edge_tolerance_px"]) & valid
        regions = {"all": valid, "under_2m": valid & (target < 2), "2_to_4m": valid & (target >= 2) & (target < 4),
                   "above_4m": valid & (target >= 4), "boundary_band": band, "interior": valid & ~band,
                   **{name: valid & mask for name, mask in photo_masks.items()}}
        for camera in CAMERAS:
            baseline = predictions[f"{camera}_original"]
            for condition in ARMS:
                prediction = predictions[f"{camera}_{condition}"]
                base = dict(scene=scene, camera=camera, condition=condition, reference=reference)
                change = geometry_change(baseline, prediction, valid, band)
                scale = change["scale_log"]
                counts = boundary_scores(prediction, links, confirmed, valid, cfg)
                assert counts["reference_edges"] == counts["sensor_confirmed_edges"]
                recall = counts["found_reference_edges"] / counts["reference_edges"] if counts["reference_edges"] else None
                edges.append(dict(**base, **counts, recall=recall))
                for area, chosen in regions.items():
                    n = int(chosen.sum())
                    result = dict(**base, area=area, pixels=n, scale_pct=float(100 * np.expm1(scale)))
                    if n >= cfg["minimum_region_pixels"]:
                        difference = np.log(prediction[chosen].astype(np.float64) / baseline[chosen])
                        result.update(**measures(prediction, target, chosen),
                                      rms_log=float(np.sqrt(np.mean(difference ** 2))),
                                      rms_after_scale=float(np.sqrt(np.mean((difference - scale) ** 2))))
                    rows.append(result)
    return rows, edges


def infer(model, torch, image, camera):
    im = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
    k = None if camera is None else torch.as_tensor(camera, dtype=torch.float32)
    with torch.inference_mode():
        result = model.infer(im, camera=k)
    depth = result["depth"][0, 0].float().cpu().numpy()
    intrinsics = result["intrinsics"][0].float().cpu().numpy()
    assert depth.shape == image.shape[:2] and (depth > 0).all() and np.isfinite(depth).all()
    assert intrinsics.shape == (3, 3) and (intrinsics.diagonal() > 0).all() and np.isfinite(intrinsics).all()
    return depth, intrinsics


def figures(folder, examples):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(len(examples), 5, figsize=(14.4, 5.5), layout="constrained", squeeze=False)
    for row, (scene, images, target, depths, photo, mask) in zip(axes, examples, strict=True):
        for ax, arm, label in zip(row[:3], ("original", "alternate", "local_edit"), ("Original right", "Real alternate", "Only one edited tile"), strict=True):
            ax.imshow(images[arm])
            ax.set_title(f"{scene} · {label}", fontsize=9)
            if arm == "local_edit":
                x0, y0, x1, y1 = photo["patch_box_xyxy"]
                ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, edgecolor="white", linewidth=1, linestyle="--", facecolor="none"))
        baseline = depths["registered_original"]
        support = np.isfinite(target)
        limit = .10
        for ax, arm, label, valid in zip(row[3:], ("alternate", "local_edit"),
                         ("Real pair: Δ log depth", "Beyond tile: Δ log depth"), (support, support & mask["far_from_edit"]), strict=True):
            change = np.where(valid, np.log(depths[f"registered_{arm}"].astype(float) / baseline), np.nan)
            shading = ax.imshow(change, cmap="RdBu_r", vmin=-limit, vmax=limit)
            ax.set_title(label, fontsize=9)
        for ax in row:
            ax.axis("off")
    fig.colorbar(shading, ax=axes[:, 3:].ravel(), shrink=.8, location="bottom", label="Log depth ratio · same calibrated camera")
    fig.savefig(folder / "real-light-depth.png", dpi=160)
    plt.close(fig)


def main():
    import torch

    cfg = document(SPEC)[STAGE]
    pairs = cfg["pairs"]
    prior_path = OUT / f"stereo-photometry-{cfg['source_attempt']:03d}" / "run.json"
    prior = document(prior_path)
    assert prior["status"] == "completed"
    manifest, frozen = document(MANIFEST), document(FORMAL / "FROZEN_PLAN.json")
    weights = CHECKPOINT / "model.safetensors"
    config = CHECKPOINT / "config.json"
    git = ["git", "-C", str(REPOSITORY)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    assert revision == manifest["repository_commit"]
    assert not subprocess.check_output([*git, "status", "--porcelain", "--untracked-files=no"], text=True).strip()
    inputs = [p for scene in [*pairs, *pairs.values()] for p in source_paths(scene)]
    dependencies = [Path(sys.modules[name].__file__) for name in ("stereo", "assets", "geometry", "nyu", "nyu_boundary_audit", "nyu_precision_resolution")]
    dependencies.extend(sorted((REPOSITORY / "unidepth").rglob("*.py")))
    with run(STAGE, Path(__file__), [prior_path, MANIFEST, weights, config, *inputs], dependencies, SPEC) as (out, cfg):
        bound = document(out / "run.json")["input_sha256"]
        assert bound[weights.relative_to(ROOT).as_posix()] == manifest["checkpoint_sha256"] == frozen["inputs"]["checkpoint"]["sha256"]
        assert bound[config.relative_to(ROOT).as_posix()] == frozen["inputs"]["checkpoint_config"]["sha256"]
        for path in inputs:
            key = path.relative_to(ROOT).as_posix()
            assert bound[key] == prior["input_sha256"][key], key
        assert torch.cuda.is_available()
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        os.environ["HF_HUB_OFFLINE"] = "1"
        sys.path.insert(0, str(REPOSITORY))
        from unidepth.models import UniDepthV2

        warnings.filterwarnings("ignore", message="!! self.resolution_level not set, using default bounds !!")
        model = UniDepthV2.from_pretrained(str(CHECKPOINT), local_files_only=True).cuda().eval()
        ray_checks = 0
        first_rays = None

        def check_rays(_, inputs, outputs):
            nonlocal ray_checks, first_rays
            supplied = inputs[0].get("rays")
            if supplied is not None:
                assert torch.equal(outputs["rays"], supplied.flatten(2).transpose(1, 2))
                if first_rays is None:
                    first_rays = supplied.clone()
                else:
                    assert torch.equal(supplied, first_rays)
                ray_checks += 1

        rows, edge_rows, results, examples = [], [], {}, []
        with model.pixel_decoder.register_forward_hook(check_rays):
            for scene, alternate in pairs.items():
                first_rays = None
                a, b = source_paths(scene), source_paths(alternate)
                for i in (0, 2, 3, 4):
                    assert bound[a[i].relative_to(ROOT).as_posix()] == bound[b[i].relative_to(ROOT).as_posix()]
                images, masks, photo = variants(rgb(a[1]), rgb(b[1]), cfg)
                align = registration(images["original"], images["alternate"], cfg)
                disparity, _ = decode_pfm(a[3].read_bytes())
                visible = cv2.imread(str(a[4]), cv2.IMREAD_GRAYSCALE)
                assert visible is not None and disparity.shape == visible.shape == images["original"].shape[:2]
                calibrated = calibration(a[2])
                references, geom = right_reference(disparity, visible, calibrated, cfg)
                camera = calibrated["right"]
                matrix = np.array([[camera.fx, 0., camera.cx], [0., camera.fy, camera.cy], [0., 0., 1.]])
                depths, camera_head = {}, {}
                for mode in CAMERAS:
                    for arm, image in images.items():
                        key = f"{mode}_{arm}"
                        depths[key], estimated = infer(model, torch, image, None if mode == "auto" else matrix)
                        camera_head[key] = estimated.tolist()
                score, edges = score_scene(scene, depths, references, masks, cfg)
                rows.extend(score)
                edge_rows.extend(edges)
                np.savez_compressed(out / f"{scene}-score.npz", **{f"reference_{k}": v for k, v in references.items()},
                                    **depths, **{f"mask_{k}": v for k, v in masks.items()})
                photo["unchanged_far_from_edit_rgb"] = bool(np.array_equal(images["original"][masks["far_from_edit"]], images["local_edit"][masks["far_from_edit"]]))
                assert photo["unchanged_far_from_edit_rgb"]
                results[scene] = dict(alternate=alternate, registration=align, projection=geom, photometry=photo,
                                      actual_right_camera=matrix.tolist(), camera_head_intrinsics=camera_head)
                examples.append((scene, images, references["weighted"], depths, photo, masks))
                print(f"{scene}: {geom['right_weighted_support']} projected right reference pixels", flush=True)
        assert ray_checks == len(pairs) * len(ARMS)
        dev_core.csvout(out / "metric-scores.csv", rows)
        dev_core.csvout(out / "boundary-scores.csv", edge_rows)
        dev_core.dump(out / "result.json", dict(cases=results, inference_calls=len(pairs) * len(ARMS) * len(CAMERAS),
                    fixed_camera_rays_checked=ray_checks, revision=revision, torch=str(torch.__version__)))
        figures(out, examples)


if __name__ == "__main__":
    main()
