"""Measure UniDepthV2's response to paired gain and saturation on NYUv2 development scenes."""

from collections import Counter
from pathlib import Path
import subprocess
import sys
import warnings

import h5py
import numpy as np

from pilot_io import FORMAL, ROOT, dev_core, document, run
from protocol import CI, DATA, DEVELOPMENT, OLD_INPUTS, calibration, cv_tables, scene_sample
from nyu import CHECKPOINT, MANIFEST, REPOSITORY, inference
from nyu_scoring_protocol import CV, baseline_rows
from nyu_exposure_scores import AUTO, CONDITIONS, FIXED, brightness, exposure_views, image_scores, summaries


STAGE = "nyu-exposure"
SPEC = Path(__file__).with_name("nyu_exposure_spec.json")
OUT = ROOT / "outputs/part3/research-pilots-20261127"
AUDIT = ("original", "dark", "bright_clip", "dark_recovered", "bright_recovered")


def plot(path, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("Original", "½× gain", "2× + clip", "½×, reversed", "2× + clip, reversed",
              "Original, median norm.", "½×, median norm.", "2× + clip, median norm.")
    table = {(r["method"], r["condition"]): r for r in results["summary"]}
    changes = {(r["method"], r["condition"]): r for r in results["comparisons"]}
    colors = ("#566979", "#18847a")
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 5.05), layout="constrained")
    y = np.arange(len(AUTO))
    for ax, metric, title, unit in zip(axes[:2], ("course_absrel", "confirmed_recall"),
                                      ("Metric depth error", "Range-backed edge recall"),
                                      ("AbsRel (%)", "Recall (%)"), strict=True):
        for method, name, offset, color in zip(("raw", "strict003"), ("Raw", "Strict003"), (-.16, .16), colors, strict=True):
            ax.barh(y + offset, [100 * table[method, arm][metric] for arm in AUTO], height=.29, color=color, label=name)
        ax.set(yticks=y, yticklabels=labels, xlabel=unit, title=title)
        ax.invert_yaxis()
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2)
    names = ("½× gain", "2× + clip")
    for i, (camera, label, color) in enumerate((("", "Automatic intrinsics", colors[0]), ("fixed_", "Fixed intrinsics", colors[1]))):
        series = [100 * changes["raw", camera + arm]["rms_log_after_scale"] for arm in FIXED[1:]]
        axes[2].barh(np.arange(len(names)) + .31 * (i - .5), series, height=.29, color=color, label=label)
    axes[2].set(yticks=np.arange(len(names)), yticklabels=names, xlabel="RMS residual log depth × 100", title="Change after removing overall scale")
    axes[2].invert_yaxis()
    axes[2].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.19)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def assert_bindings(folder, path_list, prior, frozen, original_ids, source, manifest):
    receipt = document(folder / "run.json")
    bound = receipt["input_sha256"]
    for path in path_list:
        key = path.relative_to(ROOT).as_posix()
        assert bound[key] == prior["output_sha256"][key], key
    for name in ("dataset_sha256", "checkpoint_sha256"):
        path = DATA if name == "dataset_sha256" else CHECKPOINT / "model.safetensors"
        assert bound[path.relative_to(ROOT).as_posix()] == manifest[name]
    assert bound[DATA.relative_to(ROOT).as_posix()] == source["data_sha256"]
    assert bound[dev_core.legacy.SPLITS.relative_to(ROOT).as_posix()] == source["split_sha256"]
    assert bound[(CHECKPOINT / "config.json").relative_to(ROOT).as_posix()] == frozen["inputs"]["checkpoint_config"]["sha256"]
    for image_id in original_ids:
        path = DEVELOPMENT / "raw_predictions" / f"{image_id:04d}.npy"
        assert bound[path.relative_to(ROOT).as_posix()] == source["prediction_sha256"][str(image_id)]


def main():
    import torch

    cfg = document(SPEC)[STAGE]
    anchor = OUT / f"nyu-precision-resolution-{cfg['anchor_attempt']:03d}"
    prior = document(anchor / "run.json")
    anchor_rows = document(anchor / "sample.json")
    ids, scenes, folds, models, old_strict = cv_tables()
    anchor_ids = [r["image_id"] for r in anchor_rows]
    assert len(anchor_ids) == len(set(anchor_ids)) == 80 and set(anchor_ids) <= set(ids)
    assert all((scenes[r["image_id"]], folds[r["image_id"]]) == (r["scene"], r["fold"]) for r in anchor_rows)
    selected = scene_sample(ids, scenes, folds, cfg["scene_count"], excluded=anchor_ids)
    assert not {scenes[i] for i in selected} & {scenes[i] for i in anchor_ids}
    assert len({scenes[i] for i in selected}) == cfg["scene_count"]
    dev_core.legacy.assert_development([*selected, *anchor_ids])
    original, earlier = baseline_rows()
    manifest, source = document(MANIFEST), document(OLD_INPUTS)
    revision = subprocess.check_output(["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"], text=True).strip()
    assert revision == manifest["repository_commit"]
    status = subprocess.check_output(["git", "-C", str(REPOSITORY), "status", "--porcelain", "--untracked-files=no"], text=True)
    assert not status.strip() and earlier["arguments"]["resolution_level"] is None
    prior_files = [anchor / "sample.json"]
    assert prior["status"] == "completed" and torch.__version__ == earlier["torch"]
    predictions = [DEVELOPMENT / "raw_predictions" / f"{i:04d}.npy" for i in selected]
    inputs = [DATA, dev_core.legacy.SPLITS, MANIFEST, OLD_INPUTS, anchor / "run.json", *prior_files,
              CV / "outer_models.json", CV / "risk_strict.csv", CV / "run.json", DEVELOPMENT / "run.json",
              DEVELOPMENT / "per_image_metrics.csv", CHECKPOINT / "model.safetensors", CHECKPOINT / "config.json", *predictions]
    sources = [Path(sys.modules[name].__file__) for name in ("protocol", "calibration_models", "evaluate_nyu", "nyu",
               "nyu_exposure_scores", "nyu_precision_resolution", "nyu_boundary_audit", "nyu_scoring_protocol")]
    sources.extend(sorted((REPOSITORY / "unidepth").rglob("*.py")))
    rng = np.random.default_rng(cfg["inference_seed"])
    with run(STAGE, Path(__file__), inputs, sources, SPEC) as (out, cfg):
        assert_bindings(out, prior_files, prior, document(FORMAL / "FROZEN_PLAN.json"), selected, source, manifest)
        assert torch.cuda.is_available()
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        sys.path.insert(0, str(REPOSITORY))
        from unidepth.models import UniDepthV2

        warnings.filterwarnings("ignore", message="!! self.resolution_level not set, using default bounds !!")
        model = UniDepthV2.from_pretrained(str(CHECKPOINT), local_files_only=True).cuda().eval()
        assert not hasattr(model, "resolution_level") and all(p.dtype == torch.float32 for p in model.parameters())
        fixed_rays = 0

        def check_rays(_, inputs, result):
            nonlocal fixed_rays
            supplied = inputs[0].get("rays")
            if supplied is not None:
                assert torch.equal(result["rays"], supplied.flatten(2).transpose(1, 2))
                fixed_rays += 1

        scores, changes, photo, replay = [], [], [], []
        with h5py.File(DATA, "r") as data, model.pixel_decoder.register_forward_hook(check_rays):
            anchors = [dict(image_id=i, scene=scenes[i], median_linear_luma=brightness(data["images"][i].transpose(2, 1, 0))) for i in anchor_ids]
            target = float(np.median([item["median_linear_luma"] for item in anchors]))
            assert target > 0.
            roster = [dict(image_id=i, scene=scenes[i], fold=folds[i]) for i in selected]
            dev_core.dump(out / "roster.json", dict(evaluation=roster, gain_target=target, anchors=anchors))
            for index, case in enumerate(roster):
                i = case["image_id"]
                rgb = data["images"][i].transpose(2, 1, 0)
                images, affected, luminosity = exposure_views(rgb, target, cfg)
                photo.append(dict(**case, **luminosity))
                original_z, original_k = inference(model, images["original"])
                raw_depths, cameras = {"original": original_z}, {"original": original_k}
                for arm in rng.permutation(AUTO[1:]).tolist():
                    raw_depths[arm], cameras[arm] = inference(model, images[arm])
                for arm in rng.permutation(FIXED).tolist():
                    raw_depths[f"fixed_{arm}"], _ = inference(model, images[arm], original_k)
                cached = dev_core.legacy.pred(i)
                delta = np.abs(cached - original_z)
                assert delta.max() <= cfg["cache_max_error_m"] and delta.mean() <= cfg["cache_mean_error_m"]
                curve = models[str(case["fold"])]["risk_strict"]
                assert not curve["requires_rgb"]
                estimated = {arm: dict(raw=raw_depths[arm][CI], strict003=calibration.apply(raw_depths[arm], curve)[CI])
                             for arm in CONDITIONS}
                filled, sensor = (data[label][i].T[CI] for label in ("depths", "rawDepths"))
                rows, paired = image_scores(case, estimated, filled, sensor, affected[CI], cameras, cfg)
                clean = {r["method"]: r["course_absrel"] for r in rows if r["condition"] == "original"}
                assert abs(clean["raw"] - float(original[i]["AbsRel"])) < 1e-6
                assert abs(clean["strict003"] - float(old_strict[i]["AbsRel"])) < 1e-6
                replay.append(dict(**case, exact=bool(np.array_equal(original_z, cached)), max_delta_m=float(delta.max()),
                                   raw_absrel=clean["raw"], strict_absrel=clean["strict003"]))
                scores.extend(rows)
                changes.extend(paired)
                np.savez_compressed(out / f"{i:04d}.npz", **{f"depth_{arm}": z for arm, z in raw_depths.items()},
                                    **{f"camera_{arm}": k for arm, k in cameras.items()})
                if index == 0:
                    maps = {f"{arm}_{method}": np.clip(estimated[arm][method], .001, 10) for arm in AUDIT for method in ("raw", "strict003")}
                    np.savez_compressed(out / "score-audit.npz", image_id=np.array(i), filled=filled, sensor=sensor, affected=affected[CI], **maps)
                if (index + 1) % 10 == 0:
                    print(f"{index + 1}/{len(roster)} scenes, {fixed_rays} fixed-intrinsics calls", flush=True)
        assert fixed_rays == len(roster) * len(FIXED)
        assert Counter(r["condition"] for r in scores) == dict.fromkeys(CONDITIONS, 2 * len(roster))
        report = summaries(scores, changes, photo, cfg)
        report.update(scenes=len(roster), exact_clean_replays=sum(r["exact"] for r in replay), fixed_rays_checked=fixed_rays,
                      evaluations=len(roster) * len(CONDITIONS), blind_target_linear_luma=target, torch=str(torch.__version__), revision=revision)
        dev_core.csvout(out / "per-image.csv", scores)
        dev_core.csvout(out / "depth-changes.csv", changes)
        dev_core.csvout(out / "photometry.csv", photo)
        dev_core.csvout(out / "cache-replay.csv", replay)
        dev_core.dump(out / "result.json", report)
        plot(out / "exposure-contrast.png", report)


if __name__ == "__main__":
    main()
