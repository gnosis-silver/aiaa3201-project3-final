"""Replay low-contrast thin structures and a controlled reveal using identical target RGB."""

from collections import defaultdict
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pilot_io import ROOT, dev_core, document, fingerprints, run
from protocol import array_digest
from tum_vda_short import prepare
from tum_video_models import model_receipts, model_transform, original_models
from vda_windows import MODEL_SOURCES, REPO
from video_thin import maps, profile
from video_thin_scene import base_frames, geometry, profile_coordinates, render
from video_thin_scores import read_profile


STAGE = "video-thin-recovery"
SPEC = Path(__file__).with_name("video_thin_recovery_spec.json")
METHODS = ("ordered", "repeat", "dav2")
THRESHOLD = "joint_03"


def render_hard(scene, cfg, contrast):
    background = base_frames(scene, cfg).astype(np.float32)
    apparent, _ = render(scene, cfg)
    clear = np.clip(np.rint(background + contrast * (apparent.astype(np.float32) - background)), 0, 255).astype(np.uint8)
    covered = clear.copy()
    slot = scene["switch"]
    center = scene["centers_px"][slot]
    # The plate covers the scored strip, with the other optical features left in view.
    for i in cfg["covered_frames"]:
        shift = cfg["focal_px"] * scene["travel_m"][i] / 1.4
        column = int(round(center - shift))
        cv2.rectangle(covered[i], (column-20, 67), (column+20, 155), (137,122,111), -1)
    assert np.flatnonzero(np.any(clear != covered, axis=(1, 2, 3))).tolist() == cfg["covered_frames"]
    return clear, covered


def compare_window(da, vda, transform, rgb, targets, size, ids):
    from time import perf_counter
    import torch

    actual = prepare(rgb, transform)
    n = len(actual)
    shape = rgb.shape[1:3]
    whole, log = maps(vda, actual, range(n), targets, shape)
    timing = [dict(**ids, method="ordered", frame=-1, ms=log["forward_ms"])]
    repeated, single = [], []
    for i in targets:
        expected = actual[i].copy()
        estimate, row = maps(vda, actual, [i]*n, [i], shape)
        np.testing.assert_array_equal(actual[i], expected)
        repeated.append(estimate[0])
        timing.append(dict(**ids, method="repeat", frame=i, ms=row["forward_ms"]))
        torch.cuda.synchronize()
        before = perf_counter()
        im = np.ascontiguousarray(rgb[i, ..., ::-1])
        single.append(da.infer_image(im, input_size=size))
        torch.cuda.synchronize()
        timing.append(dict(**ids, method="dav2", frame=i, ms=(perf_counter()-before)*1000))
    return np.stack((whole, np.stack(repeated), np.stack(single))), timing


def first_run(records, first_visible):
    details = {r["frame"]: bool(r[THRESHOLD]) for r in records}
    for source in sorted(details):
        if source >= first_visible and details[source] and details.get(source+1, False):
            return source-first_visible
    return None


def summarize(rows, cfg):
    detailed = []
    for key in ((r["layout"], r["size"], r["arm"], r["frame"], r["strip"]) for r in rows if r["method"] == "ordered"):
        detailed.append(key)
    table = {(r["layout"], r["size"], r["arm"], r["frame"], r["strip"], r["method"]): r for r in rows}
    result = {}
    for size in cfg["sizes"]:
        section = {}
        for arm in ("thin", "reveal"):
            valid = [k for k in detailed if k[1] == size and k[2] == arm and
                     (arm == "thin" or k[3] > max(cfg["covered_frames"]))]
            for kind in ("rod", "paint"):
                keys = [k for k in valid if table[(*k, "ordered")]["kind"] == kind]
                if not keys:
                    continue
                status = np.asarray([[table[(*k, model)][THRESHOLD] for model in METHODS] for k in keys], bool)
                section[f"{arm}_{kind}"] = dict(total=len(keys), **{m: int(status[:, i].sum()) for i, m in enumerate(METHODS)},
                   missed_by_both_single_frame=int((~status[:, 1:].any(axis=1)).sum()),
                   recovered_from_both_misses=int((status[:,0] & ~status[:,1:].any(axis=1)).sum()),
                   lost_from_both_hits=int((~status[:,0] & status[:,1:].all(axis=1)).sum()))
        series = defaultdict(list)
        for row in rows:
            if row["size"] == size and row["arm"] == "reveal":
                series[row["layout"], row["method"]].append(row)
        traces = [dict(layout=layout, method=method, frames_to_two_correct=first_run(group, 18),
                      covered_false=sum(r[THRESHOLD] for r in group if r["frame"] < 18))
                  for (layout, method), group in series.items()]
        section["reveal_traces"] = traces
        result[str(size)] = section
    return result


def plot(out, summary):
    fig, axes = plt.subplots(1, 2, figsize=(9.9, 4.6), constrained_layout=True)
    for axis, size in zip(axes, (280, 518), strict=True):
        data = summary[str(size)]
        names = ("thin_rod", "thin_paint", "reveal_rod")
        x = np.arange(len(names))
        for i, method in enumerate(METHODS):
            values = [100*data[name][method]/data[name]["total"] for name in names]
            axis.bar(x + .23*(i-1), values, width=.2, label=method)
        axis.set(title=f"Short side {size} px", ylabel="Detected as foreground (%)",
                 xticks=x, xticklabels=("Thin rod", "Flat paint", "Revealed rod"), ylim=(0,105))
        axis.legend(fontsize=8)
    fig.savefig(out / "thin-recovery.png", dpi=150)
    plt.close(fig)


def main():
    import torch

    inputs, model_hashes = model_receipts(fingerprints)
    module_paths = [Path(sys.modules[name].__file__) for name in
                    ("protocol", "scene", "tum_vda_short", "tum_video_models", "video_thin", "video_thin_scene",
                     "video_thin_scores", "vda_windows")]
    module_paths += [*MODEL_SOURCES, REPO / "video_depth_anything/motion_module/motion_module.py"]
    with run(STAGE, Path(__file__), [ROOT / name for name in model_hashes], module_paths, SPEC) as (out, cfg):
        cases = [geometry(8+i, cfg) for i in range(cfg["layouts"])]
        coordinates = [profile_coordinates(scene, cfg) for scene in cases]
        da, vda, transformation = original_models()
        transforms = {280: transformation, 518: model_transform(518)}
        rows, timings, raster_info = [], [], []
        saved_profiles = {}
        with torch.inference_mode():
            for i, (scene, coords) in enumerate(zip(cases, coordinates, strict=True)):
                contrast = cfg["contrasts"][i % len(cfg["contrasts"])]
                y, positions, offsets = coords
                clear, obscured = render_hard(scene, cfg, contrast)
                slot = scene["switch"]
                for f in cfg["covered_frames"]:
                    center_index = positions[f, slot, :, positions.shape[-1] // 2]
                    pixels = obscured[f, y[:, None], center_index[:, None] + np.arange(-2, 3)]
                    assert (pixels == [137,122,111]).all()
                for arm, images, targets in (("thin", clear, cfg["simple_targets"]),
                                              ("reveal", obscured, cfg["occlusion_targets"])):
                    raster_info.append(dict(layout=scene["layout"], arm=arm, sha256=array_digest(images),
                                            geometry=scene, contrast=contrast, targets=targets))
                    # Cross-check the hardest cases at both sizes while retaining both treatment arms.
                    sizes = cfg["sizes"] if i < cfg["large_size_layouts"] else [280]
                    for size in sizes:
                        ids = dict(layout=scene["layout"], size=size, arm=arm)
                        outputs, cost = compare_window(da, vda, transforms[size], images, targets, size, ids)
                        timings.extend(cost)
                        strips = range(4) if arm == "thin" else (scene["switch"],)
                        for m, method in enumerate(METHODS):
                            for j, t in enumerate(targets):
                                d, scale = profile(outputs[m,j], positions[t], y, cfg["scale_quantiles"])
                                label = f"{scene['layout']}__{arm}__{size}__{method}__{t}"
                                saved_profiles[f"{label}__depth"] = d
                                saved_profiles[f"{label}__scale"] = np.asarray(scale)
                                for k in strips:
                                    width = scene["strip_width_px"][k]
                                    stats = read_profile(d[k], scale, offsets[t,k], width, cfg)
                                    rows.append(dict(**ids, method=method, frame=t, strip=k, width_px=width,
                                       contrast=contrast, kind=scene["labels"][k], **stats))
                print(f"{scene['layout']}: low-contrast and reveal controls", flush=True)
        summary = summarize(rows, cfg)
        dev_core.csvout(out / "scores.csv", rows)
        dev_core.csvout(out / "runtime.csv", timings)
        np.savez_compressed(out / "profiles.npz", **saved_profiles)
        dev_core.dump(out / "cases.json", raster_info)
        dev_core.dump(out / "result.json", dict(results=summary, models=inputs,
                      layouts=cfg["layouts"], primary_threshold=THRESHOLD))
        plot(out, summary)


if __name__ == "__main__":
    main()
