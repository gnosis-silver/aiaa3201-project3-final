"""Replay the pinned VDA and DAv2 on controlled lateral thin-structure windows."""

import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from pilot_io import ROOT, dev_core, document, fingerprints, run
from protocol import array_digest
from tum_vda_short import forward, prepare
from tum_video_models import model_receipts, model_transform, original_models
from vda_windows import REPO, MODEL_SOURCES
from video_thin_scene import geometry, profile_coordinates, render
from video_thin_scores import write_scores


STAGE = "video-thin"
SPEC = Path(__file__).with_name("video_thin_spec.json")


def maps(model, frames, source, targets, shape):
    from torch.nn.functional import interpolate

    order = dict(source_frames=list(source), encoding_positions=list(range(len(source))))
    output, stat = forward(model, (), frames, order)
    images = interpolate(output[0, list(targets), None].float(), size=shape, mode="bilinear", align_corners=True)[:, 0]
    return images.cpu().numpy(), stat


def profile(prediction, x, y, bounds):
    spread = np.diff(np.quantile(prediction[24:-24, 24:-24].astype(np.float64), bounds))[0]
    assert np.isfinite(prediction).all() and spread > 1e-6
    return prediction[y[None, :, None], x], spread


def sample_outputs(da, vda, transform, rgb, painted, case, cfg, size, devices):
    torch = devices
    count, height, width = rgb.shape[:3]
    targets = cfg["target_slots"][str(size)]
    anchor = cfg["anchor_slot"]
    assert count == 32 and anchor in targets
    actual = prepare(rgb, transform)
    counterfactual = prepare(painted, transform)
    np.testing.assert_array_equal(actual[anchor], counterfactual[anchor])
    base_rgb_sha = {str(t): array_digest(actual[t]) for t in targets}
    y, x, offset = profile_coordinates(case, cfg)
    stat = []
    with torch.inference_mode():
        ordered, info = maps(vda, actual, range(count), targets, (height, width))
        stat.append(dict(method="ordered", target="all", **info))
        paint, info = maps(vda, counterfactual, range(count), [anchor], (height, width))
        stat.append(dict(method="same_rgb_paint", target=anchor, **info))
        repeats, frames, single = [], [], []
        for t in targets:
            sequence = [t] * count
            assert sequence[t] == t
            repeat, info = maps(vda, actual, sequence, [t], (height, width))
            repeats.append(repeat[0])
            stat.append(dict(method="repeat", target=t, **info))
            torch.cuda.synchronize()
            start = perf_counter()
            one = da.infer_image(np.ascontiguousarray(rgb[t, ..., ::-1]), input_size=size)
            torch.cuda.synchronize()
            stat.append(dict(method="dav2", target=t, frames=1, elapsed_ms=(perf_counter() - start) * 1000))
            single.append(one)
            frames.append(t)
    outputs = np.stack([ordered, np.stack(repeats), np.stack(single)])
    assert outputs.shape == (3, len(targets), height, width) and outputs.dtype == np.float32
    # Unmodified output units are saved along the fixed geometry profiles.
    values, ranges = [], []
    bounds = cfg["scale_quantiles"]
    for sequence in outputs:
        out = [profile(image, x[t], y, bounds) for image, t in zip(sequence, targets, strict=True)]
        p, scale = zip(*out, strict=True)
        values.append(np.stack(p))
        ranges.append(scale)
    flipped, flipped_scale = profile(paint[0], x[anchor], y, bounds)
    sample = dict(depth=np.stack(values), scales=np.asarray(ranges), offset=offset[targets], slots=np.array(frames),
                  matched_paint=flipped, matched_scale=np.array(flipped_scale))
    evidence = dict(transformed_height=actual.shape[-2], transformed_width=actual.shape[-1],
                    full_window_frames=count, transformed_target_sha256=base_rgb_sha,
                    matched_target_sha256=array_digest(counterfactual[anchor]))
    return sample, stat, evidence, outputs


def main():
    import torch

    cfg = document(SPEC)[STAGE]
    cases = [geometry(i, cfg) for i in range(cfg["layouts"])]
    owners, hashes = model_receipts(fingerprints)
    source = [Path(sys.modules[module].__file__) for module in (
        "protocol", "scene", "models", "tum_vda_short", "tum_video_models", "vda_windows", "video_thin_scene", "video_thin_scores")]
    source += [*MODEL_SOURCES, REPO / "video_depth_anything/motion_module/motion_module.py"]
    with run(STAGE, Path(__file__), [ROOT / name for name in hashes], source, SPEC) as (out, cfg):
        receipt = document(out / "run.json")
        assert all(receipt["input_sha256"][name] == digest for name, digest in hashes.items())
        os.environ["HF_HUB_OFFLINE"] = "1"
        da, vda, transform_280 = original_models()
        transforms = {280: transform_280, 518: model_transform(518)}
        profiles, clock, inputs = {}, [], []
        saved_examples = None
        for item in cases:
            name = item["layout"]
            rgb, painted = render(item, cfg)
            anchor = cfg["anchor_slot"]
            layout_evidence = dict(layout=name, rgb_sha256=array_digest(rgb), matched_rgb_sha256=array_digest(painted),
                                   target_original_sha256=array_digest(rgb[anchor]), target_paint_sha256=array_digest(painted[anchor]),
                                   rgb_dimensions=rgb.shape, edited_pixels_by_frame=np.any(rgb != painted, axis=-1).sum(axis=(1, 2)), sizes={})
            for size, transform in transforms.items():
                saved, times, evidence, outputs = sample_outputs(da, vda, transform, rgb, painted, item, cfg, size, torch)
                key = f"{name}__{size}__"
                profiles.update({key + key_name: array for key_name, array in saved.items()})
                clock.extend(dict(layout=name, size=size, **row) for row in times)
                layout_evidence["sizes"][str(size)] = evidence
                if saved_examples is None:
                    a, b = 6, 24
                    targets = cfg["target_slots"][str(size)]
                    saved_examples = dict(layout=name, rgb=rgb[[a, b]], slots=np.asarray([a, b]),
                                          ordered=outputs[0, [targets.index(a), targets.index(b)]])
            inputs.append(layout_evidence)
            print(f"{name}: {len(cfg['target_slots']['280'])} target frames at 280 and {len(cfg['target_slots']['518'])} at 518", flush=True)
        np.savez_compressed(out / "profiles.npz", **profiles)
        np.savez_compressed(out / "example.npz", **saved_examples)
        dev_core.csvout(out / "runtime.csv", clock)
        dev_core.dump(out / "inputs.json", dict(layouts=cases, evidence=inputs, models=owners,
                      torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name()))
        write_scores(profiles, cases, cfg, saved_examples, out)


if __name__ == "__main__":
    main()
