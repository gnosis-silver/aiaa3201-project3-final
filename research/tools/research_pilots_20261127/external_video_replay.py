"""Replay the teammate's model settings on the seven verified long video clips."""

from itertools import chain, islice
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from external_video_inputs import CLIPS, LEDGER, ORIGINAL
from pilot_io import ROOT, TOOLS, dev_core, document, fingerprints, run
from vda_windows import MODEL_SOURCES, model_transform, window_ids

sys.path.append(str(TOOLS / "research_round18_20261120"))
from models import model_receipts, original_models


SPEC = Path(__file__).with_name("external_video_replay_spec.json")


def decoded_frames(path, clip):
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened() and abs(capture.get(cv2.CAP_PROP_FPS) - clip["fps"]) < 1e-3
        for index in range(clip["frames"]):
            okay, image = capture.read()
            if not okay:
                raise ValueError(f"{path.name}: decoding stopped at frame {index}")
            yield image
        assert not capture.read()[0], path
    finally:
        capture.release()


def resize_max_side(image, limit):
    height, width = image.shape[:2]
    scale = min(1., limit / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1. else cv2.INTER_LINEAR)


def score_resolution(prediction, size):
    return resize_max_side(np.asarray(prediction, dtype=np.float32), size).astype(np.float16)


def predict_framewise(model, stream, cfg):
    import torch

    maps = []
    for frame in stream:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            prediction = model.infer_image(frame, input_size=cfg["model_input_size"])
        maps.append(score_resolution(prediction, cfg["scoring_max_side"]))
    return np.stack(maps)


def vda_frames(stream, size):
    for frame in stream:
        yield resize_max_side(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), size)


def predict_vda(model, stream, count, cfg):
    """Finalize one overlap at a time while retaining upstream keyframes and alignment."""
    import torch
    from torch.nn.functional import interpolate
    from utils.util import compute_scale_and_shift, get_interpolate_frames
    from video_depth_anything.video_depth import INFER_LEN, INTERP_LEN, KEYFRAMES, OVERLAP

    assert (INFER_LEN, INTERP_LEN, OVERLAP) == (32, 8, 10)
    first = next(stream)
    height, width = first.shape[:2]
    ratio = max(height, width) / min(height, width)
    size = cfg["model_input_size"]
    if ratio > 1.78:
        size = round(int(size * 1.777 / ratio) / 14) * 14
    transform = model_transform(size)
    rgb = chain((first,), stream)
    ids = window_ids(0, count, INFER_LEN, KEYFRAMES)
    anchor_slots = KEYFRAMES[:OVERLAP - INTERP_LEN]
    reference, kept, emitted = None, {}, []
    cursor = 0
    for order in ids:
        window = {}
        for index in order:
            if index in kept:
                window[index] = kept[index]
            elif index not in window:
                assert index == cursor
                image = next(rgb)
                assert image.shape == first.shape
                window[index] = transform({"image": image.astype(np.float32) / 255.})["image"]
                cursor += 1
        kept = window
        tensor = torch.from_numpy(np.stack([window[index] for index in order])).unsqueeze(0).cuda()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            raw = model(tensor)
        depth = interpolate(raw[0, :, None].float(), size=(height, width),
                            mode="bilinear", align_corners=True)[:, 0].cpu().numpy()
        del tensor, raw
        if reference is None:
            batch = depth[:-INTERP_LEN]
            reference = depth[anchor_slots].copy()
        else:
            fit = np.concatenate(reference)
            gain, bias = compute_scale_and_shift(np.concatenate(depth[:len(anchor_slots)]), fit,
                                                  np.ones_like(fit, dtype=bool))
            depth = depth * gain + bias
            depth[depth < 0] = 0
            aligned = depth[len(anchor_slots):OVERLAP]
            blend = get_interpolate_frames(pending, aligned)
            batch = chain(blend, depth[OVERLAP:-INTERP_LEN])
            reference[1] = depth[anchor_slots[1]]
        for image in islice(batch, count - len(emitted)):
            emitted.append(score_resolution(image, cfg["scoring_max_side"]))
        pending = depth[-INTERP_LEN:].copy()
    emitted.extend(score_resolution(image, cfg["scoring_max_side"])
                   for image in pending[:count - len(emitted)])
    assert next(rgb, None) is None and cursor == len(emitted) == count
    return np.stack(emitted)


def upstream_check(model, clip, cfg):
    count = cfg["upstream_check_frames"]
    frames = np.stack(list(islice(vda_frames(decoded_frames(CLIPS / clip["file"], clip),
                                             cfg["vda_rgb_max_side"]), count)))
    streamed = predict_vda(model, iter(frames), count, cfg)
    original, fps = model.infer_video_depth(frames, clip["fps"], input_size=cfg["model_input_size"],
                                            device="cuda", fp32=False)
    assert fps == clip["fps"]
    comparison = np.stack([score_resolution(image, cfg["scoring_max_side"]) for image in original])
    maximum = float(np.max(np.abs(comparison.astype(np.float32) - streamed)))
    assert maximum == 0., maximum
    return dict(clip=clip["id"], frames=count, comparisons=int(comparison.size), max_absolute_difference=maximum)


def main():
    import torch

    receipt = document(LEDGER)
    clips = receipt["clips"]
    paths = [CLIPS / clip["file"] for clip in clips]
    assert all(dev_core.legacy.sha(path) == clip["sha256"] for path, clip in zip(paths, clips, strict=True))
    assert dev_core.legacy.sha(ORIGINAL) == receipt["scoring_script_sha256"]
    owners, model_hashes = model_receipts(fingerprints)
    inputs = [LEDGER, ORIGINAL, *paths, *(ROOT / name for name in model_hashes)]
    helpers = tuple(Path(sys.modules[name].__file__) for name in ("models", "vda_windows", "external_video_inputs"))
    with run("external-video-replay", Path(__file__), inputs, (*MODEL_SOURCES, *helpers), SPEC) as (folder, cfg):
        cv2.setNumThreads(2)
        da, vda, _ = original_models()
        torch.backends.cudnn.benchmark = True
        rows = []
        with torch.inference_mode():
            comparison = upstream_check(vda, min(clips, key=lambda clip: clip["frames"]), cfg)
            print(f"Upstream check {comparison}", flush=True)
            for clip, path in zip(clips, paths, strict=True):
                torch.cuda.reset_peak_memory_stats()
                start = perf_counter()
                dav2 = predict_framewise(da, decoded_frames(path, clip), cfg)
                video = predict_vda(vda, vda_frames(decoded_frames(path, clip), cfg["vda_rgb_max_side"]),
                                    clip["frames"], cfg)
                assert dav2.shape == video.shape and len(video) == clip["frames"]
                assert np.isfinite(dav2).all() and np.isfinite(video).all()
                np.savez_compressed(folder / f"{clip['id']}.npz", DAv2=dav2, VDA=video)
                rows.append(dict(id=clip["id"], shape=dav2.shape, fps=clip["fps"], seconds=perf_counter() - start,
                                 peak_allocated_bytes=torch.cuda.max_memory_allocated()))
                print(f"{clip['id']}: {dav2.shape} prediction pairs in {rows[-1]['seconds']:.1f} s", flush=True)
        dev_core.dump(folder / "result.json", dict(clips=rows, models=owners, settings=cfg, upstream_check=comparison,
                      precision="input and stored output as in packaged evaluation, including float16 maps",
                      torch=str(torch.__version__), opencv=cv2.__version__, gpu=torch.cuda.get_device_name()))


if __name__ == "__main__":
    main()
