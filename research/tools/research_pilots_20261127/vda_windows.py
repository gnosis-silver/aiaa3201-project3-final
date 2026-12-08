"""Capture raw VDA windows through the pinned upstream inference function."""

from collections import defaultdict
from math import ceil
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import cv2
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from protocol import array_digest


VDA_SPEC = Path(__file__).with_name("vda_window_spec.json")
REPO = ROOT / "sources/repositories/video-depth-anything"
CHECKPOINT = ROOT / "sources/checkpoints/vda-small/video_depth_anything_vits.pth"
SOURCE = REPO / "assets/example_videos/davis_rollercoaster.mp4"
BASELINE = ROOT / "outputs/part2/part2b_video/baseline-001"
PILOTS = ROOT / "outputs/part3/research-pilots-20261127"
MODEL_SOURCES = (
    REPO / "video_depth_anything/video_depth.py", REPO / "video_depth_anything/dpt_temporal.py",
    REPO / "video_depth_anything/util/transform.py", REPO / "utils/dc_utils.py", REPO / "utils/util.py",
)


def window_ids(origin, end, window_length, keyframes):
    stride = window_length - len(keyframes)
    ids = []
    for start in range(origin, end, stride):
        indices = np.minimum(np.arange(start, start + window_length), end - 1)
        if ids:
            indices[:len(keyframes)] = ids[-1][keyframes]
        ids.append(indices)
    assert len(ids) == ceil((end - origin) / stride)
    return np.stack(ids)


def output_resolution(input_size, frame_shape):
    h, w = frame_shape
    ratio = max(h, w) / min(h, w)
    return round(input_size * 1.777 / ratio / 14) * 14 if ratio > 1.78 else input_size


def model_transform(size):
    from torchvision.transforms import Compose
    from video_depth_anything.util.transform import NormalizeImage, PrepareForNet, Resize

    return Compose([
        Resize(width=size, height=size, resize_target=False, keep_aspect_ratio=True,
               ensure_multiple_of=14, resize_method="lower_bound", image_interpolation_method=cv2.INTER_CUBIC),
        NormalizeImage(mean=[.485, .456, .406], std=[.229, .224, .225]),
        PrepareForNet(),
    ])


def forward_capture(model, ids, hashes, output_shape, name):
    from torch.nn.functional import interpolate

    base = model.forward
    captures, shapes = [], []

    def forward(tensor):
        position = len(captures)
        assert tensor.shape[:2] == (1, ids.shape[1]) and position < len(ids)
        received = [array_digest(frame) for frame in tensor[0].cpu().numpy()]
        assert received == [hashes[i] for i in ids[position]], (name, position)
        depth = base(tensor)
        converted = depth.to(tensor.dtype).flatten(0, 1).unsqueeze(1)
        resized = interpolate(converted, size=output_shape, mode="bilinear", align_corners=True)
        array = resized[:, 0].cpu().numpy()
        assert np.isfinite(array).all() and array.shape == (ids.shape[1], *output_shape)
        captures.append(array)
        shapes.append(list(tensor.shape))
        print(f"{name}: captured window {position + 1}/{len(ids)}", flush=True)
        return depth

    return forward, captures, shapes


def main():
    with run("vda-windows", Path(__file__), [SOURCE, CHECKPOINT, BASELINE / "run.json", BASELINE / "raw_depths.npz"],
             (*MODEL_SOURCES, Path(sys.modules["protocol"].__file__)), VDA_SPEC) as (folder, config):
        meta = document(BASELINE / "run.json")
        assert meta["status"] == "passed"
        git = ["git", "-C", str(REPO)]
        assert subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == meta["repository_commit"]
        assert not subprocess.check_output([*git, "status", "--porcelain"], text=True).strip()
        for path, field in ((CHECKPOINT, "checkpoint_sha256"), (SOURCE, "video_sha256")):
            assert dev_core.legacy.sha(path) == meta[field]

        sys.path.insert(0, str(REPO))
        import torch
        from utils.dc_utils import read_video_frames
        from video_depth_anything.video_depth import INFER_LEN, INTERP_LEN, KEYFRAMES, OVERLAP, VideoDepthAnything

        assert torch.cuda.is_available() and (INFER_LEN, OVERLAP, INTERP_LEN) == (32, 10, 8)
        torch.set_num_threads(2)
        arguments = meta["arguments"]
        frames, fps = read_video_frames(str(SOURCE), arguments["max_len"], -1, arguments["max_res"])
        assert list(frames.shape) == meta["inference_rgb_shape"] and fps == meta["source_video"]["fps"]
        model = VideoDepthAnything(encoder="vits", features=64, out_channels=[48, 96, 192, 384], metric=False)
        model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True), strict=True)
        model = model.cuda().eval()
        input_size = arguments["input_size"]
        transform = model_transform(output_resolution(input_size, frames.shape[1:3]))
        hashes = [array_digest(transform({"image": frame.astype(np.float32) / 255.})["image"]) for frame in frames]
        outputs, manifests = {}, defaultdict(list)
        with np.load(BASELINE / "raw_depths.npz", allow_pickle=False) as old:
            archived = old["depths"]
        assert archived.dtype == np.float32 and archived.shape == frames.shape[:-1]
        amplitude = float(np.ptp(archived))
        assert amplitude > 0
        schedules = {}
        origins = config["origins"]
        for origin in origins:
            key = f"origin_{origin}"
            schedules[key] = (frames[origin:], window_ids(origin, len(frames), INFER_LEN, KEYFRAMES), origin)
        for frame in config["static_source_frames"]:
            key = f"static_{frame}"
            schedules[key] = (np.repeat(frames[frame:frame + 1], INFER_LEN, axis=0),
                              np.full((1, INFER_LEN), frame), None)

        torch.cuda.reset_peak_memory_stats()
        baseline_check = {}
        for key, (images, ids, origin) in schedules.items():
            forward, raw, shapes = forward_capture(model, ids, hashes, frames.shape[1:3], key)
            with patch.object(model, "forward", new=forward), torch.inference_mode():
                if origin is None:
                    # For the static control use just one upstream model window. The API would pad a second.
                    pixel = torch.from_numpy(transform({"image": images[0].astype(np.float32) / 255.})["image"])
                    stack = pixel[None, None].expand(1, INFER_LEN, -1, -1, -1).contiguous().cuda()
                    with torch.autocast(device_type="cuda", enabled=True):
                        model.forward(stack)
                    del stack
                else:
                    stitched, fps_after = model.infer_video_depth(images, fps, input_size=input_size, device="cuda", fp32=False)
                    assert fps_after == fps and stitched.shape == images.shape[:-1]
                    if origin == 0:
                        difference = np.abs(stitched - archived) / amplitude
                        baseline_check = dict(exact=bool(np.array_equal(stitched, archived)),
                                              range_normalized_mae=float(difference.mean()),
                                              range_normalized_p99=float(np.quantile(difference, .99)),
                                              range_normalized_max=float(difference.max()))
                        print(f"Archived VDA comparison: {baseline_check}", flush=True)
                        dev_core.dump(folder / "baseline-check.json", baseline_check)
                        assert baseline_check["range_normalized_mae"] <= config["baseline_max_range_normalized_mae"]
                        assert baseline_check["range_normalized_p99"] <= config["baseline_max_range_normalized_p99"]
                    outputs[f"{key}_upstream"] = stitched
            assert len(raw) == len(ids)
            outputs[f"{key}_raw"] = np.stack(raw)
            outputs[f"{key}_ids"] = ids
            manifests[key] = [dict(window=i, source_frame_ids=sequence, model_input=shapes[i])
                              for i, sequence in enumerate(ids)]

        np.savez_compressed(folder / "windows.npz", **outputs)
        dev_core.dump(folder / "model-windows.json", dict(windows=manifests, transformed_rgb_sha256=hashes))
        dev_core.dump(folder / "result.json", dict(
            origins=origins, static=config["static_source_frames"], baseline_cache=baseline_check,
            window_length=INFER_LEN, keyframes=KEYFRAMES, overlap=OVERLAP, blend=INTERP_LEN,
            source_shape=frames.shape, fps=fps, full_range=amplitude, decoded_rgb_sha256=array_digest(frames),
            captured_windows=sum(map(len, manifests.values())), torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
            max_allocated_bytes=torch.cuda.max_memory_allocated(),
        ))


if __name__ == "__main__":
    main()
