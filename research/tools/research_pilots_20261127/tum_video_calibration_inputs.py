"""Infer metric depth on the native RGB for the existing TUM video tracks."""

import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from nyu import CHECKPOINT, MANIFEST, REPOSITORY, inference
from pilot_io import FORMAL, ROOT, dev_core, document, run
from tum_camera_inputs import CAMERAS, OUT, PRIOR_ROSTER, SHAPE
from tum_video_inputs import camera_for


SPEC = Path(__file__).with_name("tum_video_calibration_spec.json")
STAGE = "tum-video-calibration-inputs"


def rgb_path(clip, frame):
    return PRIOR_ROSTER.parent / "native_inputs" / clip["sequence"] / frame["rgb_file"]


def images_and_geometry(clip, previous):
    native = []
    for frame in clip["frames"]:
        image = cv2.imread(str(rgb_path(clip, frame)), cv2.IMREAD_COLOR)
        assert image is not None and image.shape[:2] == SHAPE
        native.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    sequence = clip["sequence"]
    camera, maps = camera_for(sequence)
    with np.load(previous, allow_pickle=False) as source:
        replayed = np.stack([cv2.remap(image, *maps, cv2.INTER_LINEAR) for image in native])
        assert np.array_equal(replayed, source["rgb"]) and np.array_equal(camera, source["camera"])
        assert np.array_equal(source["rgb_times"], [row["rgb_time"] for row in clip["frames"]])
    (fx, fy, cx, cy), distortion = CAMERAS[sequence.split("_")[0]]
    native_camera = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    if any(distortion):
        maps = cv2.initUndistortRectifyMap(native_camera, np.array(distortion), None, native_camera,
                                          SHAPE[::-1], cv2.CV_32FC1)
        native = [cv2.remap(image, *maps, cv2.INTER_LINEAR) for image in native]
    sy, sx = np.array(replayed.shape[1:3]) / SHAPE
    scaling = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    np.testing.assert_allclose(scaling @ native_camera, camera, atol=1e-12, rtol=0)
    return native, native_camera, scaling


def main():
    cfg = document(SPEC)[STAGE]
    roster = document(PRIOR_ROSTER)
    rgbd = OUT / f"tum-video-inputs-{cfg['rgbd_attempt']:03d}"
    tracked = OUT / f"tum-video-truth-{cfg['track_attempt']:03d}"
    input_files = [rgbd / f"{clip['clip']}.npz" for clip in roster]
    files = [rgb_path(clip, frame) for clip in roster for frame in clip["frames"]]
    checkpoints = {"checkpoint": CHECKPOINT / "model.safetensors", "checkpoint_config": CHECKPOINT / "config.json"}
    sources = [Path(sys.modules[name].__file__) for name in ("nyu", "tum_camera_inputs", "tum_video_inputs", "measure")]
    sources.extend(REPOSITORY / f"unidepth/models/unidepthv2/{name}.py" for name in ("unidepthv2", "decoder"))
    sources.append(REPOSITORY / "unidepth/utils/camera.py")
    with run(STAGE, Path(__file__), [PRIOR_ROSTER, PRIOR_ROSTER.parent / "run.json", MANIFEST,
                                     rgbd / "run.json", tracked / "run.json",
                                     *input_files, *files, *checkpoints.values()], sources, SPEC) as (folder, cfg):
        plan = document(FORMAL / "FROZEN_PLAN.json")
        rgbd_receipt = document(rgbd / "run.json")
        rgb_receipt = document(PRIOR_ROSTER.parent / "run.json")
        expected_tracks = document(tracked / "run.json")
        bound = document(folder / "run.json")["input_sha256"]
        assert rgbd_receipt["status"] == rgb_receipt["status"] == expected_tracks["status"] == "completed"
        for path, previous in [(p, rgbd_receipt) for p in input_files] + [(p, rgb_receipt) for p in files]:
            key = path.relative_to(ROOT).as_posix()
            assert bound[key] == previous["output_sha256"][key], key
        for name, path in checkpoints.items():
            assert bound[path.relative_to(ROOT).as_posix()] == plan["inputs"][name]["sha256"]
        git = ["git", "-C", str(REPOSITORY)]
        commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
        assert commit == document(MANIFEST)["repository_commit"]
        assert not subprocess.check_output([*git, "status", "--porcelain"], text=True).strip()
        assert len(roster) == cfg["expected_clips"] and len(files) == cfg["expected_frames"]
        os.environ["HF_HUB_OFFLINE"] = "1"
        sys.path.insert(0, str(REPOSITORY))
        import torch
        from unidepth.models import UniDepthV2

        assert torch.cuda.is_available() and cfg["camera_methods"] == ["auto", "known"]
        model = UniDepthV2.from_pretrained(str(CHECKPOINT)).cuda().eval()
        replayed = 0
        checked_rays = 0

        def check_supplied_rays(_decoder, inputs, outputs):
            nonlocal checked_rays
            supplied = inputs[0].get("rays")
            if supplied is not None:
                assert torch.equal(outputs["rays"], supplied.flatten(2).transpose(1, 2))
                checked_rays += 1

        with model.pixel_decoder.register_forward_hook(check_supplied_rays):
            for clip, previous in zip(roster, input_files, strict=True):
                rgb, camera, scale = images_and_geometry(clip, previous)
                auto, known, inferred = [], [], []
                for image in rgb:
                    prediction, estimated = inference(model, image)
                    counterfactual, _ = inference(model, image, camera)
                    auto.append(prediction)
                    known.append(counterfactual)
                    inferred.append(estimated)
                np.savez(folder / f"{clip['clip']}.npz", auto=np.stack(auto), known=np.stack(known),
                         auto_intrinsics=np.stack(inferred), native_intrinsics=camera, native_to_track=scale)
                replayed += len(rgb)
                print(f"{clip['clip']}: {len(rgb)} frames, automatic and known intrinsics", flush=True)
        assert replayed == checked_rays == cfg["expected_frames"]
        dev_core.dump(folder / "result.json", {"clips": len(roster), "frames": replayed,
                      "rgb_small_grid_exact": replayed, "known_k_ray_checks": checked_rays,
                      "model_commit": commit, "depth_resolution": list(SHAPE),
                      "device": torch.cuda.get_device_name(0), "torch": torch.__version__,
                      "wrapping": "Native rectified RGB. Both branches take the same RGB. No reference depth is provided to UniDepthV2."})


if __name__ == "__main__":
    main()
