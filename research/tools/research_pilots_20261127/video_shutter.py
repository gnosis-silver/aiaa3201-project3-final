"""Reuse the matched-cue shutter renderer and save full pinned VDA predictions."""

from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from protocol import SEED, array_digest
from vda_windows import BASELINE, CHECKPOINT, MODEL_SOURCES, REPO, model_transform
from video_experiment import FRAMES, HEIGHT, TARGET, WIDTH, render_pair, texture


FUSION_SPEC = Path(__file__).with_name("video_fusion_spec.json")
CUE = ROOT / "outputs/part3/research-20261118/video-cue-001"


def shutter_geometry(case, left_near, speed, depths, probe_y, radius):
    # Recompute the documented camera and shutter from the existing RGB render.
    t = np.arange(FRAMES)
    travel = speed * (.19 + .027 * (case % 4)) * np.sin((t - TARGET) * np.pi / 24)
    down = 92 - np.rint(40 * np.minimum(1, abs(t - TARGET) / 8)).astype(int)
    down += np.rint(-132 * travel / 1.06 * .12).astype(int)
    side_x = np.array([69, 163])
    shifts = np.rint(-132 * travel[:, None] / depths[None]).astype(int)
    centers = side_x[None] + shifts
    assert (depths[0] < depths[1]) == left_near and (centers - radius >= 19).all()
    assert (centers + radius < WIDTH - 19).all() and min(probe_y) - radius >= 42
    assert max(probe_y) + radius < 142
    assert down[:6].max() <= min(probe_y) - radius and down[-6:].max() <= min(probe_y) - radius
    assert down[TARGET] > max(probe_y) + radius
    new = np.zeros((FRAMES, HEIGHT, WIDTH), bool)
    for i in np.flatnonzero(down[1:] < down[:-1]) + 1:
        for x in centers[i]:
            # The strip lies comfortably inside this board in both views.
            new[i, down[i]:down[i - 1], x - 14:x + 15] = True
    assert new.any()
    return dict(board_center_x=centers, board_z_m=depths, shutter_edge_y=down,
                newly_visible_board=new, probe_y=np.asarray(probe_y), patch_radius=np.asarray(radius))


def verify_labels(rgb, case, labels):
    shutter = texture(SEED + 88 + case, (99, 106, 116))
    for t, (down, centers) in enumerate(zip(labels["shutter_edge_y"], labels["board_center_x"], strict=True)):
        assert np.array_equal(rgb[t, :down, 19:-19], shutter[:down, 19:-19])
        for x in centers:
            # Both scored tracks are inside solid, non-marker portions of the board.
            if down + 1 < 85:
                assert not np.array_equal(rgb[t, down:85, x - 2:x + 3], shutter[down:85, x - 2:x + 3])


def main():
    settings = document(FUSION_SPEC)["video-shutter"]
    names = [(i, near, f"{i:02d}-{'L' if near else 'R'}") for i in settings["layouts"] for near in (True, False)]
    original = {name: CUE / f"case_{name}_target.npz" for _, _, name in names}
    paths = [CHECKPOINT, BASELINE / "run.json", CUE / "result.json", *original.values()]
    sources = [Path(sys.modules[m].__file__) for m in ("video_experiment", "vda_windows", "protocol")]
    with run("video-shutter", Path(__file__), paths, (*sources, *MODEL_SOURCES), FUSION_SPEC) as (folder, cfg):
        model_receipt = document(BASELINE / "run.json")
        assert dev_core.legacy.sha(CHECKPOINT) == model_receipt["checkpoint_sha256"]
        git = ["git", "-C", str(REPO)]
        assert subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() == model_receipt["repository_commit"]
        assert not subprocess.check_output([*git, "status", "--porcelain"], text=True).strip()
        sys.path.insert(0, str(REPO))
        import torch
        from torch.nn.functional import interpolate
        from video_depth_anything.video_depth import INFER_LEN, VideoDepthAnything

        assert FRAMES == INFER_LEN and torch.cuda.is_available()
        torch.set_num_threads(2)
        model = VideoDepthAnything(encoder="vits", features=64, out_channels=[48, 96, 192, 384], metric=False)
        model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True), strict=True)
        model.cuda().eval()
        transform = model_transform(cfg["input_size"])

        outputs, clips = {}, []
        with torch.inference_mode():
            for case, left_near, name in names:
                rendered, label, z = render_pair(case, left_near, cfg["speed"])
                rgb = rendered["valid"]
                assert rgb.shape == (FRAMES, HEIGHT, WIDTH, 3)
                with np.load(original[name], allow_pickle=False) as prior:
                    assert np.array_equal(rgb[TARGET], prior["rgb"])
                    assert np.array_equal(z, prior["reference_depths_m"])
                labels = shutter_geometry(case, left_near, cfg["speed"], np.asarray(z), cfg["probe_y"], cfg["patch_radius"])
                verify_labels(rgb, case, labels)
                window = np.stack([transform({"image": img.astype(np.float32) / 255.})["image"] for img in rgb])
                tensor = torch.from_numpy(window).unsqueeze(0).cuda()
                with torch.autocast(device_type="cuda"):
                    estimates = model.forward(tensor)
                depth = interpolate(estimates[0, :, None].float(), size=(HEIGHT, WIDTH), mode="bilinear", align_corners=True)
                prediction = depth[:, 0].cpu().numpy()
                assert prediction.shape == rgb.shape[:-1] and np.isfinite(prediction).all()
                outputs.update({f"{name}_{field}": value for field, value in dict(rgb=rgb, raw=prediction, **labels).items()})
                clips.append(dict(clip=name, layout=case, near_side=label, model_input=list(tensor.shape),
                                  rgb_digest=array_digest(rgb), raw_digest=array_digest(prediction), target_matches_archive=True))
                print(f"Shutter {name}: full window saved", flush=True)
                del tensor, estimates, depth

        np.savez_compressed(folder / "shutter-predictions.npz", **outputs)
        dev_core.dump(folder / "result.json", dict(clips=clips, input_size=cfg["input_size"], weights=model_receipt["checkpoint_sha256"],
                                                   precision="CUDA FP16 autocast", geometry="Analytic shutter and board visibility."))


if __name__ == "__main__":
    main()
