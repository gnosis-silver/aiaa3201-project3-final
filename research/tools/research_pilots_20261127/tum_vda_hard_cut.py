"""Replay VDA Small with the same target RGB under different scene histories."""

from pathlib import Path
import subprocess
import sys

import numpy as np

from pilot_io import ROOT, dev_core, document, run
from protocol import array_digest
from vda_windows import CHECKPOINT, MODEL_SOURCES, PILOTS, REPO, model_transform, window_ids


SPEC = Path(__file__).with_name("tum_vda_hard_cut_spec.json")
MANIFEST = ROOT / "outputs/part2/manifests/part2b_run_manifest.json"


def load_vda():
    import torch

    torch.set_num_threads(2)
    sys.path.insert(0, str(REPO))
    from video_depth_anything.video_depth import VideoDepthAnything

    model = VideoDepthAnything(encoder="vits", features=64, out_channels=[48, 96, 192, 384], metric=False)
    model.load_state_dict(torch.load(CHECKPOINT, map_location="cpu", weights_only=True), strict=True)
    return model.cuda().eval()


def window_prediction(model, tensor, ids, output_hw):
    import torch
    from torch.nn.functional import interpolate

    indices = torch.as_tensor(ids, device=tensor.device)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        depth = model(tensor.index_select(0, indices).unsqueeze(0))
    depth = interpolate(depth[0, :, None].float(), size=output_hw, mode="bilinear", align_corners=True)
    prediction = depth[:, 0].cpu().numpy()
    assert prediction.shape == (len(ids), *output_hw) and np.isfinite(prediction).all()
    return prediction


def splice(first, second, keyframes, blend_frames):
    """Use the pinned upstream primitives for its first overlap and new output."""
    from utils.util import compute_scale_and_shift, get_interpolate_frames

    anchors = len(keyframes) - blend_frames
    reference = np.concatenate(first[keyframes[:anchors]])
    scale, shift = compute_scale_and_shift(np.concatenate(second[:anchors]), reference,
                                          np.ones_like(reference, dtype=bool))
    assert np.isfinite([scale, shift]).all()
    unclipped = second * scale + shift
    aligned = np.maximum(unclipped, 0)
    overlap = aligned[anchors:len(keyframes)]
    blended = np.stack(get_interpolate_frames(first[-blend_frames:], overlap))
    return float(scale), float(shift), aligned, blended, unclipped < 0


def make_crossing(model, donor_rgb, target_rgb, tensor, first, cut, size, keyframes, blend_frames,
                  target_tensor, check=False):
    import torch

    length = len(target_rgb)
    frame_count = cut + length
    schedule = window_ids(0, frame_count, 32, keyframes)[:2]
    inputs = torch.cat((tensor[:cut], target_tensor))
    shape = target_rgb.shape[1:3]
    if cut < 32:
        first = window_prediction(model, inputs, schedule[0], shape)
    second = window_prediction(model, inputs, schedule[1], shape)
    assert np.array_equal(schedule[1, 2:10], np.arange(24, 32))
    assert np.array_equal(schedule[1, 10:10 + frame_count - 32], np.arange(32, frame_count))
    scale, shift, aligned, blended, clipped = splice(first, second, keyframes, blend_frames)
    new = slice(cut - 22, cut - 22 + length)
    first_new = first[cut:]
    direct = aligned[new]
    blended_output = np.concatenate((blended[cut - 24:], direct[len(first_new):]))
    archive_check = None
    if check:
        # Through global frame 43 upstream has finalized the first overlap.
        official, _ = model.infer_video_depth(np.concatenate((donor_rgb[:cut], target_rgb)), 30,
                                               input_size=size, device="cuda")
        reconstructed = np.concatenate((first[:24], blended, aligned[10:]))
        archive_check = float(np.max(np.abs(reconstructed[:44] - official[:44])))
        assert archive_check < 1e-6, archive_check
    return dict(raw=second[new], aligned=direct, blended=blended_output, first=first_new,
                previous=first[24:cut], previous_blended=blended[:cut - 24],
                ids=schedule.tolist(), scale=scale, shift=shift,
                clipped_by_age=clipped[new].mean(axis=(1, 2)).tolist(), upstream_max_difference=archive_check)


def grid(shape, step):
    height, width = shape
    y, x = np.mgrid[step // 2:height:step, step // 2:width:step]
    fit = (x // step + y // step) % 2 == 0
    return y.ravel(), x.ravel(), fit.ravel()


def measure_pose(clip, at):
    orientations = clip["camera_to_world"]
    steps = orientations[at - 1].T @ orientations[at]
    degrees = np.degrees(np.arccos(np.clip((np.trace(steps) - 1) / 2, -1, 1)))
    return dict(turn_deg=float(degrees), translation_m=float(np.linalg.norm(np.diff(
        clip["position"][at - 1:at + 1], axis=0))))


def main():
    import torch

    cfg = document(SPEC)["tum-vda-hard-cut"]
    prepared = PILOTS / f"tum-video-inputs-{cfg['input_attempt']:03d}"
    receipt = document(prepared / "run.json")
    assert receipt["status"] == "completed"
    roster = document(prepared / "roster.json")
    clip_paths = {row["clip"]: prepared / f"{row['clip']}.npz" for row in roster}
    recording_first = {}
    for row in roster:
        recording_first.setdefault(row["sequence"], row["clip"])
    sequences = sorted(recording_first)
    model_record = document(MANIFEST)
    upstream = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    assert upstream == model_record["repository_commit"]
    assert not subprocess.check_output(["git", "-C", str(REPO), "diff", "HEAD", "--name-only"], text=True).strip()
    extra_sources = (*MODEL_SOURCES, Path(sys.modules["vda_windows"].__file__), Path(sys.modules["protocol"].__file__))
    inputs = [prepared / "run.json", prepared / "roster.json", *clip_paths.values(), MANIFEST, CHECKPOINT]
    with run("tum-vda-hard-cut", Path(__file__), inputs, extra_sources, SPEC) as (folder, cfg):
        bound = document(folder / "run.json")["input_sha256"]
        assert bound[CHECKPOINT.relative_to(ROOT).as_posix()] == model_record["checkpoint_sha256"]
        assert all(bound[path.relative_to(ROOT).as_posix()] == receipt["output_sha256"][path.relative_to(ROOT).as_posix()]
                   for path in [prepared / "roster.json", *clip_paths.values()])
        p = cfg["prefix_frames"]
        vda = load_vda()
        from video_depth_anything.video_depth import INFER_LEN, INTERP_LEN, KEYFRAMES, OVERLAP

        assert (INFER_LEN, INTERP_LEN, OVERLAP, p) == (32, 8, 10, 10)
        metadata, samples = [], {}
        turns = {}
        torch.cuda.reset_peak_memory_stats()
        for size in cfg["input_sizes"]:
            transform = model_transform(size)
            first_predictions = {}
            selected = roster if size == 280 else [row for row in roster if row["clip"] in recording_first.values()]
            for row in selected:
                name, seq = row["clip"], row["sequence"]
                with np.load(clip_paths[name], allow_pickle=False) as source:
                    rgb = source["rgb"]
                    sensor = source["sensor"]
                    turns[name] = measure_pose(source, p)
                shape = rgb.shape[1:3]
                assert rgb.shape == (32, *shape, 3) and sensor.shape == rgb.shape[:-1]
                target = rgb[p:]
                y, x, fit = grid(shape, cfg["grid_step_px"])
                samples.update(grid_y=y, grid_x=x, fit=fit)
                case = f"{size}_{name}"
                samples[f"{case}/reference"] = sensor[p:, y, x]

                def cache_transform(frames):
                    return torch.from_numpy(np.stack([
                        transform({"image": frame.astype(np.float32) / 255.})["image"] for frame in frames
                    ])).cuda()

                tensor = cache_transform(rgb)
                consecutive = np.arange(32)
                repeat = np.maximum(consecutive, p)
                fresh = np.minimum(consecutive + p, 31)
                predictions = {}
                with torch.inference_mode():
                    full = first_predictions.get(name)
                    if full is None:
                        full = window_prediction(vda, tensor, consecutive, shape)
                        if name in recording_first.values():
                            first_predictions[name] = full
                    predictions["continuous"] = full[p:, y, x]
                    predictions["repeat_first"] = window_prediction(vda, tensor, repeat, shape)[p:, y, x]
                    predictions["fresh_start"] = window_prediction(vda, tensor, fresh, shape)[:len(target), y, x]

                    position = sequences.index(seq)
                    donor_names = [recording_first[sequences[(position + i) % len(sequences)]]
                                   for i in range(1, 3 if size == 280 else 2)]
                    crosses = []
                    for arm_index, donor in enumerate(donor_names, start=1):
                        with np.load(clip_paths[donor], allow_pickle=False) as source:
                            donor_rgb, donor_ref = source["rgb"], source["sensor"]
                        donor_tensor = cache_transform(donor_rgb)
                        if donor not in first_predictions:
                            first_predictions[donor] = window_prediction(vda, donor_tensor, consecutive, shape)
                        cross = make_crossing(vda, donor_rgb, target, donor_tensor, first_predictions[donor],
                                              32, size, KEYFRAMES, INTERP_LEN, tensor[p:],
                                              check=not metadata and arm_index == 1)
                        predictions[f"cross_{arm_index}"] = cross["raw"][:, y, x]
                        predictions[f"cross_{arm_index}_aligned"] = cross["aligned"][:, y, x]
                        crosses.append(dict(donor=donor, cut_frame=32, **{
                            key: cross[key] for key in ("ids", "scale", "shift", "clipped_by_age",
                                                        "upstream_max_difference")
                        }))
                        if arm_index == 1:
                            samples[f"{case}/donor_reference"] = donor_ref[16:32, y, x]
                            samples[f"{case}/previous"] = first_predictions[donor][16:32, y, x]
                            samples[f"{case}/previous_blended"] = cross["previous_blended"][:, y, x]
                            if size == 280:
                                cut = cfg["overlap_cut_frame"]
                                overlap = make_crossing(vda, donor_rgb, target, donor_tensor, None, cut,
                                                        size, KEYFRAMES, INTERP_LEN, tensor[p:])
                                predictions["overlap_new"] = overlap["aligned"][:, y, x]
                                predictions["overlap_blend"] = overlap["blended"][:, y, x]
                                samples[f"{case}/overlap_first"] = overlap["first"][:, y, x]
                                crosses.append(dict(donor=donor, cut_frame=cut, **{
                                    key: overlap[key] for key in ("ids", "scale", "shift", "clipped_by_age")
                                }))
                for arm, values in predictions.items():
                    samples[f"{case}/{arm}"] = values
                assert len(target) == 22 and all(a.shape == (22, len(x)) for a in predictions.values())
                metadata.append(dict(case=case, clip=name, sequence=seq, size=size, arms=list(predictions),
                                     target_rgb_sha256=array_digest(target),
                                     continuous_ids=consecutive.tolist(), repeat_ids=repeat.tolist(),
                                     fresh_ids=fresh.tolist(), crosses=crosses, **turns[name]))
                print(f"{case}: {len(predictions)} matched target predictions", flush=True)
        np.savez_compressed(folder / "samples.npz", **samples)
        dev_core.dump(folder / "cases.json", metadata)
        dev_core.dump(folder / "result.json", dict(
            input_replay=cfg["input_attempt"], inputs=list(cfg["input_sizes"]), upstream_commit=upstream,
            model_sha256=model_record["checkpoint_sha256"], target_frames=22, cases=len(metadata),
            grid_hw=list(shape), sample_stride_px=cfg["grid_step_px"],
            official_check_max_difference=metadata[0]["crosses"][0]["upstream_max_difference"],
            fastest_turn_clip_by_recording={
                seq: max((r["clip"] for r in roster if r["sequence"] == seq), key=lambda name: turns[name]["turn_deg"])
                for seq in sequences},
            torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
            max_allocated_bytes=torch.cuda.max_memory_allocated(),
        ))


if __name__ == "__main__":
    main()
