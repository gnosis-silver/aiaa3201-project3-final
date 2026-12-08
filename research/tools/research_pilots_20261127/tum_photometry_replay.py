"""Replay depth and flow under controlled changes to one TUM RGB frame."""

from collections import defaultdict
import csv
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from pilot_io import ROOT, TOOLS, dev_core, document, fingerprints, run
from protocol import array_digest
from tum_video_models import OUT, model_receipts, model_transform, original_models

sys.path.insert(0, str(TOOLS / "part3_continuation"))
from video_continue import flow_pair


SPEC = Path(__file__).with_name("tum_photometry_spec.json")
STAGE = "tum-photometry-replay"
MODELS = ("DAv2", "VDA")
POINT_FLOW = ("target_x", "target_y", "cycle_error_px", "photo_error_gray", "inside")
EDIT_FLOW = ("target_x", "target_y", "cycle_error_px", "photo_error_gray", "inside", "photo_on_original_gray")


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def select_pairs(rows, cfg):
    earliest = {}
    for row in rows:
        lag = int(row["lag"])
        if row["status"] != "scored" or lag not in cfg["lags"]:
            continue
        key = row["clip"], lag
        if key not in earliest or int(row["first"]) < int(earliest[key]["first"]):
            earliest[key] = row
    subtables = defaultdict(list)
    plan = []
    for (clip, lag), row in sorted(earliest.items()):
        first, last = int(row["first"]), int(row["last"])
        arm = {str(cfg["primary_size"]): list(cfg["conditions"])}
        pair = dict(clip=clip, sequence=row["sequence"], kind=row["kind"], lag=lag, first=first, last=last,
                    seconds=float(row["time_s"]), points=int(row["checked_points"]), conditions_by_size=arm)
        assert last - first == lag
        plan.append(pair)
        if lag == cfg["sensitivity_lag"]:
            subtables[pair["sequence"], pair["kind"]].append(pair)
    for part in subtables.values():
        first = min(part, key=lambda row: (row["first"], row["clip"]))
        first["conditions_by_size"][str(cfg["sensitivity_size"])] = cfg["sensitivity_conditions"]
    return plan


def pair_key(pair):
    return f"{pair['clip']}__{pair['first']}-{pair['last']}"


def edit_frame(rgb, cfg):
    gain = cfg["gain"]
    if "left_gain" in cfg:
        gain = np.linspace(cfg["left_gain"], gain, rgb.shape[1])[None, :, None]
    unbounded = rgb.astype(np.float64) * gain + 255 * cfg["offset"]
    clipped = ((unbounded > 255) | (unbounded < 0)).any(axis=2)
    return np.clip(np.rint(unbounded), 0, 255).astype(np.uint8), clipped


def flow_samples(start, end, xy, clean_end):
    """Expose the same masks as flow_pair, plus a fixed-candidate photometry intervention."""
    h, w = start.shape
    y, x = np.indices((h, w), dtype=np.float32)
    parameters = (.5, 4, 21, 3, 7, 1.5, 0)
    goes = cv2.calcOpticalFlowFarneback(start, end, None, *parameters)
    back = cv2.calcOpticalFlowFarneback(end, start, None, *parameters)
    mx, my = x + goes[..., 0], y + goes[..., 1]

    def warp(image):
        return cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)

    cycle = np.linalg.norm(goes + warp(back), axis=-1)
    photo = abs(start.astype(np.float32) - warp(end).astype(np.float32))
    photo_clean = abs(start.astype(np.float32) - warp(clean_end).astype(np.float32))
    inside = (mx >= 1) & (mx < w - 2) & (my >= 1) & (my < h - 2)
    x, y = xy.T
    return np.column_stack([a[y, x] for a in (mx, my, cycle, photo, inside, photo_clean)])


def allowed(points):
    return (points[:, 4] > 0) & (points[:, 2] < 1.5) & (points[:, 3] < 20.)


def transform_frame(rgb, transform):
    return transform({"image": rgb.astype(np.float32) / 255.})["image"]


def infer_window(vda, source, indices, shape):
    import torch
    from torch.nn.functional import interpolate

    with torch.autocast(device_type="cuda", dtype=torch.float16):
        raw = vda.forward(source.unsqueeze(0))
    assert raw.shape[:2] == (1, len(source))
    result = interpolate(raw[0, indices, None].float(), size=shape, mode="bilinear", align_corners=True)[:, 0].cpu().numpy()
    assert result.shape == (len(indices), *shape) and np.isfinite(result).all()
    return result


def sample_replays(rgb, clip_plan, tracks, saved, da, vda, transforms, cfg, prefix):
    import torch

    ledger, tracks_by_case, depth_by_case = [], {}, {}
    shape = rgb.shape[1:3]
    gray = [cv2.cvtColor(a, cv2.COLOR_RGB2GRAY) for a in rgb]
    changes = {}
    for pair in clip_plan:
        first, last = pair["first"], pair["last"]
        tag = pair_key(pair)
        track = tracks[tag]
        assert track.shape == (pair["points"], 12)
        xy = track[:, :2].astype(int)
        baseline = flow_samples(gray[first], gray[last], xy, gray[last])
        x, y = xy.T
        mx, my, kept, _ = flow_pair(gray[last], gray[first])
        np.testing.assert_array_equal(baseline[:, :2], np.column_stack((mx[y, x], my[y, x])))
        np.testing.assert_array_equal(baseline[:, :2], track[:, 8:10])
        np.testing.assert_array_equal(allowed(baseline), kept[y, x])
        np.testing.assert_array_equal(allowed(baseline), track[:, 10].astype(bool))
        np.testing.assert_allclose(np.linalg.norm(baseline[:, :2] - track[:, 2:4], axis=1), track[:, 11], atol=1e-12, rtol=0.)
        tracks_by_case[tag + "/original"] = baseline[:, :5]
        for condition, recipe in cfg["conditions"].items():
            changed, clipped = edit_frame(rgb[last], recipe)
            changed_gray = cv2.cvtColor(changed, cv2.COLOR_RGB2GRAY)
            tracks_by_case[tag + "/" + condition] = flow_samples(gray[first], changed_gray, xy, gray[last])
            changes[tag, condition] = changed
            ledger.append(dict(pair=tag, model="input", size=0, condition=condition, elapsed_s=None,
                               compared_pixels=None, maximum_replay_difference=None, edited_rgb_sha256=array_digest(changed),
                               clipped_pixel_share=float(clipped.mean()), gray_mae=float(abs(changed_gray.astype(float) - gray[last]).mean())))

    for size, transform in transforms.items():
        matches = [p for p in clip_plan if str(size) in p["conditions_by_size"]]
        if not matches:
            continue
        assert all(prefix <= p["first"] < p["last"] < len(rgb) for p in matches)
        source = torch.from_numpy(np.stack([transform_frame(im, transform) for im in rgb])).cuda()
        slots = sorted({p[field] for p in matches for field in ("first", "last")})
        start = perf_counter()
        mono = np.stack([da.infer_image(np.ascontiguousarray(rgb[i, :, :, ::-1]), input_size=size) for i in slots])
        video = infer_window(vda, source, slots, shape)
        for model, guess in zip(MODELS, (mono, video), strict=True):
            maximum = float(np.max(abs(guess - saved[f"{size}_{model}"][slots])))
            assert maximum <= 1e-6, (size, model, matches[0]["clip"], maximum)
            ledger.append(dict(pair=matches[0]["clip"], model=model, size=size, condition="original", elapsed_s=perf_counter() - start,
                               compared_pixels=int(guess.size), maximum_replay_difference=maximum, edited_rgb_sha256=None,
                               clipped_pixel_share=None, gray_mae=None))
        del mono, video
        for pair in matches:
            tag = pair_key(pair)
            i, j = pair["first"], pair["last"]
            saved_frame = source[j].clone()
            for condition in pair["conditions_by_size"][str(size)]:
                start = perf_counter()
                changed = changes[tag, condition]
                da_last = da.infer_image(np.ascontiguousarray(changed[..., ::-1]), input_size=size)
                source[j] = torch.from_numpy(transform_frame(changed, transform)).to(source.device)
                vid_ends = infer_window(vda, source, [i, j], shape)
                assert da_last.shape == shape and np.isfinite(da_last).all()
                depth_by_case[f"{tag}/{size}/{condition}"] = np.concatenate((da_last[None], vid_ends))
                ledger.append(dict(pair=tag, model="both", size=size, condition=condition, elapsed_s=perf_counter() - start,
                                   compared_pixels=None, maximum_replay_difference=None, edited_rgb_sha256=array_digest(changed),
                                   clipped_pixel_share=None, gray_mae=None))
            source[j] = saved_frame
    return ledger, tracks_by_case, depth_by_case


def sources_for(cfg):
    truth = OUT / f"tum-video-truth-{cfg['truth_attempt']:03d}"
    old_spec = document(truth / "source_snapshot/tum_video_spec.json")["tum-video-truth"]
    return (truth, OUT / f"tum-video-inputs-{old_spec['input_attempt']:03d}",
            OUT / f"tum-video-models-{old_spec['model_attempt']:03d}", old_spec)


def main():
    cfg = document(SPEC)[STAGE]
    truth, images, models, old_spec = sources_for(cfg)
    roster = document(images / "roster.json")
    plan = select_pairs(csv_rows(truth / "pair-support.csv"), cfg)
    by_clip = defaultdict(list)
    for pair in plan:
        by_clip[pair["clip"]].append(pair)
    assert set(by_clip) == {r["clip"] for r in roster} and all(len(v) == len(cfg["lags"]) for v in by_clip.values())
    assert len({(r["sequence"], r["kind"]) for r in plan if str(cfg["sensitivity_size"]) in r["conditions_by_size"]}) == 8
    metadata = document(models / "result.json")
    owners, model_hashes = model_receipts(fingerprints)
    assert owners == metadata["models"] and metadata["clip_frames"] == 32
    image_hashes = {entry["clip"]: entry["rgb_sha256"] for entry in metadata["clips"]}
    attached = {
        truth: [truth / name for name in ("pair-support.csv", "tracks.npz", "calibration.csv", "model-pairs.csv")],
        images: [images / "roster.json", *(images / f"{clip}.npz" for clip in by_clip)],
        models: [models / "result.json", *(models / f"{clip}.npz" for clip in by_clip)],
    }
    refs = [ROOT / p for p in model_hashes]
    for path, files in attached.items():
        refs.extend([path / "run.json", *files])
    refs.append(truth / "source_snapshot/tum_video_spec.json")
    deps = [Path(sys.modules[n].__file__) for n in ("models", "tum_video_models", "tum_video_inputs", "vda_windows", "protocol", "video_continue")]
    cv2.setNumThreads(2)
    with run(STAGE, Path(__file__), refs, deps, SPEC) as (folder, cfg):
        import torch

        bound = document(folder / "run.json")["input_sha256"]
        assert all(bound[k] == v for k, v in model_hashes.items())
        for path, files in attached.items():
            r = document(path / "run.json")
            assert r["status"] == "completed"
            assert all(bound[key] == r["output_sha256"][key] for key in (p.relative_to(ROOT).as_posix() for p in files))
        dev_core.dump(folder / "plan.json", plan)
        da, vda, transform_280 = original_models()
        transforms = {280: transform_280, 518: model_transform(518)}
        assert set(transforms) == {cfg["primary_size"], cfg["sensitivity_size"]}
        logs, flows, maps = [], {}, 0
        with torch.inference_mode(), np.load(truth / "tracks.npz", allow_pickle=False) as tracks:
            for clip, clip_plan in by_clip.items():
                with np.load(images / f"{clip}.npz", allow_pickle=False) as raw, np.load(models / f"{clip}.npz", allow_pickle=False) as former:
                    rgb = raw["rgb"]
                    assert len(rgb) == 32 and array_digest(rgb) == image_hashes[clip]
                    saved = {key: former[key] for key in former.files}
                    evidence, pair_flows, depth = sample_replays(rgb, clip_plan, tracks, saved, da, vda, transforms, cfg, old_spec["prefix_frames"])
                np.savez_compressed(folder / f"{clip}.npz", **depth)
                maps += len(depth)
                flows.update(pair_flows)
                logs.extend(evidence)
                print(f"{clip}: {len(depth)} edited depth replays", flush=True)
        np.savez_compressed(folder / "flow-samples.npz", **flows)
        dev_core.csvout(folder / "replays.csv", logs)
        dev_core.dump(folder / "result.json", dict(scope=cfg["protocol"], pairs=len(plan), point_pairs=sum(p["points"] for p in plan),
                      clips=len(by_clip), recordings=len({p["sequence"] for p in plan}), flow_condition_arrays=len(flows),
                      depth_condition_arrays=maps, saved_depth_order=["DAv2_last", "VDA_first", "VDA_last"],
                      original_flow_columns=POINT_FLOW, edited_flow_columns=EDIT_FLOW,
                      models=owners, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__)))


if __name__ == "__main__":
    main()
