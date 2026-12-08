"""Test frame-wise Depth Pro as a continuous donor on the fixed thin-structure sequences."""

from collections import defaultdict
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from pilot_io import ROOT, dev_core, document, fingerprints, run
from protocol import array_digest
from nyu_model_complement import MODEL
from video_thin import profile
from video_thin_recovery import render_hard
from video_thin_scene import geometry, profile_coordinates
from video_thin_scores import read_profile


STAGE = "video-depth-pro-continuous"
SPEC = Path(__file__).with_name("video_depth_pro_continuous_spec.json")
BASE_RUN = ROOT / "outputs/part3/research-pilots-20261127/video-thin-recovery-002"
METHODS = ("depth_pro", "ordered", "repeat", "dav2")
PROFILE_METHODS = {"ordered": "ordered", "repeat": "repeat", "dav2": "dav2"}


def predict_inverse(rgb, processor, model):
    import torch

    inputs = processor(images=np.ascontiguousarray(rgb), return_tensors="pt")
    with torch.inference_mode():
        raw = model(inputs.pixel_values.cuda().half())
        prediction = processor.post_process_depth_estimation(raw, target_sizes=[rgb.shape[:2]])[0]
        inverse = 1.0 / prediction["predicted_depth"].float().cpu().numpy()
    assert inverse.shape == rgb.shape[:2] and np.isfinite(inverse).all() and (inverse > 0).all()
    return inverse


def score_depth_frames(images, layout, arm, scene, cfg, processor, model):
    y, positions, offsets = profile_coordinates(scene, cfg)
    rows, timings, saved = [], [], {}
    primary = f"joint_{int(round(cfg['primary_threshold'] * 100)):02d}"
    for frame, rgb in enumerate(images):
        import torch

        torch.cuda.synchronize()
        start = perf_counter()
        inverse = predict_inverse(rgb, processor, model)
        torch.cuda.synchronize()
        elapsed_ms = (perf_counter() - start) * 1000
        values, scale = profile(inverse, positions[frame], y, cfg["scale_quantiles"])
        saved[f"{layout}__{arm}__{frame}__depth"] = values
        saved[f"{layout}__{arm}__{frame}__scale"] = np.asarray(scale, dtype=np.float32)
        timings.append(dict(layout=layout, arm=arm, frame=frame, inference_ms=elapsed_ms,
                            input_height=int(rgb.shape[0]), input_width=int(rgb.shape[1])))
        for strip, (kind, width) in enumerate(zip(scene["labels"], scene["strip_width_px"], strict=True)):
            scores = read_profile(values[strip], scale, offsets[frame, strip], width, cfg)
            rows.append(dict(layout=layout, arm=arm, frame=frame, strip=strip, kind=kind,
                             width_px=width, method="depth_pro", **scores,
                             detected=int(scores[primary])))
    return rows, timings, saved


def control_scores(layout, arm, frame, strip, kind, width, offsets, profiles, cfg):
    rows = []
    for method, profile_method in PROFILE_METHODS.items():
        prefix = f"{layout}__{arm}__{cfg['input_size']}__{profile_method}__{frame}__"
        values = profiles[prefix + "depth"]
        scale = float(profiles[prefix + "scale"])
        scores = read_profile(values[strip], scale, offsets[frame, strip], width, cfg)
        rows.append(dict(layout=layout, arm=arm, frame=frame, strip=strip, kind=kind,
                         width_px=width, method=method, **scores,
                         detected=int(scores[f"joint_{int(round(cfg['primary_threshold'] * 100)):02d}"])))
    return rows


def matched_comparisons(depth_rows, profiles, cases, cfg):
    depth_index = {(row["layout"], row["arm"], row["frame"], row["strip"]): row for row in depth_rows}
    rows = []
    for scene in cases:
        layout = scene["layout"]
        y, positions, offsets = profile_coordinates(scene, cfg)
        for arm, frames, strips in (("thin", cfg["simple_targets"], range(4)),
                                    ("reveal", cfg["occlusion_targets"], (scene["switch"],))):
            for frame in frames:
                for strip in strips:
                    donor = depth_index[layout, arm, frame, strip]
                    rows.append(donor)
                    rows.extend(control_scores(layout, arm, frame, strip, scene["labels"][strip],
                                               scene["strip_width_px"][strip], offsets, profiles, cfg))
    return rows


def first_two_frame_recovery(rows, first_visible=18):
    values = {int(row["frame"]): int(row["detected"]) for row in rows}
    for frame in range(first_visible, 31):
        if values.get(frame, 0) and values.get(frame + 1, 0):
            return frame - first_visible
    return None


def summarize(all_rows, matched_rows, cfg):
    primary = f"joint_{int(round(cfg['primary_threshold'] * 100)):02d}"
    frame_counts = {}
    for arm in cfg["arms"]:
        for kind in ("rod", "paint"):
            selected = [row for row in all_rows if row["arm"] == arm and row["kind"] == kind]
            frame_counts[f"{arm}_{kind}"] = dict(
                frames=len({(row["layout"], row["frame"]) for row in selected}),
                target_strip_observations=len(selected),
                depth_pro_detections=sum(row[primary] for row in selected),
                layouts=len({row["layout"] for row in selected}))

    groups = defaultdict(list)
    by_case = defaultdict(dict)
    case_kinds = {}
    for row in matched_rows:
        key = (row["arm"], row["kind"], row["method"])
        groups[key].append(row)
        case_key = (row["layout"], row["arm"], row["frame"], row["strip"])
        case_kinds[case_key] = row["kind"]
        by_case[case_key][row["method"]] = int(row["detected"])
    matched_counts = []
    for (arm, kind, method), members in sorted(groups.items()):
        matched_counts.append(dict(arm=arm, kind=kind, method=method, targets=len(members),
                                   detections=sum(row["detected"] for row in members),
                                   rate=float(np.mean([row["detected"] for row in members]))))
    rescue = []
    for arm in cfg["arms"]:
        for kind in ("rod", "paint"):
            items = [values for case_key, values in by_case.items()
                     if case_key[1] == arm and case_kinds[case_key] == kind and "depth_pro" in values]
            if not items:
                continue
            control_names = ("ordered", "repeat", "dav2")
            rescue.append(dict(
                arm=arm, kind=kind, targets=len(items),
                depth_pro_recovers_from_all_control_misses=sum(
                    bool(x["depth_pro"]) and not any(x[m] for m in control_names) for x in items),
                depth_pro_loses_all_control_hits=sum(
                    not bool(x["depth_pro"]) and all(x[m] for m in control_names) for x in items)))

    reveal = []
    for scene in (item for item in cfg["_cases"] if item["labels"][item["switch"]] == "rod"):
        layout, strip = scene["layout"], scene["switch"]
        for method in METHODS:
            sequence = [row for row in all_rows if row["layout"] == layout and row["arm"] == "reveal"
                        and row["strip"] == strip and row["method"] == method]
            if not sequence and method != "depth_pro":
                sequence = [row for row in matched_rows if row["layout"] == layout and row["arm"] == "reveal"
                            and row["strip"] == strip and row["method"] == method]
            reveal.append(dict(layout=layout, method=method,
                               two_frame_delay=first_two_frame_recovery(sequence),
                               detections_after_reveal=sum(int(row["detected"]) for row in sequence
                                                           if int(row["frame"]) >= 18),
                               covered_false_detections=sum(int(row["detected"]) for row in sequence
                                                            if 12 <= int(row["frame"]) <= 17)))
    return dict(primary_metric=primary, all_frame_depth_pro=frame_counts, matched_anchor_counts=matched_counts,
                matched_anchor_rescue_and_loss=rescue, reveal_recovery=reveal,
                scope="Depth Pro was run frame by frame on all 32 frames of both synthetic arms for all 12 layouts. VDA and DAv2 comparisons use the previously fixed common anchor frames and strip measurements.",
                interpretation=cfg["interpretation"])


def main():
    import torch
    import transformers
    from transformers import DepthProForDepthEstimation, DepthProImageProcessor

    cfg = document(SPEC)[STAGE]
    video_cfg = document(Path(__file__).with_name("video_thin_recovery_spec.json"))["video-thin-recovery"]
    cfg.update(video_cfg)
    assert cfg["frames_per_layout"] == cfg["frames"] == 32
    base_receipt = document(BASE_RUN / "run.json")
    assert base_receipt["status"] == "completed" and base_receipt["stage"] == "video-thin-recovery"
    baseline_outputs = (BASE_RUN / "profiles.npz", BASE_RUN / "cases.json", BASE_RUN / "result.json")
    for path in baseline_outputs:
        key = path.relative_to(ROOT).as_posix()
        assert base_receipt["output_sha256"][key] == dev_core.legacy.sha(path), path
    inputs = [*baseline_outputs, BASE_RUN / "run.json",
              *(MODEL / name for name in ("config.json", "preprocessor_config.json", "model.safetensors", "source.json")),
              Path(__file__).with_name("video_thin_recovery_spec.json")]
    sources = [Path(__file__), Path(__file__).with_name("pilot_io.py"), SPEC,
               Path(profile.__code__.co_filename), Path(render_hard.__code__.co_filename),
               Path(geometry.__code__.co_filename), Path(read_profile.__code__.co_filename)]

    with run(STAGE, Path(__file__), inputs, sources, SPEC) as (out, cfg):
        assert torch.cuda.is_available()
        run_cfg = {**video_cfg, **cfg}
        assert run_cfg["input_size"] == video_cfg["sizes"][0]
        device = torch.cuda.get_device_name()
        torch.set_num_threads(2)
        torch.backends.cudnn.benchmark = False
        cases = [geometry(8 + index, video_cfg) for index in range(video_cfg["layouts"])]
        prior_cases = document(BASE_RUN / "cases.json")
        prior_case_map = {(item["layout"], item["arm"]): item for item in prior_cases}
        model_inputs = document(MODEL / "source.json")
        assert document(MODEL / "source.json")["sha256"] == document(out / "run.json")["input_sha256"][(MODEL / "model.safetensors").relative_to(ROOT).as_posix()]
        processor = DepthProImageProcessor.from_pretrained(MODEL, local_files_only=True)
        model = DepthProForDepthEstimation.from_pretrained(
            MODEL, torch_dtype=torch.float16, attn_implementation="sdpa", local_files_only=True).cuda().eval()
        all_rows, timings, saved_profiles = [], [], {}
        with np.load(BASE_RUN / "profiles.npz", allow_pickle=False) as baseline_profiles:
            for index, scene in enumerate(cases):
                contrast = video_cfg["contrasts"][index % len(video_cfg["contrasts"])]
                clear, obscured = render_hard(scene, video_cfg, contrast)
                for arm, images in (("thin", clear), ("reveal", obscured)):
                    prior = prior_case_map[scene["layout"], arm]
                    assert array_digest(images) == prior["sha256"]
                    rows, clock, profiles = score_depth_frames(images, scene["layout"], arm, scene,
                                                               video_cfg, processor, model)
                    all_rows.extend(rows)
                    timings.extend(clock)
                    saved_profiles.update(profiles)
                    print(f"{scene['layout']} {arm}: scored all {len(images)} Depth Pro frames", flush=True)
            matched = matched_comparisons(all_rows, baseline_profiles, cases, run_cfg)
        summary = summarize(all_rows, matched, {**run_cfg, "_cases": cases})
        dev_core.csvout(out / "per-frame.csv", all_rows)
        dev_core.csvout(out / "anchor-comparison.csv", matched)
        dev_core.csvout(out / "runtime.csv", timings)
        np.savez_compressed(out / "depth-profiles.npz", **saved_profiles)
        dev_core.dump(out / "result.json", dict(
            layouts=len(cases), arms=len(run_cfg["arms"]), frames_per_layout=run_cfg["frames_per_layout"],
            processed_depth_pro_frames=len(timings), matched_anchor_rows=len(matched),
            input_size=cfg["input_size"], depth_pro_model=model_inputs["model"],
            transformers_version=transformers.__version__, torch_version=str(torch.__version__),
            cuda=torch.version.cuda, gpu=device, summary=summary,
            temporal_model_used=False,
            caveat="Depth Pro is an image model. This experiment tests its frame-wise depth sequence as a donor and does not claim temporal consistency from the model itself."))


if __name__ == "__main__":
    main()
