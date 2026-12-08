"""Benchmark streaming-style eight-frame re-inference versus the offline video model."""

from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

from pilot_io import ROOT, dev_core, document, fingerprints, run
from video import FILES, SOURCE, MODEL_RUN, read_video_frames
from protocol import array_digest
from tum_vda_short import prepare
from tum_video_models import model_receipts, original_models
from vda_windows import MODEL_SOURCES, REPO
from video_thin import maps


STAGE = "course-video-stream"
SPEC = Path(__file__).with_name("course_video_stream_spec.json")


def fit_affine(source, target, limits):
    x = source.ravel().astype(np.float64)
    y = target.ravel().astype(np.float64)
    low, high = np.quantile(x, (.05, .95))
    keep = (x > low) & (x < high)
    if keep.sum() < 32:
        return 1., 0.
    a, b = x[keep], y[keep]
    centered = a-a.mean()
    slope = np.dot(centered, b-b.mean()) / np.dot(centered, centered)
    slope = float(np.clip(slope, *limits))
    return slope, float(np.median(b - slope*a))


def process(vda, source, count, delay, shape, cfg, preprocessing_ms):
    output, logs, latent = [], [], []
    stride = cfg["anchor_stride"]
    for t in range(len(source)):
        clock = perf_counter()
        indices = np.clip(np.arange(t + delay + 1 - count, t + delay + 1), 0, len(source)-1)
        target = count - delay - 1
        assert indices[target] == t
        # Earlier emitted source frames are the only alignment anchors.
        anchors = [(slot, int(indices[slot])) for slot in range(target) if 0 <= t + delay + 1 - count + slot < t]
        anchors = anchors[-2:]
        slots = [slot for slot, _ in anchors] + [target]
        estimates, stat = maps(vda, source, indices, slots, shape)
        if anchors:
            new = estimates[:-1, ::stride, ::stride]
            cached = np.stack([output[frame][::stride,::stride] for _, frame in anchors])
            gain, bias = fit_affine(new, cached, cfg["alignment_limits"])
        else:
            gain, bias = 1., 0.
        actual = np.maximum(gain * estimates[-1] + bias, 0.)
        output.append(actual)
        arriving = min(t + delay, len(source)-1)
        first_arrival = 0 if t == 0 else min(t-1+delay,len(source)-1)+1
        compute_ms = (perf_counter()-clock)*1000
        prep_ms = sum(preprocessing_ms[first_arrival:arriving+1])
        time_available = arriving/24
        start = max(time_available, latent[-1] if latent else 0.)
        finish = start+(compute_ms+prep_ms)/1000
        latent.append(finish)
        logs.append(dict(frame=t, future=delay, source_available=arriving, scale=gain, shift=bias,
                         matching_frames=len(anchors), window_first=int(indices[0]), window_last=int(indices[-1]),
                         forward_ms=stat["forward_ms"], peak_bytes=stat["allocated_peak_bytes"],
                         compute_ms=compute_ms, preprocess_ms=prep_ms,
                         arrival_to_result_ms=1000*(finish-t/24), buffered_ms=1000*(start-time_available)))
    return np.stack(output), logs


def main():
    import torch

    models, model_hashes = model_receipts(fingerprints)
    support = [Path(sys.modules[m].__file__) for m in ("video","compare_video_depth","video_thin",
                                                       "tum_vda_short","tum_video_models","vda_windows","protocol")]
    support += [*MODEL_SOURCES, REPO / "video_depth_anything/motion_module/motion_module.py"]
    inputs = [SOURCE, MODEL_RUN, *(ROOT / p for p in model_hashes)]
    with run(STAGE, Path(__file__), inputs, support, SPEC) as (folder, cfg):
        bgr = read_video_frames(SOURCE, 70)
        width = cfg["score_long_side"]
        dims = width, round(bgr[0].shape[0]*width/bgr[0].shape[1])
        rgb = np.stack([cv2.cvtColor(cv2.resize(f, dims, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for f in bgr])
        _, model, transform = original_models()
        prep, encoder = [], []
        for frame in rgb:
            start = perf_counter()
            encoder.append(prepare([frame], transform)[0])
            prep.append(1000*(perf_counter()-start))
        encoded = np.stack(encoder)
        with torch.inference_mode():
            model.infer_video_depth(rgb[:8], 24, input_size=cfg["input_size"], device="cuda")
            start = perf_counter()
            offline, _ = model.infer_video_depth(rgb, 24, input_size=cfg["input_size"], device="cuda")
            offline_ms = 1000*(perf_counter()-start)
            series, runtime = {}, []
            for future in cfg["future_frames"]:
                predictions, rows = process(model, encoded, cfg["window"], future, rgb.shape[1:3], cfg, prep)
                series[future] = predictions
                runtime.extend(rows)
        scale = float(np.ptp(np.quantile(offline[0], (.01,.99))))
        assert scale > 1e-7
        table = []
        for policy, values in series.items():
            stride = cfg["anchor_stride"]
            slope, shift = fit_affine(values[0, ::stride, ::stride], offline[0, ::stride, ::stride], cfg["alignment_limits"])
            aligned = values*slope+shift
            data = [r for r in runtime if r["future"] == policy]
            sample = np.mean(abs(aligned-offline), axis=(1,2)) / scale
            slope_bounds = list(np.percentile([r["scale"] for r in data], [5,95]))
            table.append(dict(future=policy, frame0_relative_gap=float(sample[0]), frame69_relative_gap=float(sample[-1]),
                              mean_relative_gap=float(sample.mean()), anchor_scale_5_95=slope_bounds,
                              median_forward_ms=float(np.median([r["forward_ms"] for r in data])),
                              median_compute_ms=float(np.median([r["compute_ms"]+r["preprocess_ms"] for r in data])),
                              first_result_ms=data[0]["arrival_to_result_ms"], last_result_ms=data[-1]["arrival_to_result_ms"],
                              peak_mib=max(r["peak_bytes"] for r in data)/(1<<20)))
        np.savez_compressed(folder / "sampled-stacks.npz", offline=offline[:,::4,::4],
                            **{f"future_{k}": v[:,::4,::4] for k,v in series.items()})
        dev_core.csvout(folder / "timing.csv", runtime)
        dev_core.dump(folder / "result.json", dict(models=models, video_frames=len(rgb), input_size=cfg["input_size"],
            offline_ms=offline_ms, measured_shape=encoded.shape, decoded_source_sha256=array_digest(rgb), policies=table,
            scope="Serial arrival-time replay from predecoded RGB at 24 FPS; model time includes CPU output and online alignment. Offline divergence is relative to fixed frame-zero scaling."))


if __name__ == "__main__":
    main()
