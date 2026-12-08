"""Replay the pinned relative-depth models on the same complete TUM clips."""

from pathlib import Path
import sys
from time import perf_counter

from pilot_io import TOOLS, dev_core, document, fingerprints, run
from protocol import array_digest
from tum_video_inputs import OUT, SPEC
from vda_windows import model_transform

import numpy as np

sys.path.append(str(TOOLS / "research_round18_20261120"))
from models import DA_MANIFEST, DA_WEIGHTS, VDA_MANIFEST, VDA_WEIGHTS, model_receipts, original_models


OWNERS = ("DAv2", "VDA")


def predict(rgb, da, vda, transform, size):
    import torch
    from torch.nn.functional import interpolate

    torch.cuda.synchronize()
    start = perf_counter()
    single_frame = np.stack([da.infer_image(np.ascontiguousarray(im[..., ::-1]), input_size=size) for im in rgb])
    torch.cuda.synchronize()
    da_elapsed = perf_counter() - start
    tensor = torch.from_numpy(np.stack([transform({"image": im.astype(np.float32) / 255.})["image"]
                                       for im in rgb])).unsqueeze(0).cuda()
    torch.cuda.synchronize()
    start = perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        prediction = vda.forward(tensor)
    assert prediction.shape[:2] == (1, len(rgb))
    video = interpolate(prediction[0, :, None].float(), size=rgb.shape[1:3], mode="bilinear", align_corners=True)[:, 0].cpu().numpy()
    torch.cuda.synchronize()
    results = dict(DAv2=single_frame, VDA=video)
    assert all(im.shape == rgb.shape[:-1] and im.dtype == np.float32 and np.isfinite(im).all() for im in results.values())
    return results, dict(vda_input_shape=list(tensor.shape), dav2_s=da_elapsed, vda_s=perf_counter() - start,
                         allocated_peak_bytes=int(torch.cuda.max_memory_allocated()))


def main():
    spec = document(SPEC)["tum-video-models"]
    prepared = OUT / f"tum-video-inputs-{spec['input_attempt']:03d}"
    roster_file = prepared / "roster.json"
    roster = document(roster_file)
    inputs = [roster_file, *(prepared / f"{r['clip']}.npz" for r in roster)]
    receipt = prepared / "run.json"
    expected = document(receipt)
    assert expected["status"] == "completed"
    for key, digest in fingerprints(inputs).items():
        assert digest == expected["output_sha256"][key]
    models, hashes = model_receipts(fingerprints)
    files = [*inputs, receipt, DA_MANIFEST, DA_WEIGHTS, VDA_MANIFEST, VDA_WEIGHTS]
    sources = [Path(sys.modules[name].__file__) for name in ("models", "vda_windows", "tum_video_inputs", "protocol")]
    with run("tum-video-models", Path(__file__), files, sources, SPEC) as (folder, cfg):
        import torch
        bound = document(folder / "run.json")["input_sha256"]
        assert all(bound[k] == v for k, v in hashes.items())
        da, vda, transform_280 = original_models()
        transforms = {size: transform_280 if size == 280 else model_transform(size) for size in cfg["input_sizes"]}
        sizes = cfg["input_sizes"]
        rows, saved = [], []
        with torch.inference_mode():
            for row in roster:
                clip = row["clip"]
                with np.load(prepared / f"{clip}.npz", allow_pickle=False) as src:
                    rgb = src["rgb"]
                assert len(rgb) == 32
                values = {}
                for size in sizes:
                    torch.cuda.reset_peak_memory_stats()
                    prediction, meta = predict(rgb, da, vda, transforms[size], size)
                    values.update({f"{size}_{name}": z for name, z in prediction.items()})
                    rows.append(dict(clip=clip, sequence=row["sequence"], input_size=size, **meta))
                np.savez_compressed(folder / f"{clip}.npz", **values)
                saved.append(dict(clip=clip, rgb_sha256=array_digest(rgb),
                                  predictions_sha256={k: array_digest(v) for k, v in values.items()}))
                print(f"{clip}: DAv2 frames and VDA single window at {sizes}", flush=True)
        dev_core.csvout(folder / "runtime.csv", rows)
        dev_core.dump(folder / "result.json", dict(models=models, input_sizes=sizes, clips=saved, clip_frames=32,
                      gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                      scope="Frame-wise DAv2 and one 32-frame VDA window on the same calibrated RGB grid. "
                            "Models receive RGB only, with the same nominal short edge per comparison."))


if __name__ == "__main__":
    main()
