"""Change VDA neighbors without moving the two target RGB frames in its 32-frame window."""

from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from nyu_residual_verify import check_receipt, rows
from pilot_io import ROOT, dev_core, document, fingerprints, run
from protocol import array_digest
from tum_video_models import model_transform, model_receipts, original_models, OUT


SPEC = Path(__file__).with_name("tum_vda_neighbors_spec.json")
REAL_ARMS = ("ordered", "reverse_neighbors", "shuffle_neighbors")
WINDOWS = (*REAL_ARMS, "two_views", "repeat_start", "repeat_end")


def windows_for(length, first, last, rng):
    ids = np.arange(length)
    # Keep the before/between/after membership and both targets' slots fixed.
    blocks = (ids[:first], ids[first + 1:last], ids[last + 1:])
    reverse, shuffle = ids.copy(), ids.copy()
    for block in blocks:
        reverse[block] = block[::-1]
        shuffle[block] = rng.permutation(block)
    return {
        "ordered": ids,
        "reverse_neighbors": reverse,
        "shuffle_neighbors": shuffle,
        "two_views": np.where(np.abs(ids - first) <= np.abs(ids - last), first, last),
        "repeat_start": np.full(length, first),
        "repeat_end": np.full(length, last),
    }


def main():
    import torch
    from torch.nn.functional import interpolate

    cfg = document(SPEC)["tum-vda-neighbors"]
    truth = OUT / f"tum-video-truth-{cfg['truth_attempt']:03d}"
    freeze_spec = truth / "source_snapshot/tum_video_spec.json"
    earlier = document(freeze_spec)["tum-video-truth"]
    frozen = OUT / f"tum-video-inputs-{earlier['input_attempt']:03d}"
    models = OUT / f"tum-video-models-{earlier['model_attempt']:03d}"
    verified = [check_receipt(path) for path in (frozen, models, truth)]
    former = document(models / "result.json")
    owners, model_hashes = model_receipts(fingerprints)
    assert owners == former["models"]
    rgb_hash = {row["clip"]: row["rgb_sha256"] for row in former["clips"]}
    frames, sizes = former["clip_frames"], former["input_sizes"]
    assert frames == 32 and sizes == [280, 518]
    roster = [row for row in rows(truth / "pair-support.csv")
              if row["status"] == "scored" and int(row["lag"]) == cfg["lag"]]
    assert len({r["clip"] for r in roster}) == len(roster)
    assert sum(r["kind"] == "push" for r in roster) == 11 and sum(r["kind"] == "rotation" for r in roster) == 9
    rng = np.random.default_rng(cfg["shuffle_seed"])
    plan = []
    for row in roster:
        first, last = int(row["first"]), int(row["last"])
        assert earlier["prefix_frames"] <= first < last < frames and last - first == cfg["lag"]
        plan.append(dict(clip=row["clip"], sequence=row["sequence"], kind=row["kind"], category=row["category"],
                         first=first, last=last, seconds=float(row["time_s"]), points=int(row["checked_points"]),
                         orders={name: ids.tolist() for name, ids in windows_for(frames, first, last, rng).items()}))

    inputs = [path / "run.json" for path in (frozen, models, truth)]
    inputs.extend((freeze_spec, models / "result.json", truth / "pair-support.csv"))
    inputs.extend(folder / f"{item['clip']}.npz" for item in plan for folder in (frozen, models))
    inputs.extend(ROOT / name for name in model_hashes)
    expected = {k: v for receipt in verified for k, v in receipt["output_sha256"].items()}
    expected.update(model_hashes)
    sources = [Path(sys.modules[name].__file__) for name in ("models", "vda_windows", "tum_video_models", "protocol")]
    with run("tum-vda-neighbors", Path(__file__), inputs, sources, SPEC) as (folder, cfg):
        bound = document(folder / "run.json")["input_sha256"]
        assert all(bound[k] == expected[k] for k in bound.keys() & expected.keys())
        dev_core.dump(folder / "plan.json", plan)
        dav2, vda, transform_280 = original_models()
        del dav2
        transforms = {280: transform_280, 518: model_transform(518)}
        recorded, metadata = [], []
        with torch.inference_mode():
            for item in plan:
                clip = item["clip"]
                targets = [item["first"], item["last"]]
                rgb = np.load(frozen / f"{clip}.npz", allow_pickle=False)
                with rgb as content:
                    image = content["rgb"]
                assert image.shape[0] == frames and array_digest(image) == rgb_hash[clip]
                arrays = {}
                with np.load(models / f"{clip}.npz", allow_pickle=False) as prior:
                    for size in sizes:
                        transform = transforms[size]
                        source = torch.from_numpy(np.stack([
                            transform({"image": frame.astype(np.float32) / 255.})["image"] for frame in image
                        ])).cuda()
                        for arm, ids in item["orders"].items():
                            torch.cuda.reset_peak_memory_stats()
                            torch.cuda.synchronize()
                            start = perf_counter()
                            indices = torch.tensor(ids, device=source.device)
                            with torch.autocast(device_type="cuda", dtype=torch.float16):
                                output = vda(source.index_select(0, indices).unsqueeze(0))
                            scaled = interpolate(output[0, :, None].float(), size=image.shape[1:3],
                                                 mode="bilinear", align_corners=True)
                            retained = scaled[targets, 0].cpu().numpy()
                            elapsed = perf_counter() - start
                            assert retained.shape == (2, *image.shape[1:3]) and np.isfinite(retained).all()
                            error, differing = None, None
                            if arm == "ordered":
                                baseline = prior[f"{size}_VDA"][targets]
                                error = np.max(np.abs(retained - baseline))
                                differing = np.count_nonzero(retained != baseline)
                                # Bind the forward path to the previous evaluator, including interpolation.
                                assert error <= 1e-6, (clip, size, error, differing)
                            key = f"{size}_{arm}"
                            arrays[key] = retained
                            metadata.append(dict(clip=clip, input_size=size, arm=arm, elapsed_seconds=elapsed,
                                                 allocated_peak_bytes=torch.cuda.max_memory_allocated(),
                                                 max_abs_difference_from_cache=error, differing_pixels_from_cache=differing))
                        del source, output, scaled
                np.savez_compressed(folder / f"{clip}.npz", **arrays)
                recorded.append(dict(clip=clip, rgb_sha256=rgb_hash[clip],
                                     predictions_sha256={k: array_digest(a) for k, a in arrays.items()}))
                print(f"{clip}: {len(arrays)} maps of target pairs saved", flush=True)
        dev_core.csvout(folder / "runs.csv", metadata)
        dev_core.dump(folder / "result.json", dict(models=owners, input_sizes=sizes, frames=frames, clips=recorded,
                      gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                      scope="One VDA forward per ordered, reassigned, or repeated 32-frame RGB window. "
                            "The two target images occupy their original temporal slots in every scored comparison. "
                            "For repeat windows both positions are saved to test slot effects on duplicated content."))


if __name__ == "__main__":
    main()
