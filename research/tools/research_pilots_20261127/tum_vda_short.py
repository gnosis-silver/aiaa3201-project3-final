"""Replay real shorter VDA inputs and measure the effect of their position encodings."""

from contextlib import contextmanager
from pathlib import Path
import sys
from time import perf_counter

from pilot_io import ROOT, dev_core, document, fingerprints, run
from protocol import array_digest
from tum_video_models import OUT, model_receipts, model_transform, original_models
from vda_windows import MODEL_SOURCES, REPO

import numpy as np


STAGE = "tum-vda-short"
SPEC = Path(__file__).with_name("tum_vda_short_spec.json")
MAIN = ("real_2", "real_8", "real_32")
POSITION = ("real_2_original_positions", "real_8_original_positions")
ARMS = (*MAIN, *POSITION)
PAST = "two_views"


def upstream(cfg):
    neighbor = OUT / f"tum-vda-neighbors-{cfg['neighbor_attempt']:03d}"
    neighbor_spec = neighbor / "source_snapshot/tum_vda_neighbors_spec.json"
    history = document(neighbor_spec)
    truth = OUT / f"tum-video-truth-{history['tum-vda-neighbors']['truth_attempt']:03d}"
    truth_spec = truth / "source_snapshot/tum_video_spec.json"
    geometry = document(truth_spec)["tum-video-truth"]
    rgbd = OUT / f"tum-video-inputs-{geometry['input_attempt']:03d}"
    return neighbor, neighbor_spec, truth, truth_spec, rgbd


def plans(cases, sizes):
    assert sizes == [2, 8, 32]
    result = []
    for item in cases:
        first, last = (item[k] for k in ("first", "last"))
        assert (first, last) == (6, 31)
        orders = {}
        for n in sizes:
            selected = np.rint(np.linspace(first, last, n)).astype(int).tolist() if n != 32 else list(range(32))
            assert first in selected and last in selected and len(set(selected)) == n
            slots = [selected.index(v) for v in (first, last)]
            orders[f"real_{n}"] = dict(source_frames=selected, encoding_positions=list(range(n)), target_slots=slots)
            if n != 32:
                orders[f"real_{n}_original_positions"] = dict(source_frames=selected, encoding_positions=selected, target_slots=slots)
        orders[PAST] = dict(source_frames=item["orders"][PAST], encoding_positions=list(range(32)), target_slots=[first, last])
        result.append({**{k: item[k] for k in ("clip", "sequence", "kind", "category", "first", "last", "seconds", "points")},
                       "orders": orders})
    return result


@contextmanager
def position_embeddings(encoders, positions, length):
    if positions == list(range(length)):
        yield
        return
    saved = [module.pe for module in encoders]
    try:
        for module, table in zip(encoders, saved, strict=True):
            module.pe = table[:, positions].contiguous()
        yield
    finally:
        for module, table in zip(encoders, saved, strict=True):
            module.pe = table


def forward(vda, encoders, frames, order):
    import torch

    # Select on the host so the GPU resident input has exactly the tested length.
    frames = frames[order["source_frames"]]
    resident = torch.cuda.memory_allocated()
    window = torch.from_numpy(frames).unsqueeze(0).cuda()
    length = len(order["source_frames"])
    assert tuple(window.shape[:2]) == (1, length)
    with position_embeddings(encoders, order["encoding_positions"], length):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            output = vda(window)
        torch.cuda.synchronize()
        duration = perf_counter() - start
        maximum = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
    assert output.shape == (1, length, *window.shape[-2:])
    return output, dict(frames=length, input_height=window.shape[-2], input_width=window.shape[-1],
                        forward_ms=1000. * duration, model_resident_bytes=resident, allocated_peak_bytes=maximum,
                        reserved_peak_bytes=reserved, input_bytes=window.numel() * window.element_size())


def target_maps(result, shape, order):
    from torch.nn.functional import interpolate

    # Resize exactly as in the previous replay and move only the two scored maps.
    scaled = interpolate(result[0, :, None].float(), size=shape, mode="bilinear", align_corners=True)
    keep = scaled[order["target_slots"], 0].cpu().numpy()
    assert keep.shape == (2, *shape) and np.isfinite(keep).all()
    return keep


def prepare(rgb, transform):
    return np.stack([transform({"image": frame.astype(np.float32) / 255.})["image"] for frame in rgb])


def match_saved(output, previous, bounds, clip, size, arm):
    old = previous[f"{size}_{'ordered' if arm == 'real_32' else arm}"]
    max_error = float(np.max(np.abs(output - old)))
    count = int(np.count_nonzero(output != old))
    assert max_error <= bounds, (clip, size, arm, max_error, count)
    return dict(clip=clip, size=size, arm=arm, maximum_error=max_error, differing_pixels=count)


def main():
    import torch

    cfg = document(SPEC)[STAGE]
    neighbor, neighbor_spec, truth, truth_spec, rgbd = upstream(cfg)
    earlier = document(neighbor / "result.json")
    owners, weights = model_receipts(fingerprints)
    assert owners == earlier["models"]
    sizes = cfg["input_sizes"]
    assert sizes == earlier["input_sizes"] and earlier["frames"] == 32
    plan = plans(document(neighbor / "plan.json"), cfg["positions"])
    old_hashes = {r["clip"]: r["rgb_sha256"] for r in earlier["clips"]}
    assert len(plan) == len(old_hashes) == 20 and {r["clip"] for r in plan} == old_hashes.keys()
    cases = [f"{r['clip']}.npz" for r in plan]
    dependencies = {neighbor: ["result.json", "plan.json", *cases], rgbd: cases, truth: []}
    files = [neighbor_spec, truth_spec, *(ROOT / name for name in weights),
             *(owner / f for owner, names in dependencies.items() for f in ("run.json", *names))]
    code = [*MODEL_SOURCES, REPO / "video_depth_anything/motion_module/motion_module.py",
            *(Path(sys.modules[m].__file__) for m in ("models", "vda_windows", "protocol", "tum_video_models"))]
    with run(STAGE, Path(__file__), files, code, SPEC) as (out, cfg):
        bound = document(out / "run.json")["input_sha256"]
        for root, names in dependencies.items():
            previous = document(root / "run.json")
            assert previous["status"] == "completed"
            for f in names:
                k = (root / f).relative_to(ROOT).as_posix()
                assert bound[k] == previous["output_sha256"][k]
        assert all(bound[name] == digest for name, digest in weights.items())
        dev_core.dump(out / "plan.json", plan)
        unused, model, transform = original_models()
        del unused
        from video_depth_anything.motion_module.motion_module import PositionalEncoding

        encoders = [module for module in model.modules() if isinstance(module, PositionalEncoding)]
        assert len(encoders) == 8 and all(module.pe.shape[1] == 32 and not module.training for module in encoders)
        embedding_ids = [id(module.pe) for module in encoders]
        torch.cuda.empty_cache()
        transforms = {size: transform if size == 280 else model_transform(size) for size in sizes}
        rng = np.random.default_rng(cfg["order_seed"])
        timing, checks, saved = [], [], []
        with torch.inference_mode():
            for index, item in enumerate(plan):
                clip = item["clip"]
                with np.load(rgbd / f"{clip}.npz", allow_pickle=False) as file:
                    rgb = file["rgb"]
                assert old_hashes[clip] == array_digest(rgb) and len(rgb) == 32
                arrays = {}
                with np.load(neighbor / f"{clip}.npz", allow_pickle=False) as cache:
                    for size in sizes:
                        frames = prepare(rgb, transforms[size])
                        if index == 0:
                            for arm in MAIN:
                                warm, _ = forward(model, encoders, frames, item["orders"][arm])
                                del warm
                            padded, stat = forward(model, encoders, frames, item["orders"][PAST])
                            check = target_maps(padded, rgb.shape[1:3], item["orders"][PAST])
                            checks.append(match_saved(check, cache, cfg["previous_max_difference"], clip, size, PAST))
                            timing.append(dict(clip=clip, kind=item["kind"], sequence=item["sequence"], size=size, arm=PAST, **stat))
                            del padded
                        for arm in rng.permutation(ARMS).tolist():
                            order = item["orders"][arm]
                            prediction, stat = forward(model, encoders, frames, order)
                            arrays[f"{size}_{arm}"] = target_maps(prediction, rgb.shape[1:3], order)
                            del prediction
                            assert [id(module.pe) for module in encoders] == embedding_ids
                            timing.append(dict(clip=clip, kind=item["kind"], sequence=item["sequence"], size=size, arm=arm, **stat))
                            if arm == "real_32":
                                checks.append(match_saved(arrays[f"{size}_{arm}"], cache, cfg["previous_max_difference"], clip, size, arm))
                        del frames
                np.savez_compressed(out / f"{clip}.npz", **arrays)
                saved.append(dict(clip=clip, rgb_sha256=old_hashes[clip],
                                  outputs={k: array_digest(v) for k, v in arrays.items()}))
                print(f"{clip}: saved both resolutions and checked original sequence", flush=True)
        for name, records in (("runtime", timing), ("replay-checks", checks)):
            dev_core.csvout(out / f"{name}.csv", records)
        dev_core.dump(out / "result.json", dict(protocol=cfg["protocol"], gpu=torch.cuda.get_device_name(),
                      total_device_memory=int(torch.cuda.get_device_properties(0).total_memory), torch=str(torch.__version__),
                      cuda=torch.version.cuda, models=owners, input_sizes=sizes, warmed_shapes=list(MAIN),
                      runtime_rows=len(timing), original_window_checks=len(checks), positional_encoders=len(encoders), cases=saved))


if __name__ == "__main__":
    main()
