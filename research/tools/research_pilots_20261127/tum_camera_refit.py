"""Compare matched NYU transfer curves and leave-one-recording-out TUM refits."""

import csv
from pathlib import Path
import sys

from pilot_io import dev_core, document, fingerprints, run
from protocol import CI
from depth_curve import apply_map, fit_curve, fit_scale
from tum_camera_inputs import OUT
from tum_camera_transfer import paired_interval, reference_masks, score

import numpy as np


SPEC = Path(__file__).with_name("tum_camera_refit_spec.json")
NYU_SPEC = Path(__file__).with_name("camera_overlap_spec.json")
MODES = ("auto", "given")
ACTIONS = ("raw", "nyu_scale", "nyu_curve", "tum_scale", "tum_curve")


def load_roster(prepared, roster, transfer):
    data = {}
    for sequence in roster:
        with np.load(prepared / f"{sequence}.npz", allow_pickle=False) as arrays:
            depth = arrays["depth_uint16"].astype(np.float32) / np.float32(5000)
        with np.load(transfer / f"{sequence}-predictions.npz", allow_pickle=False) as arrays:
            data[sequence] = dict(depth=depth, **{mode: arrays[mode + "_raw"] for mode in MODES})
        assert len(depth) == len(roster[sequence])
    return data


def sample(data, cfg, prior_cfg):
    rng = np.random.default_rng(cfg["sampling_seed"])
    sampled = {}
    indices = {}
    for sequence, arrays in data.items():
        use = np.stack([rng.choice(np.flatnonzero(reference_masks(depth, prior_cfg)["all"]),
                                   cfg["samples_per_training_frame"], replace=False) for depth in arrays["depth"]])
        indices[sequence] = use.astype(np.int32)
        sampled[sequence] = {key: np.stack([frame[CI].ravel()[i] for frame, i in zip(values, use, strict=True)]).astype(np.float64)
                             for key, values in arrays.items()}
    return sampled, indices


def matched_fits(samples, heldout, cfg):
    used = [scene for scene in samples if scene != heldout]
    labels = np.concatenate([samples[name]["depth"] for name in used])
    get = {}
    for mode in MODES:
        pred = np.concatenate([samples[name][mode] for name in used])
        curve, info = fit_curve(pred, labels, **cfg)
        assert info["success"] and info["feasible"], (heldout, mode, info)
        get[mode] = dict(scale=dict(kind="scale", scale=fit_scale(pred, labels)), curve=curve, fit_info=info)
    return dict(fit_sequences=used, fit_frames=len(labels), samples_per_frame=labels.shape[1],
                far_reference_fit_pixels=int(np.count_nonzero(labels >= 4)), models=get)


def summarize(rows, cfg):
    methods = [(mode, action) for mode in MODES for action in ACTIONS]
    lookup = {key: np.array([r["absrel"] for r in rows if (r["mode"], r["action"]) == key]) for key in methods}
    names = [(r["sequence"], r["frame"]) for r in rows if (r["mode"], r["action"]) == ("auto", "raw")]
    info = [r for r in rows if (r["mode"], r["action"]) == ("auto", "raw")]
    assert all([(r["sequence"], r["frame"]) for r in rows if (r["mode"], r["action"]) == key] == names for key in methods)
    effects = {}
    for fit_from in ("nyu", "tum"):
        for kind in ("scale", "curve"):
            action = f"{fit_from}_{kind}"
            deltas = {mode: lookup[mode, action] - lookup[mode, "raw"] for mode in MODES}
            details = {mode: paired_interval(delta, info, cfg) for mode, delta in deltas.items()}
            effects[action] = dict(**details, interaction=paired_interval(deltas["given"] - deltas["auto"], info, cfg))
    recordings = list(dict.fromkeys(row["sequence"] for row in rows))
    summaries = {}
    for sequence in recordings:
        selected = np.array([name[0] == sequence for name in names])
        summaries[sequence] = {f"{mode}_{action}": float(np.mean(values[selected])) for (mode, action), values in lookup.items()}
    average = {key: float(np.mean([r[key] for r in summaries.values()])) for key in next(iter(summaries.values()))}
    return dict(recording_mean_absrel=summaries, equal_recording_mean_absrel=average, paired_changes=effects)


def main():
    args = document(SPEC)["tum-camera-refit"]
    transfer = OUT / f"tum-camera-transfer-{args['transfer_attempt']:03d}"
    transfer_cfg = document(transfer / "source_snapshot/tum_camera_spec.json")["tum-camera-transfer"]
    prepared = OUT / f"tum-camera-inputs-{transfer_cfg['input_attempt']:03d}"
    previous = OUT / f"camera-overlap-{args['nyu_overlap_attempt']:03d}"
    prior_fit, roster_path = previous / "fitted-maps.json", prepared / "roster.json"
    roster = document(roster_path)
    inputs = [NYU_SPEC]
    for root, files in ((prepared, [roster_path, *(prepared / f"{seq}.npz" for seq in roster)]),
                        (transfer, [transfer / "per-frame.csv", transfer / "source_snapshot/tum_camera_spec.json",
                                    *(transfer / f"{seq}-predictions.npz" for seq in roster)]), (previous, [prior_fit])):
        receipt = document(root / "run.json")
        assert receipt["status"] == "completed"
        hashed = [path for path in files if path.parent == root]
        assert all(receipt["output_sha256"][path] == digest for path, digest in fingerprints(hashed).items())
        inputs.extend([root / "run.json", *files])
    sources = [Path(sys.modules[name].__file__) for name in ("tum_camera_transfer", "protocol", "depth_curve")]
    with run("tum-camera-refit", Path(__file__), inputs, sources, SPEC) as (folder, cfg):
        fit_cfg = document(NYU_SPEC)["camera-overlap"]["curve"]
        nyu = document(prior_fit)["models"]
        nyu = dict(auto=nyu["auto"], given=nyu["nominal"])
        data = load_roster(prepared, roster, transfer)
        sampled, indices = sample(data, cfg, transfer_cfg)
        np.savez_compressed(folder / "crop_flat_indices.npz", **indices)
        with (transfer / "per-frame.csv").open(encoding="utf-8", newline="") as csvfile:
            receipts = {(r["sequence"], int(r["frame"]), r["method"]): r for r in csv.DictReader(csvfile) if r["domain"] == "all"}
        rows, maps = [], {}
        for sequence, arrays in data.items():
            fitted = matched_fits(sampled, sequence, fit_cfg)
            assert sequence not in fitted["fit_sequences"]
            maps[sequence] = fitted
            for row in roster[sequence]:
                index = row["frame"]
                truth = arrays["depth"][index]
                use = reference_masks(truth, transfer_cfg)["all"]
                for mode in MODES:
                    raw = arrays[mode][index]
                    choices = {"raw": raw}
                    choices.update({f"{name}_{kind}": apply_map(raw, fitting[mode][kind])
                                    for name, fitting in (("nyu", nyu), ("tum", fitted["models"])) for kind in ("scale", "curve")})
                    assert tuple(choices) == ACTIONS
                    for action, estimate in choices.items():
                        metrics = score(truth, estimate, use, transfer_cfg)
                        if action == "raw":
                            old = receipts[sequence, index, mode + "_raw"]
                            assert metrics["absrel"] == float(old["absrel"]) and metrics["pixels"] == int(old["pixels"])
                        rows.append(dict(sequence=sequence, frame=index, block=row["block"], mode=mode, action=action, **metrics))
            print(f"Fitted both modes on the other recordings and scored {sequence}", flush=True)
        dev_core.dump(folder / "fitted-maps.json", maps)
        dev_core.csvout(folder / "per-frame.csv", rows)
        dev_core.dump(folder / "result.json", dict(fit_sequences={key: entry["fit_sequences"] for key, entry in maps.items()},
                      score_frames=sum(len(v) for v in roster.values()), matched_raw_checks=sum(len(v) for v in roster.values()) * len(MODES),
                      **summarize(rows, transfer_cfg)))


if __name__ == "__main__":
    main()
