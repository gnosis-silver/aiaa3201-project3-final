"""Check whether the NYU/TUM camera contrast persists on the same direct-depth scoring support."""

from collections import defaultdict
from pathlib import Path
import sys

from pilot_io import dev_core, document, fingerprints, run
from protocol import DATA, DEVELOPMENT, OLD, OLD_INPUTS, calibration, cv_tables
from depth_curve import apply_map
from tum_camera_inputs import OUT
from tum_camera_transfer import reference_masks, score

import h5py
import numpy as np


SPEC = Path(__file__).with_name("tum_camera_matched_spec.json")
OLD_FOLD = OLD / "calibration-risk-003"
MODES = ("auto", "given")
ACTIONS = ("raw", "strict", "nyu_scale", "nyu_curve")


def summarize(rows, cfg):
    by_domain = defaultdict(list)
    for row in rows:
        by_domain[row["domain"]].append(row)
    result = {}
    for domain, table in by_domain.items():
        values = {f"{m}_{a}": [r for r in table if r["mode"] == m and r["action"] == a] for m in MODES for a in ACTIONS}
        ids = [r["id"] for r in values["auto_raw"]]
        assert all([r["id"] for r in v] == ids for v in values.values())
        absrel = {k: np.array([r["absrel"] for r in v]) for k, v in values.items()}
        intervals = {}
        rng = np.random.default_rng(cfg["bootstrap_seed"])
        indices = rng.integers(len(ids), size=(cfg["bootstrap_repetitions"], len(ids)))

        def interval(x):
            return dict(mean=float(x.mean()), CI95=np.quantile(x[indices].mean(axis=1), [.025, .975]))

        for action in ACTIONS[1:]:
            effects = {mode: absrel[f"{mode}_{action}"] - absrel[f"{mode}_raw"] for mode in MODES}
            intervals[action] = dict(auto=interval(effects["auto"]), given=interval(effects["given"]),
                                     interaction=interval(effects["given"] - effects["auto"]))
        result[domain] = dict(methods={k: float(v.mean()) for k, v in absrel.items()},
                              known_vs_auto=interval(absrel["given_raw"] - absrel["auto_raw"]), paired=intervals,
                              scored_scenes=len(ids))
    return result


def main():
    stage = document(SPEC)["tum-camera-matched-nyu"]
    earlier = OUT / f"camera-overlap-{stage['nyu_overlap_attempt']:03d}"
    transfer = OUT / f"tum-camera-transfer-{stage['tum_transfer_attempt']:03d}"
    eval_config = transfer / "source_snapshot/tum_camera_spec.json"
    cfg = document(eval_config)["tum-camera-transfer"]
    roster_file, maps_file, nominal_file = (earlier / name for name in ("roster.json", "fitted-maps.json", "nominal-depths.npz"))
    receipt = document(earlier / "run.json")
    assert receipt["status"] == "completed"
    assert all(receipt["output_sha256"][path] == digest for path, digest in fingerprints([roster_file, maps_file, nominal_file]).items())
    roster = [row for row in document(roster_file)["members"] if row["role"] == "score"]
    ids, groups, folds, strict_maps, _ = cv_tables()
    assert len(roster) == len({r["scene"] for r in roster}) == 80
    assert all(r["image_id"] in ids and (groups[r["image_id"]], folds[r["image_id"]]) == (r["scene"], r["fold"]) for r in roster)
    pathset = [DATA, dev_core.legacy.SPLITS, OLD_INPUTS, OLD_FOLD / "outer_models.json", OLD_FOLD / "risk_strict.csv",
               roster_file, maps_file, nominal_file, earlier / "run.json", eval_config, transfer / "run.json"]
    pathset.extend(DEVELOPMENT / "raw_predictions" / f"{r['image_id']:04d}.npy" for r in roster)
    sources = [Path(sys.modules[k].__file__) for k in ("tum_camera_transfer", "protocol", "calibration_models", "depth_curve")]
    with run("tum-camera-matched-nyu", Path(__file__), pathset, sources, SPEC) as (folder, _):
        maps = document(maps_file)
        assert not ({r["scene"] for r in roster} & {groups[idx] for idx in maps["fit_ids"]})
        fitted = dict(auto=maps["models"]["auto"], given=maps["models"]["nominal"])
        rows = []
        with h5py.File(DATA, "r") as data, np.load(nominal_file, allow_pickle=False) as nominal:
            for record in roster:
                idx, scene, fold = (record[key] for key in ("image_id", "scene", "fold"))
                rgb = data["images"][idx].transpose(2, 1, 0)
                sensor = data["rawDepths"][idx].T.astype(np.float32)
                masks = reference_masks(sensor, cfg)
                depths = dict(auto=dev_core.legacy.pred(idx), given=nominal[f"nominal_{idx}"])
                for mode, depth in depths.items():
                    candidates = dict(raw=depth, strict=calibration.apply(depth, strict_maps[str(fold)]["risk_strict"], rgb),
                                      nyu_scale=apply_map(depth, fitted[mode]["scale"]), nyu_curve=apply_map(depth, fitted[mode]["curve"]))
                    for name, est in candidates.items():
                        for domain, mask in masks.items():
                            rows.append(dict(id=idx, scene=scene, mode=mode, action=name, domain=domain, **score(sensor, est, mask, cfg)))
        assert len(rows) == len(roster) * 3 * len(MODES) * len(ACTIONS)
        dev_core.csvout(folder / "per-frame.csv", rows)
        dev_core.dump(folder / "result.json", dict(domains=summarize(rows, cfg), scoring_rows=len(rows),
                      fit_scenes_for_camera_specific_curves=len(maps["fit_ids"]),
                      scope="Paired observations across held-out NYUv2 development scenes. Same support construction as TUM; "
                            "time-block and NYU scene bootstrap serve their respective datasets."))


if __name__ == "__main__":
    main()
