"""Measure the contribution of labelled mirrors to the full development AbsRel."""

from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.ndimage import binary_erosion

from nyu_boundary_audit import mean_by_scene
from nyu_mirror_depth import OUT, mirror_component
from nyu_residual_verify import check_receipt, rows
from pilot_io import ROOT, dev_core, document, run
from protocol import CI, DATA, DEVELOPMENT, OLD, OLD_INPUTS, calibration, cv_tables


SPEC = Path(__file__).with_name("nyu_mirror_area_spec.json")
CUTS = ("mirror_label", "screened_core")


def replay_row(data, image_id, mapping, predictions, saved, accepted, cfg, scene):
    labels = data["labels"][image_id].T
    mirror = labels[CI] == cfg["mirror_label"]
    count = int(saved[0]["valid_pixels"])
    totals = np.array([float(row["AbsRel"]) for row in saved])
    assert count == int(saved[1]["valid_pixels"])
    core = np.zeros_like(mirror)
    if accepted:
        largest = mirror_component(labels, cfg)
        core = binary_erosion(largest, iterations=cfg["erode_px"][0])[CI]
    error = None
    if mirror.any():
        depth = data["depths"][image_id].T[CI]
        valid = dev_core.valid_gt(depth)
        assert valid.sum() == count
        rgb = data["images"][image_id].transpose(2, 1, 0)
        pred = np.load(predictions[image_id], allow_pickle=False)
        correction = calibration.apply(pred, mapping, rgb)
        estimated = np.clip(np.stack((pred[CI], correction[CI])), .001, 10.).astype(np.float64)
        target = depth[valid].astype(np.float64)
        error = np.abs(estimated[:, valid] - target) / target
        np.testing.assert_allclose(error.mean(axis=1), totals, atol=1e-8, rtol=0)
        mirror, core = mirror[valid], core[valid]
    for name, mask in zip(CUTS, (mirror, core), strict=True):
        contributions = error[:, mask].sum(axis=1) / count if error is not None else (0., 0.)
        yield dict(image_id=image_id, scene=scene, domain=name, valid_pixels=count,
                   labelled_pixels=int(mask.sum()), area_fraction=mask.sum() / count,
                   original_contribution=contributions[0], corrected_contribution=contributions[1],
                   original_full=totals[0], corrected_full=totals[1])


def summarize(ledger):
    summary = {}
    fields = ("area_fraction", "original_contribution", "corrected_contribution", "original_full", "corrected_full")
    for name in CUTS:
        subset = [item for item in ledger if item["domain"] == name]
        metrics = [[r[k] for k in fields] for r in subset]
        aggregations = {
            "equal_images": np.mean(metrics, axis=0),
            "equal_scenes": mean_by_scene(metrics, [r["scene"] for r in subset]).mean(axis=0),
        }
        present = [r for r in subset if r["labelled_pixels"]]
        summary[name] = dict(images_with_pixels=len(present), scenes_with_pixels=len({r["scene"] for r in present}),
                             labelled_pixels=sum(r["labelled_pixels"] for r in present), summaries={})
        for weighting, numbers in aggregations.items():
            area, before, after, total_before, total_after = numbers
            summary[name]["summaries"][weighting] = dict(area_fraction=area, original_contribution=before,
                corrected_contribution=after, original_full=total_before, corrected_full=total_after,
                original_error_share=before / total_before, corrected_error_share=after / total_after,
                original_local_absrel=before / area, corrected_local_absrel=after / area,
                correction_change_on_labelled_pixels=after - before)
    return summary


def main():
    cfg = document(SPEC)["nyu-mirror-area"]
    prior = OUT / f"nyu-mirror-depth-{cfg['source_attempt']:03d}"
    receipt = check_receipt(prior)
    frozen = prior / "source_snapshot/nyu_mirror_spec.json"
    settings = document(frozen)["nyu-mirror-depth"]
    ids, groups, folds, models, strict = cv_tables()
    baseline_file = DEVELOPMENT / "per_image_metrics.csv"
    baseline = {int(r["sample_id_python"]): r for r in rows(baseline_file)}
    assert set(ids) == baseline.keys() == strict.keys()
    screened = {int(r["image_id"]) for r in rows(prior / "screening.csv")}
    with h5py.File(DATA, "r") as data:
        labelled = [i for i in ids if (data["labels"][i].T[CI] == settings["mirror_label"]).any()]
    predictions = {i: DEVELOPMENT / "raw_predictions" / f"{i:04}.npy" for i in labelled}
    files = [DATA, OLD_INPUTS, baseline_file, OLD / "calibration-risk-003/risk_strict.csv",
             OLD / "calibration-risk-003/outer_models.json", frozen, prior / "run.json", prior / "screening.csv",
             *predictions.values()]
    sources = [Path(sys.modules[name].__file__) for name in ("nyu_boundary_audit", "nyu_mirror_depth", "protocol", "calibration_models")]
    with run("nyu-mirror-area", Path(__file__), files, sources, SPEC) as (folder, cfg):
        bound = document(folder / "run.json")["input_sha256"]
        for name, digest in {**receipt["input_sha256"], **receipt["output_sha256"]}.items():
            if name in bound:
                assert bound[name] == digest
        table = []
        with h5py.File(DATA, "r") as data:
            for i in ids:
                mapping = models[str(folds[i])]["risk_strict"]
                table.extend(replay_row(data, i, mapping, predictions, (baseline[i], strict[i]), i in screened, settings, groups[i]))
        dev_core.csvout(folder / "image-contributions.csv", table)
        dev_core.dump(folder / "result.json", dict(development_images=len(ids), development_scenes=len(set(groups.values())),
                      whole_image_scores_replayed=len(labelled), domains=summarize(table),
                      scope="Class 122 semantic annotations, official filled-depth references and official valid crop. "
                            "The screened-core view is restricted to the largest qualifying component with a six-pixel erosion."))


if __name__ == "__main__":
    main()
