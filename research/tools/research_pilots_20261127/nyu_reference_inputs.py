"""Recover the fixed LoRA scoring coordinates and read the official projected sensor depth."""

from pathlib import Path

import h5py
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from protocol import CI, DATA, OLD_INPUTS, array_digest
from nyu_reference_scores import SPEC, STAGE, write_scores


HERE = Path(__file__).resolve().parent
OUT = ROOT / "outputs/part3/research-pilots-20261127"


def collect(folder, previous, manifest, cfg):
    ids = manifest["development_ids"]
    dev_core.legacy.assert_development(ids)
    assert len(set(ids)) == len(ids) == 795
    positions = {image: j for j, image in enumerate(ids)}
    plan = document(previous / "label-plan.json")
    lora = document(HERE / "nyu_lora_spec.json")["nyu-lora"]
    points = lora["scoring_points_per_image"]
    folds = {}
    for item in plan:
        fold = item["fold"]
        with np.load(previous / f"evaluation-fold-{fold}.npz", allow_pickle=False) as parent:
            array_ids, reference = parent["ids"], parent["truth"]
        np.testing.assert_equal(array_ids, item["held_ids"])
        assert len(array_ids) == 159 and reference.shape == (len(array_ids), points)
        assert all(fold == manifest["fold_by_id"][str(i)] for i in array_ids)
        assert [manifest["group_by_id"][str(i)] for i in array_ids] == item["held_scenes"]
        folds[fold] = (array_ids, reference)
    truth = np.empty((len(ids), points), np.float32)
    assigned = set()
    for images, reference in folds.values():
        assert assigned.isdisjoint(images)
        assigned.update(images.tolist())
        truth[[positions[i] for i in images]] = reference
    assert assigned == set(ids)

    rng = np.random.default_rng(dev_core.SEED + 1)
    flat = np.empty(truth.shape, dtype=np.int32)
    sensor = np.empty_like(truth)
    with h5py.File(DATA, "r") as source:
        for index, image in enumerate(ids):
            filled = source["depths"][image].T[CI].astype(np.float32).ravel()
            eligible = np.flatnonzero(dev_core.valid_gt(filled))
            selected = rng.choice(len(eligible), points, replace=len(eligible) < points)
            pixels = eligible[selected]
            np.testing.assert_array_equal(filled[pixels], truth[index])
            flat[index] = pixels
            sensor[index] = source["rawDepths"][image].T[CI].astype(np.float32).ravel()[pixels]
    with np.load(previous / "training-labels.npz", allow_pickle=False) as training:
        label_count = lora["training_points_per_image"]
        for fold, images in enumerate(training["ids"]):
            selection = [positions[i] for i in images]
            np.testing.assert_equal(flat[selection, :label_count], training["flat_indices"][fold])

    coordinate_sha = {}
    for fold, (images, reference) in folds.items():
        selection = [positions[i] for i in images]
        coordinate_sha[str(fold)] = array_digest(flat[selection])
        np.savez_compressed(folder / f"sensor-fold-{fold}.npz", ids=images, sensor=sensor[selection])
    dev_core.dump(folder / "source.json", dict(parent_run=previous.relative_to(ROOT).as_posix(), images=len(ids),
                  points_per_image=points, source_dataset=DATA.relative_to(ROOT).as_posix(),
                  field="rawDepths", crop=[CI[0].start, CI[0].stop, CI[1].start, CI[1].stop],
                  coordinate_seed=dev_core.SEED + 1, coordinate_sha256_by_fold=coordinate_sha,
                  checked_training_coordinates=len(plan) * lora["training_images_per_fold"] * label_count,
                  minimum_points_per_side=cfg["minimum_points_per_side"]))


def main():
    cfg = document(SPEC)[STAGE]
    previous = OUT / f"nyu-lora-{cfg['parent_attempt']:03d}"
    names = ["label-plan.json", "output-fits.json", "training-labels.npz", "per-image.csv"]
    names.extend(f"evaluation-fold-{fold}.npz" for fold in range(5))
    source = [DATA, dev_core.legacy.SPLITS, OLD_INPUTS, previous / "run.json", *(previous / name for name in names)]
    dependencies = [HERE / name for name in ("nyu_reference_scores.py", "nyu_lora_scores.py", "nyu_lora_spec.json")]
    dependencies.extend((ROOT / "tools/part3_development/dev_core.py", ROOT / "tools/part3_development/depth_curve.py",
                         ROOT / "tools/research_20261118/protocol.py", Path(dev_core.legacy.__file__)))
    with run(STAGE, Path(__file__), source, dependencies, SPEC) as (folder, cfg):
        receipt = document(folder / "run.json")
        manifest, parent = document(OLD_INPUTS), document(previous / "run.json")
        assert parent["stage"] == "nyu-lora" and parent["status"] == "completed"
        assert receipt["input_sha256"][DATA.relative_to(ROOT).as_posix()] == manifest["data_sha256"]
        assert receipt["input_sha256"][dev_core.legacy.SPLITS.relative_to(ROOT).as_posix()] == manifest["split_sha256"]
        for name in names:
            path = (previous / name).relative_to(ROOT).as_posix()
            assert receipt["input_sha256"][path] == parent["output_sha256"][path]
        for name in ("nyu_lora_scores.py", "nyu_lora_spec.json"):
            path = (HERE / name).relative_to(ROOT).as_posix()
            assert receipt["source_sha256"][path] == parent["source_sha256"][path]
        collect(folder, previous, manifest, cfg)
        write_scores(folder, previous, folder, cfg)


if __name__ == "__main__":
    main()
