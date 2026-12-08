"""Try adding predicted far-depth coverage at the same label budget and in the same scenes."""

from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np

from pilot_io import ROOT, dev_core, document, run
from nyu_label_budget import CACHE, CACHE_RECEIPT, CURVE_SPEC, METRICS, OLD, OLD_INPUTS, SPEC as BUDGET_SPEC, run_draw


STAGE = "nyu-label-far"
SPEC = Path(__file__).with_name("nyu_label_far_spec.json")
OUT = ROOT / "outputs/part3/research-pilots-20261127"
FEATURES = OLD / "calibration-data-001/features.npz"
ARMS = ("original", "random_replacements", "far_replacements")


def alternate_views(original, scenes, members, far_fraction, cfg, rng):
    changes = []
    for slot, index in enumerate(original):
        alternatives = members[scenes[index]]
        alternatives = alternatives[alternatives != index]
        best = alternatives[np.argmax(far_fraction[alternatives])]
        gain = far_fraction[best] - far_fraction[index]
        if gain > 0:
            changes.append((gain, slot, best, alternatives))
    changes.sort(key=lambda row: (-row[0], row[1]))
    target, random = original.copy(), original.copy()
    for _, slot, best, options in changes[:cfg["max_replacements"]]:
        target[slot] = best
        random[slot] = rng.choice(options)
    changed = np.flatnonzero(target != original)
    assert np.array_equal(changed, np.flatnonzero(random != original))
    assert np.array_equal(scenes[original], scenes[target]) and np.array_equal(scenes[target], scenes[random])
    return {"random_replacements": random, "far_replacements": target}, changed


def summarize(scores, selections):
    draw_scores = defaultdict(list)
    for row in scores:
        draw_scores[row["allocation"], row["family"], int(row["draw"])].append(row)
    totals, means = [], {}
    for (arm, family, draw), rows in draw_scores.items():
        assert len(rows) == len({r["scene"] for r in rows}) == 249
        values = {key: float(np.mean([float(r[key]) for r in rows if r[key] is not None and r[key] != ""])) for key in METRICS}
        totals.append(dict(allocation=arm, family=family, draw=draw, **values))
        means.setdefault(family, {}).setdefault(arm, []).append((draw, *values.values()))
    comparisons = {}
    for family, values in means.items():
        scores_by_arm = {name: np.array(sorted(arm))[:, 1:] for name, arm in values.items()}
        comparisons[family] = {name: dict(zip(METRICS, values.mean(axis=0), strict=True)) for name, values in scores_by_arm.items()}
        for name in ("original", "random_replacements"):
            delta = scores_by_arm["far_replacements"] - scores_by_arm[name]
            comparisons[family][f"far_minus_{name}"] = dict(mean=dict(zip(METRICS, delta.mean(axis=0), strict=True)),
                   lower_far_error_draws=int((delta[:, 1] < 0).sum()), lower_overall_error_draws=int((delta[:, 0] < 0).sum()))
    shares = {arm: {key: float(np.mean([r[arm][key] for r in selections]))
                    for key in ("predicted_far_share", "training_reference_far_share")} for arm in ARMS}
    return totals, comparisons, shares


def main():
    setup = document(SPEC)[STAGE]
    source = OUT / f"nyu-label-budget-{setup['source_attempt']:03d}"
    parameters = document(CURVE_SPEC)["camera-overlap"]["curve"]
    config = document(BUDGET_SPEC)["nyu-label-budget"]
    feature_record = document(FEATURES.with_name("result.json"))
    artifacts = [source / name for name in ("selections.json", "scene-scores.csv")]
    refs = [source / "run.json", *artifacts, CACHE, CACHE_RECEIPT, OLD_INPUTS, FEATURES, FEATURES.with_name("result.json")]
    deps = [CURVE_SPEC, BUDGET_SPEC, *[Path(sys.modules[name].__file__) for name in ("depth_curve", "nyu_label_budget")]]
    with run(STAGE, Path(__file__), refs, deps, SPEC) as (folder, cfg):
        receipt = document(folder / "run.json")["input_sha256"]
        previous = document(source / "run.json")
        assert previous["status"] == "completed" and feature_record["GT_mask_used"] is False
        for path in artifacts:
            key = path.relative_to(ROOT).as_posix()
            assert receipt[key] == previous["output_sha256"][key]
        assert receipt[FEATURES.relative_to(ROOT).as_posix()] == document(CACHE_RECEIPT)["source_features_sha256"]
        assert receipt[CACHE.relative_to(ROOT).as_posix()] == document(CACHE_RECEIPT)["source_samples_sha256"]
        indexed = document(OLD_INPUTS)
        with np.load(CACHE, allow_pickle=False) as sample, np.load(FEATURES, allow_pickle=False) as features:
            p, g, ids, folds = (sample[k] for k in ("p", "g", "ids", "fold"))
            assert np.array_equal(ids, features["ids"])
            far_fraction = features["x"][:, feature_record["feature_names"].index("fraction_gt4")]
        positions = {i: index for index, i in enumerate(ids)}
        scenes = np.array([indexed["group_by_id"][str(i)] for i in ids])
        inputs = [r for r in document(artifacts[0]) if r["budget"] == cfg["labeled_images"]]
        with artifacts[1].open(encoding="utf-8", newline="") as stream:
            scores = [dict(row, allocation="original") for row in csv.DictReader(stream)
                      if int(row["budget"]) == cfg["labeled_images"] and row["allocation"] == "one_per_scene"]
        rng = np.random.default_rng(cfg["seed"])
        selections, fits = [], []
        for fold in range(5):
            held = np.flatnonzero(folds == fold)
            partition = {scene: np.flatnonzero(scenes[held] == scene) for scene in sorted(set(scenes[held]))}
            members = {scene: np.flatnonzero((scenes == scene) & (folds != fold)) for scene in set(scenes[folds != fold])}
            raw = np.mean(abs(np.clip(p[held], .001, 10).astype(np.float32) / g[held] - 1), axis=1)
            for row in (item for item in inputs if item["fold"] == fold):
                original = np.array([positions[i] for i in row["one_per_scene"]])
                alternatives, changes = alternate_views(original, scenes, members, far_fraction, cfg, rng)
                for arm, indices in alternatives.items():
                    header = dict(fold=fold, draw=row["draw"], budget=row["budget"], allocation=arm)
                    assert (folds[indices] != fold).all()
                    points, fit = run_draw(p, g, indices, held, partition, parameters, header, config, raw)
                    fits.append(fit)
                    scores.extend(points)
                px = config["training_pixels_per_image"]
                selected = {arm: dict(ids=ids[v].tolist(), predicted_far_share=float(far_fraction[v].mean()),
                                      training_reference_far_share=float(np.mean(g[v, :px] >= 4)))
                            for arm, v in {"original": original, **alternatives}.items()}
                selections.append(dict(fold=fold, draw=row["draw"], replacements=len(changes), **selected))
            print(f"Fold {fold}: {len(partition)} held-out scenes", flush=True)
        draw_scores, comparisons, shares = summarize(scores, selections)
        assert all(fit["optimizer_success"] for fit in fits)
        dev_core.dump(folder / "selections.json", selections)
        dev_core.dump(folder / "fits.json", fits)
        dev_core.csvout(folder / "draw-scores.csv", draw_scores)
        dev_core.dump(folder / "result.json", dict(protocol=cfg["protocol"], paired_selections=len(selections),
                      average_replacements=float(np.mean([r["replacements"] for r in selections])),
                      draws=len(draw_scores), depth_coverage=shares, results=comparisons))


if __name__ == "__main__":
    main()
