"""Score the sparse-label LoRA comparison from published held-out depth samples."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "part3_development"))
from depth_curve import sample_apply


STAGE = "nyu-lora"
SPEC = Path(__file__).with_name("nyu_lora_spec.json")
METHODS = ("raw", "few_scale", "few_curve", "strict003", "lora")
BANDS = ("all", "under_2", "2_to_4", "4_plus", "4_to_6", "6_plus")
METRICS = ("absrel", "signed", "rmse", "delta1")


def doc(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def band_masks(truth, cfg):
    near, far, end = cfg["distance_boundaries_m"]
    return (np.ones(len(truth), bool), truth < near, (truth >= near) & (truth < far),
            truth >= far, (truth >= far) & (truth < end), truth >= end)


def per_image(folder, plan, fitted, cfg):
    rows = []
    for item in plan:
        fold = item["fold"]
        with np.load(folder / f"evaluation-fold-{fold}.npz", allow_pickle=False) as pack:
            ids, truth, raw, strict, lora = (pack[key] for key in ("ids", "truth", "raw", "strict003", "lora"))
        np.testing.assert_array_equal(ids, item["held_ids"])
        assert truth.shape == raw.shape == strict.shape == lora.shape == (len(ids), cfg["scoring_points_per_image"])
        assert np.isfinite(truth).all() and (truth >= .001).all() and (truth <= 10).all()
        assert all(np.isfinite(p).all() and (p > 0).all() for p in (raw, strict, lora))
        controls = fitted[str(fold)]
        predictions = [raw, sample_apply(raw, controls["scale"]), sample_apply(raw, controls["curve"]), strict, lora]
        values = np.stack([np.clip(p, .001, 10.).astype(float) for p in predictions], axis=1)
        for image_id, scene, g, p in zip(ids, item["held_scenes"], truth.astype(float), values, strict=True):
            for band, mask in zip(BANDS, band_masks(g, cfg), strict=True):
                ref, estimate = g[mask], p[:, mask]
                if len(ref):
                    ratio = estimate / ref
                    stats = (abs(ratio-1).mean(1), (ratio-1).mean(1),
                             np.sqrt(np.square(estimate-ref).mean(1)), (np.maximum(ratio,1/ratio)<1.25).mean(1))
                else:
                    stats = [[None]*len(METHODS)]*len(METRICS)
                for name, scores in zip(METHODS, zip(*stats, strict=True), strict=True):
                    rows.append(dict(fold=fold, id=int(image_id), scene=scene, method=name, band=band, pixels=int(mask.sum()),
                                     **{k: float(v) if v is not None else None for k,v in zip(METRICS,scores,strict=True)}))
    return rows


def group_mean(members, key):
    data = [r[key] for r in members if r[key] is not None]
    return float(np.mean(data)) if data else None


def summarize(rows, cfg):
    scene_rows = []
    groups = defaultdict(list)
    for row in rows:
        groups[row["fold"],row["scene"],row["band"],row["method"]].append(row)
    for (fold,scene,band,method), members in sorted(groups.items()):
        live = [r for r in members if r["pixels"]]
        scene_rows.append(dict(fold=fold, scene=scene, band=band, method=method, images=len(live),
                               pixels=sum(r["pixels"] for r in live), **{k:group_mean(live,k) for k in METRICS}))
    result, by_fold, paired = [], [], []
    scene_groups = defaultdict(list)
    base = {(r["scene"],r["band"]):r for r in scene_rows if r["method"] == "raw"}
    by_image = {(r["id"],r["method"]):r["absrel"] for r in rows if r["band"] == "all"}
    for r in scene_rows:
        scene_groups[r["band"],r["method"]].append(r)
    for band in BANDS:
        for method in METHODS:
            group = scene_groups[band,method]
            active = [x for x in group if x["images"]]
            item = dict(band=band,method=method,scenes=len(active),images=sum(r["images"] for r in active),
                        pixels=sum(r["pixels"] for r in active), **{k:group_mean(active,k) for k in METRICS})
            for fold in sorted({r["fold"] for r in active}):
                same = [r for r in active if r["fold"] == fold]
                by_fold.append(dict(fold=fold, band=band, method=method, scenes=len(same), images=sum(r["images"] for r in same),
                                    **{k:group_mean(same,k) for k in METRICS}))
            if band == "all":
                delta = np.array([v-by_image[i,"raw"] for (i,m),v in by_image.items() if m == method])
                scene_delta = np.array([r["absrel"]-base[r["scene"],band]["absrel"] for r in active])
                rule = cfg["major_regression_absrel"]
                item.update(better_images=int((delta<0).sum()), worse_images=int((delta>0).sum()),
                            large_regression_images=int((delta>rule).sum()), large_regression_scenes=int((scene_delta>rule).sum()),
                            p95_image_change=float(np.quantile(delta,.95)))
            result.append(item)
        tests = [(source, "lora") for source in METHODS[:-1]]
        tests.append(("raw","few_curve"))
        reference = [{r["scene"]:r["absrel"] for r in scene_groups[band,m] if r["images"]} for m in METHODS]
        score_book = dict(zip(METHODS,reference,strict=True))
        for first, second in tests:
            left,right = (score_book[m] for m in (first,second))
            assert left and left.keys() == right.keys()
            delta = np.array([right[k]-left[k] for k in sorted(left)])
            rng = np.random.default_rng(cfg["bootstrap_seed"])
            draw = rng.integers(0,len(delta),(cfg["bootstrap_repetitions"],len(delta)))
            lo,hi = np.quantile(delta[draw].mean(axis=1),(.025,.975))
            paired.append(dict(band=band,baseline=first,method=second,scenes=len(delta),mean_change=float(delta.mean()),
                               ci95_low=float(lo),ci95_high=float(hi),better_scenes=int((delta<0).sum()),worse_scenes=int((delta>0).sum())))
    return scene_rows, by_fold, result, paired


def draw(path, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("Raw", "Scale", "Monotone curve", "strict003", "LoRA")
    colors = ("#8a929a", "#af8b5e", "#af6746", "#597692", "#197c71")
    book = {(r["method"],r["band"]):r for r in summary}
    fig, axes = plt.subplots(2,2,figsize=(10.5,7),layout="constrained")
    scenes = [("all","All measured ranges"),("4_to_6","4 to <6 m"),("6_plus","6 m and farther")]
    positions = np.arange(len(METHODS))
    for ax,(band,title) in zip(list(axes.flat)[:3],scenes,strict=True):
        bars = [100*book[m,band]["absrel"] for m in METHODS]
        ax.bar(positions,bars,color=colors,width=.64)
        for i,val in enumerate(bars):
            ax.text(i,val + max(bars)*.026,f"{val:.2f}",ha="center",fontsize=9)
        ax.set(title=title,ylabel="Scene-average AbsRel (%)",xticks=positions,xticklabels=labels,ylim=(0,max(bars)*1.17))
        ax.tick_params(axis="x",labelsize=8.5)
    harm = [book[m,"all"]["large_regression_images"] for m in METHODS]
    axes[1,1].bar(positions,harm,color=colors,width=.64)
    axes[1,1].set(title="Images with accuracy loss",ylabel="Images with >2 pp more AbsRel",
                  xticks=positions,xticklabels=labels,ylim=(0,max(max(harm)*1.15,1.)))
    axes[1,1].tick_params(axis="x",labelsize=8.5)
    for i,v in enumerate(harm):
        axes[1,1].text(i,v+max(harm)*.025,str(v),ha="center",fontsize=9)
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(path,dpi=160)
    plt.close(fig)


def write_scores(source, output, cfg):
    plan = doc(source / "label-plan.json")
    fits = doc(source / "output-fits.json")
    rows = per_image(source,plan,fits,cfg)
    scene, folds, totals, paired = summarize(rows,cfg)
    for name,values in (("per-image",rows),("by-scene",scene),("by-fold",folds),("paired",paired)):
        write_csv(output / f"{name}.csv",values)
    draw(output/"lora-evaluation.png",totals)
    result = dict(holdout_images=sum(len(fold["held_ids"]) for fold in plan),
                  holdout_scenes=len({s for fold in plan for s in fold["held_scenes"]}),
                  image_score_rows=len(rows), scene_score_rows=len(scene), summary=totals, paired=paired)
    (output/"result.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run = doc(args.run/"run.json")
    assert run["stage"] == STAGE and run["status"] == "completed"
    for relative, expected in run["output_sha256"].items():
        assert hashlib.sha256((args.run/Path(relative).name).read_bytes()).hexdigest() == expected, relative
    for file in (SPEC,Path(__file__)):
        relative = file.relative_to(SPEC.resolve().parents[2]).as_posix()
        assert hashlib.sha256(file.read_bytes()).hexdigest() == run["source_sha256"][relative], relative
    args.output.mkdir(parents=True,exist_ok=False)
    write_scores(args.run,args.output,doc(SPEC)[STAGE])


if __name__ == "__main__":
    main()
