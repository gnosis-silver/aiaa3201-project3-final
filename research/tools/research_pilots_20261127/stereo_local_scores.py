"""Score the fixed-support stereo rematches from archived disparities on CPU."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


STAGE = "stereo-local-resolution"
SPEC = Path(__file__).with_name("stereo_local_spec.json")
VARIANTS = ("quarter", "full_native", "shared_crop", "split_crop")


def doc(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def allowed(disparity, offset):
    return np.isfinite(disparity) & (disparity > 0) & (disparity + offset > 0)


def axis_depth(disp, focal_baseline, offset):
    shifted = disp.astype(float) + offset
    return np.divide(focal_baseline, shifted, out=np.full(shifted.shape, np.nan), where=shifted > 0)


def regions(depth, cfg):
    cuts = [0., *cfg["distance_boundaries_m"], np.inf]
    yield "all", np.ones_like(depth, dtype=bool)
    for lo, hi in zip(cuts[:-1], cuts[1:], strict=True):
        yield f"{lo:g}-{hi:g}m", (depth >= lo) & (depth < hi)


def compare_scene(values, info, cfg):
    step = cfg["mobile_scale"]
    expected_shape = info["native_height"] // step, info["strip_width_native"] // step
    assert all(val.shape == expected_shape for val in values.values())
    visible, outside, ambiguous = (values[k] for k in ("visible", "outside", "inside_unconfirmed"))
    assert ((visible.astype(np.uint8) + outside + ambiguous) <= 1).all()
    scale, offset = info["focal_baseline_quarter_m_px"], info["doffs_quarter_px"]
    output = {name: allowed(values[name], offset) for name in VARIANTS}
    base = output["quarter"]
    qualify = output["full_native"]
    actual = np.where(visible, axis_depth(values["reference"], scale, offset), np.nan)
    assert np.isfinite(actual[visible]).all() and (actual[visible] > 0).all()
    archive_support = base & qualify & visible
    rows, shifts = [], []
    original_depth = axis_depth(values["quarter"], scale, offset)
    original_errors = 100 * abs(original_depth - actual)
    for name in VARIANTS:
        replace = base & output[name] if name != "quarter" else np.zeros_like(base)
        blend = np.where(replace, values[name], values["quarter"])
        np.testing.assert_array_equal(allowed(blend, offset), base)
        change = 100 * abs(axis_depth(blend, scale, offset) - actual)
        for domain, fixed in (("quarter_support", base), ("archived_common_visible", archive_support)):
            for band, zone in regions(actual, cfg):
                points = fixed & zone
                known = points & visible
                count = int(known.sum())
                error = change[known]
                metrics = dict(outputs=int(points.sum()), visible_outputs=count, outside_outputs=int((points & outside).sum()),
                               ambiguous_outputs=int((points & ambiguous).sum()), replacements=int((replace & points).sum()),
                               mean_absolute_cm=float(error.mean()) if count else None,
                               p90_absolute_cm=float(np.quantile(error, .9)) if count else None)
                for cm in cfg["depth_tolerance_cm"]:
                    first, last = original_errors[known] <= cm, error <= cm
                    metrics[f"good_{cm}cm"] = int(last.sum())
                    metrics[f"fixed_{cm}cm"] = int((last & ~first).sum())
                    metrics[f"broken_{cm}cm"] = int((first & ~last).sum())
                rows.append(dict(scene=info["scene"], domain=domain, band=band, variant=name, **metrics))
        if name in VARIANTS[2:]:
            native_at_base = base & qualify
            both = native_at_base & replace
            difference = abs(values[name][both].astype(float) - values["full_native"][both])
            shifts.append(dict(scene=info["scene"], variant=name, original_outputs=int(base.sum()),
                               full_replacements=int(native_at_base.sum()), local_replacements=int(replace.sum()),
                               lost_replacements=int((native_at_base & ~replace).sum()), new_replacements=int((replace & ~qualify).sum()),
                               common_native=int(both.sum()), exact_disparity=int((difference == 0).sum()),
                               over_one_native_px=int((difference > 1./info["sampling_step"]).sum())))
    return rows, shifts


def score_totals(rows, cfg):
    groups = defaultdict(list)
    for row in rows:
        groups[row["domain"], row["band"], row["variant"]].append(row)
    totals = []
    for (domain, band, variant), group in groups.items():
        fields = [k for k, value in group[0].items() if isinstance(value, int)]
        sums = {key: sum(row[key] for row in group) for key in fields}
        paired = [row for row in group if row["visible_outputs"]]
        for cm in cfg["depth_tolerance_cm"]:
            good = f"good_{cm}cm"
            sums[f"rate_{cm}cm"] = (float(sums[good] / sums["visible_outputs"]) if paired else None)
            sums[f"scene_mean_rate_{cm}cm"] = (float(np.mean([r[good] / r["visible_outputs"] for r in paired])) if paired else None)
        totals.append(dict(domain=domain, band=band, variant=variant, scored_scenes=len(paired), **sums))
    effects = []
    for (domain, band, variant), group in groups.items():
        if variant == "quarter":
            continue
        for control in VARIANTS[:1 if variant == "full_native" else 2]:
            previous = groups[domain, band, control]
            assert [r["scene"] for r in previous] == [r["scene"] for r in group]
            compare = []
            for a, b in zip(group, previous, strict=True):
                assert a["visible_outputs"] == b["visible_outputs"] and a["outputs"] == b["outputs"]
                if a["visible_outputs"]:
                    compare.append((a, b))
            rng = np.random.default_rng(cfg["bootstrap_seed"])
            for cm in cfg["depth_tolerance_cm"]:
                key = f"good_{cm}cm"
                n = len(compare)
                differences = np.array([(a[key] - b[key]) / a["visible_outputs"] for a, b in compare])
                if n:
                    draw = rng.integers(n, size=(cfg["bootstrap_repetitions"], n))
                    lower, upper = np.quantile(differences[draw].mean(axis=1), [.025, .975]).tolist()
                    mean = float(differences.mean())
                else:
                    lower = upper = mean = None
                effects.append(dict(domain=domain, band=band, variant=variant, control=control, tolerance_cm=cm, scored_scenes=n,
                                    pooled_gain=sum(a[key] - b[key] for a, b in compare), mean_paired_gain=mean,
                                    ci95_low=lower, ci95_high=upper, positive_scenes=int((differences > 0).sum()),
                                    negative_scenes=int((differences < 0).sum())))
    return totals, effects


def timings(path, metadata, cfg):
    trace, reports = defaultdict(list), []
    repetitions = defaultdict(list)
    for row in read_csv(path):
        name, variant, number = row["scene"], row["variant"], int(row["repetition"])
        trace[name, variant].append(float(row["matching_ms"]))
        repetitions[name, number].append((int(row["order_in_repetition"]), variant))
    patterns = {(scene["scene"], i) for scene in metadata for i in range(1, cfg["timed_repetitions"]+1)}
    assert repetitions.keys() == patterns
    for rep in repetitions.values():
        assert {k for _, k in rep} == set(VARIANTS[1:]) and sorted(p for p, _ in rep) == [1, 2, 3]
    for scene in metadata:
        name = scene["scene"]
        base = np.median(trace[name, "full_native"])
        for crop in scene["crops"]:
            arm = crop["variant"]
            data = np.array(trace[name, arm])
            assert len(data) == cfg["timed_repetitions"] and (data > 0).all() and np.isfinite(data).all()
            lo, mid, hi = np.quantile(data, [.25, .5, .75])
            reports.append(dict(scene=name, **crop, median_ms=float(mid), p25_ms=float(lo), p75_ms=float(hi),
                                fraction_of_full_time=float(mid / base)))
    total = sum(row["median_ms"] for row in reports if row["variant"] == "full_native")
    pix = sum(row["padded_input_pixels"] for row in reports if row["variant"] == "full_native")
    result = []
    for arm in VARIANTS[1:]:
        measures = [r for r in reports if r["variant"] == arm]
        sum_ms = sum(x["median_ms"] for x in measures)
        result.append(dict(variant=arm, median_scene_ms=float(np.median([x["median_ms"] for x in measures])),
                           summed_scene_medians_ms=sum_ms, fraction_of_full_time=sum_ms / total,
                           padded_input_fraction=sum(x["padded_input_pixels"] for x in measures) / pix,
                           median_scene_time_fraction=float(np.median([r["fraction_of_full_time"] for r in measures]))))
    return reports, result


def check_historical(rows, prior, cfg):
    past = read_csv(prior)
    main = {(r["scene"], r["variant"]): r for r in rows if r["domain"] == "quarter_support" and r["band"] == "all"}
    assert len(past) == len(main) // len(VARIANTS)
    for item in past:
        before, after = (main[item["scene"], key] for key in VARIANTS[:2])
        assert before["outputs"] == after["outputs"] == int(item["outputs"])
        assert before["visible_outputs"] == int(item["visible"]) and before["outside_outputs"] == int(item["outside"])
        assert after["replacements"] == int(item["both_output"])
        for cm in cfg["depth_tolerance_cm"]:
            assert before[f"good_{cm}cm"] == int(item[f"quarter_good_{cm}cm"])
            assert after[f"good_{cm}cm"] == int(item[f"mix_good_{cm}cm"])
            for key in ("fixed", "broken"):
                assert after[f"{key}_{cm}cm"] == int(item[f"{key}_{cm}cm"])


def plot(path, timing, totals, scene_scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    book = {(x["domain"], x["band"], x["variant"]): x for x in totals}
    rows = [book["quarter_support", "all", method] for method in VARIANTS]
    labels = ["Quarter", "Whole native", "Shared crop", "Separate crops"]
    colors = ["#8a949c", "#285f79", "#28806e", "#a66940"]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(2, 2, figsize=(11.6, 7.9), layout="constrained")
    for j, (region, xlabel) in enumerate((("quarter_support", "Original output positions"),
                                          ("archived_common_visible", "Original and whole-native overlap"))):
        chart = ax[0, j]
        vals = [100*book[region, "all", arm]["rate_5cm"] for arm in VARIANTS]
        chart.bar(x, vals, color=colors)
        chart.set(title=xlabel, ylabel="Within 5 cm (% of visible outputs)", ylim=(0, max(vals)*1.17), xticks=x, xticklabels=labels)
        chart.bar_label(chart.containers[0], fmt="%.2f", padding=3, fontsize=9)
    t = [row["fraction_of_full_time"]*100 for row in timing]
    area = [row["padded_input_fraction"]*100 for row in timing]
    k = np.arange(len(t))
    ax[1, 0].bar(k-.17, t, .32, color=colors[1:], label="Measured wall time")
    ax[1, 0].bar(k+.17, area, .32, color=colors[1:], alpha=.45, label="Padded input area")
    ax[1, 0].set(title="Extra native matching work", ylabel="Whole-image run = 100%", xticks=k, xticklabels=labels[1:], ylim=(0, 117))
    ax[1, 0].legend(frameon=False, fontsize=8, loc="upper right")
    scores = {(r["scene"], r["variant"]): r for r in scene_scores if r["domain"] == "quarter_support" and r["band"] == "all"}
    scenes = [scene for scene, arm in scores if arm == "quarter" and scores[scene, arm]["visible_outputs"]]
    rx = np.arange(len(scenes))
    for j, arm in enumerate(VARIANTS[2:]):
        difference = [scores[scene, arm]["good_5cm"] - scores[scene, "full_native"]["good_5cm"] for scene in scenes]
        ax[1, 1].bar(rx+(j-.5)*.35, difference, .33, color=colors[j+2], label=labels[j+2])
    ax[1, 1].axhline(0, color="#525a61", linewidth=.8)
    ax[1, 1].set(title="Local vs whole native by scene", ylabel="Difference in points within 5 cm", xticks=rx, xticklabels=scenes)
    ax[1, 1].tick_params(axis="x", labelrotation=32, labelsize=8)
    ax[1, 1].legend(frameon=False, fontsize=8)
    for chart in ax.flat:
        chart.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def write_scores(source, output, cfg, prior_mix=None):
    settings = doc(source / "scenes.json")
    scene_scores, shifts = [], []
    with np.load(source / "matches.npz", allow_pickle=False) as archive:
        for info in settings["scenes"]:
            name = info["scene"]
            fields = (*VARIANTS, "reference", "visible", "outside", "inside_unconfirmed")
            scores, delta = compare_scene({f: archive[f"{name}__{f}"] for f in fields}, info, cfg)
            scene_scores.extend(scores)
            shifts.extend(delta)
    if prior_mix is not None:
        check_historical(scene_scores, prior_mix, cfg)
    totals, effects = score_totals(scene_scores, cfg)
    per_scene, timing = timings(source / "timings.csv", settings["scenes"], cfg)
    for name, rows in (("by-scene", scene_scores), ("paired", effects), ("native-overlap", shifts), ("timing-by-scene", per_scene)):
        write_csv(output / f"{name}.csv", rows)
    result = dict(scenes=len(settings["scenes"]), scoring_rows=len(scene_scores), timed_runs=len(per_scene) * cfg["timed_repetitions"],
                  metrics=totals, paired=effects, timing=timing)
    (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    plot(output / "local-stereo.png", timing, totals, scene_scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = doc(args.run / "run.json")
    assert receipt["stage"] == STAGE and receipt["status"] == "completed"
    for name, want in receipt["output_sha256"].items():
        assert digest(args.run / Path(name).name) == want, name
    for code in (SPEC, Path(__file__).resolve()):
        key = code.relative_to(SPEC.resolve().parents[2]).as_posix()
        assert digest(code) == receipt["source_sha256"][key], key
    args.output.mkdir(parents=True, exist_ok=False)
    write_scores(args.run, args.output, doc(SPEC)[STAGE])


if __name__ == "__main__":
    main()
