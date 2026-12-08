"""Compare equally sized depth edits from smoothing, self-guidance and RGB luminance."""

from collections import defaultdict
from itertools import product
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np

from pilot_io import ROOT, TOOLS, dev_core, document, run
from protocol import CI, DATA, DEVELOPMENT, OLD_INPUTS
from nyu_boundary_audit import adjacent, dilate, field, log_depth, pixels

sys.path.insert(0, str(TOOLS / "part3"))
from local_pilots import guided


STAGE = "nyu-guidance"
OUT = ROOT / "outputs/part3/research-pilots-20261127"
SPEC = Path(__file__).with_name("nyu_guidance_spec.json")
SCALE_RUN = OUT / "nyu-resolution-scale-001"
ROSTER = SCALE_RUN / "frozen-scale.json"
ROSTER_QA = OUT / "nyu-resolution-scale-verification-001.json"
ARMS = ("original", "smooth", "depth", "rgb_luma")
PAIRS = (("smooth", "original"), ("depth", "original"), ("rgb_luma", "original"),
         ("rgb_luma", "smooth"), ("rgb_luma", "depth"))
TRUE_REGIONS = ("true", "true_color", "true_low_contrast")
FLAT_REGIONS = ("flat_texture", "flat_plain")
TRUE_SCORES = ("found", "exact", "gained", "lost", "closer", "farther", "jump_error_sum")
FLAT_SCORES = ("edge_10", "added_10", "removed_10", "edge_05", "added_05", "removed_05", "gradient_sum")


def roster():
    frozen, source = document(ROSTER), document(OLD_INPUTS)
    rows = [dict(id=r["image_id"], scene=r["scene"], fold=r["fold"], cohort=group)
            for group, records in (("previous80", frozen["fit_scenes"]), ("holdout169", frozen["holdout"]))
            for r in records]
    assert len(rows) == len({r["id"] for r in rows}) == len({r["scene"] for r in rows}) == 249
    assert sum(r["cohort"] == "holdout169" for r in rows) == 169
    dev_core.legacy.assert_development([r["id"] for r in rows])
    for r in rows:
        key = str(r["id"])
        assert (r["scene"], r["fold"]) == (source["group_by_id"][key], int(source["fold_by_id"][key]))
    return sorted(rows, key=lambda r: r["id"]), source


def input_paths(rows):
    predictions = {r["id"]: DEVELOPMENT / "raw_predictions" / f"{r['id']:04d}.npy" for r in rows}
    return predictions, [DATA, dev_core.legacy.SPLITS, OLD_INPUTS, ROSTER, ROSTER_QA,
                         SCALE_RUN / "run.json", *predictions.values()]


def check_input_bindings(bound, source, predictions):
    def recorded(path):
        return bound[path.relative_to(ROOT).as_posix()]

    qa = document(ROSTER_QA)
    prior = document(SCALE_RUN / "run.json")
    assert qa["status"] == "verified" and prior["status"] == "completed"
    assert recorded(SCALE_RUN / "run.json") == qa["receipt_sha256"]
    assert recorded(ROSTER) == prior["output_sha256"][ROSTER.relative_to(ROOT).as_posix()]
    assert recorded(DATA) == source["data_sha256"]
    assert recorded(dev_core.legacy.SPLITS) == source["split_sha256"]
    assert all(recorded(path) == source["prediction_sha256"][str(i)] for i, path in predictions.items())


def grayscale(rgb):
    return cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255


def read_image(source, image_id):
    truth, sensor = (source[name][image_id].T[CI] for name in ("depths", "rawDepths"))
    gray = grayscale(source["images"][image_id].transpose(2, 1, 0))
    prediction = np.clip(dev_core.legacy.pred(image_id), .001, 10.)
    return gray, prediction, truth, sensor


def filter_outputs(prediction, gray, cfg):
    guides = {"smooth": np.zeros_like(gray), "depth": prediction / 10., "rgb_luma": gray}
    return {arm: np.clip(guided(guide, prediction, cfg["radius_px"], cfg["epsilon"]), .001, 10.)
            for arm, guide in guides.items()}


def matched_outputs(base, proposals, fraction):
    deltas = {arm: proposal - base for arm, proposal in proposals.items()}
    native = {arm: float(np.abs(delta).mean()) for arm, delta in deltas.items()}
    budget = min(native.values()) * fraction
    output, rows = {}, {}
    for arm, delta in deltas.items():
        weight = budget / native[arm] if native[arm] else 0.
        assert 0. <= weight <= 1.
        estimate = base + weight * delta
        actual = float(np.abs(estimate - base).mean())
        assert abs(actual - budget) < 1e-12
        output[arm] = estimate
        rows[arm] = dict(native=native[arm], target=budget, actual=actual, mix=weight,
                         pixels_over_1pct=int((np.abs(estimate - base) >= np.log(1.01)).sum()))
    return output, rows


def flat_surface(filled, sensor, good, cfg):
    radius = cfg["flat_radius_px"]
    window = np.ones((2 * radius + 1,) * 2, np.uint8)
    flat = cv2.erode(good.astype(np.uint8), window, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    for ref in (filled, sensor):
        sample = log_depth(ref, good).astype(np.float32)
        span = cv2.dilate(sample, window) - cv2.erode(sample, window)
        flat &= span <= np.log(cfg["flat_max_depth_ratio"])
    return flat


def regions(filled, sensor, gray, cfg):
    good = dev_core.valid_gt(filled) & dev_core.valid_gt(sensor)
    ref, direct = (field(depth, good) for depth in (filled, sensor))
    edge = np.log(cfg["edge_ratio"])
    true = [((a >= edge) & (b >= edge)).astype(np.int8) - ((a <= -edge) & (b <= -edge))
            for a, b in zip(ref, direct, strict=True)]
    contrast = [np.abs(b - a) >= cfg["rgb_jump"] for a, b in adjacent(gray)]
    near_color = [dilate(link, 2) for link in contrast]
    flat = flat_surface(filled, sensor, good, cfg)
    plain = flat & ~dilate(pixels(contrast, gray.shape), cfg["plain_exclusion_px"])
    texture = [a & b & rgb for (a, b), rgb in zip(adjacent(flat), contrast, strict=True)]
    return {"true": [a != 0 for a in true],
            "true_color": [(a != 0) & b for a, b in zip(true, near_color, strict=True)],
            "true_low_contrast": [(a != 0) & ~b for a, b in zip(true, near_color, strict=True)],
            "flat_texture": texture, "flat_plain": [a & b for a, b in adjacent(plain)]}, true, direct


def signed_distance(gradient, signs, limit):
    distances = np.full(gradient.shape, 3, dtype=np.uint8)
    for sign in (-1, 1):
        seen = gradient * sign >= limit
        allowed = signs == sign
        distances[allowed & dilate(seen, 2)] = 2
        distances[allowed & dilate(seen, 1)] = 1
        distances[allowed & seen] = 0
    return distances


def depth_gradients(logz):
    return [b - a for a, b in adjacent(logz)]


def edge_ledger(estimate, base, supports, signs, direct, base_distance, cfg):
    jump, weak = np.log([cfg["edge_ratio"], cfg["weak_edge_ratio"]])
    gradients = depth_gradients(estimate)
    distances = [signed_distance(gradient, label, jump) for gradient, label in zip(gradients, signs, strict=True)]
    rows = []
    for region, mask in supports.items():
        count = int(sum(a.sum() for a in mask))
        if region in TRUE_REGIONS:
            prior = np.concatenate([p[m] for p, m in zip(base_distance, mask, strict=True)])
            new = np.concatenate([q[m] for q, m in zip(distances, mask, strict=True)])
            kept = (prior < 3) & (new < 3)
            stats = dict(found=int((new < 3).sum()), exact=int((new == 0).sum()),
                         gained=int(((prior == 3) & (new < 3)).sum()), lost=int(((prior < 3) & (new == 3)).sum()),
                         closer=int((kept & (new < prior)).sum()), farther=int((kept & (new > prior)).sum()),
                         jump_error_sum=sum(np.abs(p[m] - d[m]).sum()
                                            for p, d, m in zip(gradients, direct, mask, strict=True)))
        else:
            prior = np.concatenate([np.abs(p[m]) for p, m in zip(base, mask, strict=True)])
            new = np.concatenate([np.abs(q[m]) for q, m in zip(gradients, mask, strict=True)])
            stats = dict(gradient_sum=new.sum())
            for suffix, threshold in (("10", jump), ("05", weak)):
                a, b = prior >= threshold, new >= threshold
                stats.update({f"edge_{suffix}": int(b.sum()), f"added_{suffix}": int((~a & b).sum()),
                              f"removed_{suffix}": int((a & ~b).sum())})
        rows.append(dict(region=region, links=count, **stats))
    return rows


def score_image(case, gray, prediction, truth, sensor, cfg):
    base = np.log(prediction[CI].astype(float))
    proposals = {arm: np.log(p[CI].astype(float)) for arm, p in filter_outputs(prediction, gray, cfg).items()}
    reference, signs, direct = regions(truth, sensor, gray[CI], cfg)
    gradients = depth_gradients(base)
    distance = [signed_distance(g, sign, np.log(cfg["edge_ratio"])) for g, sign in zip(gradients, signs, strict=True)]
    scores, budgets = [], []
    valid = dev_core.valid_gt(truth)
    for fraction in cfg["budget_fractions"]:
        maps, spent = matched_outputs(base, proposals, fraction)
        for arm, output in {"original": base, **maps}.items():
            key = dict(**case, arm=arm, fraction=fraction)
            scores.extend(dict(**key, **r) for r in edge_ledger(output, gradients, reference, signs, direct, distance, cfg))
            record = spent.get(arm, dict(native=0., target=0., actual=0., mix=0., pixels_over_1pct=0))
            budgets.append(dict(**key, **record, course_absrel=float(np.mean(np.abs(np.exp(output[valid]) / truth[valid] - 1.)))))
    return scores, budgets


def summarize(records, cfg):
    groups = defaultdict(lambda: defaultdict(list))
    for row in records:
        for replicate in ("all249", "holdout169") if row["cohort"] == "holdout169" else ("all249",):
            groups[replicate, row["fraction"], row["region"]][row["arm"]].append(row)
    methods, pairs = [], []
    for (cohort, fraction, region), group in groups.items():
        context = dict(cohort=cohort, fraction=fraction, region=region)
        metrics = TRUE_SCORES if region in TRUE_REGIONS else FLAT_SCORES
        support = np.array([r["links"] for r in group["original"]])
        keep = support >= cfg["minimum_links_per_scene"]
        n = int(keep.sum())
        rng = np.random.default_rng(cfg["bootstrap_seed"])
        draw = rng.integers(n, size=(cfg["bootstrap_repetitions"], n)) if n >= 5 else None
        for metric in metrics:
            values = {}
            for arm in ARMS:
                assert [r["id"] for r in group[arm]] == [r["id"] for r in group["original"]]
                numerator = np.array([r[metric] for r in group[arm]])
                values[arm] = numerator[keep] / support[keep]
                methods.append(dict(**context, arm=arm, metric=metric, scenes=n, links=int(support[keep].sum()),
                                    total=float(numerator[keep].sum()), scene_mean=float(values[arm].mean()) if n else None))
            for a, b in PAIRS:
                delta = values[a] - values[b]
                lo, hi = np.quantile(delta[draw].mean(axis=1), (.025, .975)) if draw is not None else (None, None)
                pairs.append(dict(**context, arm=a, control=b, metric=metric, scenes=n,
                                  mean_delta=float(delta.mean()) if n else None, ci_low=lo, ci_high=hi))
    return methods, pairs


def synthetic_experiment(cfg):
    """Only change the guide on a plane with a fixed smooth prediction error."""
    set_ = cfg["synthetic"]
    h, w = set_["height"], set_["width"]
    x = np.arange(w) - w // 2 + .5
    guides = {shift: np.broadcast_to(np.where(x < shift, set_["low_gray"], set_["high_gray"]), (h, w)).astype(np.float32)
              for shift in set_["texture_shifts_px"]}
    flat = np.full((h, w), set_["true_depth_m"], np.float32)
    rows, profiles = [], []
    null_change = max(float(np.max(np.abs(depth - flat))) for gray in guides.values()
                      for depth in filter_outputs(flat, gray, cfg).values())
    for amp, width in product(set_["ramp_amplitudes_log"], set_["ramp_widths_px"]):
        prediction = (flat * np.exp(amp * np.tanh(x / width))).astype(np.float32)
        base = np.log(prediction.astype(float))
        proposals = {shift: filter_outputs(prediction, gray, cfg) for shift, gray in guides.items()}
        no_rgb = proposals[0]
        variants = {"smooth": no_rgb["smooth"], "depth": no_rgb["depth"],
                    **{f"rgb_{shift}": v["rgb_luma"] for shift, v in proposals.items()}}
        maps, spend = matched_outputs(base, {arm: np.log(p.astype(float)) for arm, p in variants.items()}, 1.)
        for shift in guides:
            arm_names = dict(original="original", smooth="smooth", depth="depth", rgb_luma=f"rgb_{shift}")
            for arm, method in arm_names.items():
                logmap = base if arm == "original" else maps[method]
                derivative = np.abs(np.diff(logmap[h // 2, :]))
                boundary = w // 2 + shift - 1
                strongest = int(np.argmax(derivative))
                rows.append(dict(amp=amp, width=width, shift=shift, arm=arm,
                                 budget=spend[method]["actual"] if arm != "original" else 0.,
                                 at_color_ratio=float(np.exp(derivative[boundary])),
                                 peak_ratio=float(np.exp(derivative[strongest])), peak_x=strongest + 1 - w // 2,
                                 over_10=int((derivative >= np.log(cfg["edge_ratio"])).sum())))
                if amp == max(set_["ramp_amplitudes_log"]) and width == min(set_["ramp_widths_px"]):
                    profiles.extend(dict(shift=shift, arm=arm, x=i + 1 - w // 2, ratio=float(np.exp(val)))
                                    for i, val in enumerate(derivative))
    return rows, profiles, null_change


def plots(folder, metrics, profiles):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = {(r["region"], r["metric"], r["arm"]): r["scene_mean"] for r in metrics
             if r["cohort"] == "holdout169" and r["fraction"] == 1.0}
    colors = ("#7e858d", "#7598a8", "#a57041", "#24846d")
    names = ("Original", "No guidance", "Depth guidance", "RGB luminance guidance")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for ax, region_names, labels, key, title in (
        (axes[0], TRUE_REGIONS, ("All true edges", "Near color edge", "Low contrast"), "found", "Recall of measured depth edges"),
        (axes[1], FLAT_REGIONS, ("At strong texture", "Away from texture"), "edge_05", "False ≥5% depth jumps on flat surfaces"),
    ):
        x = np.arange(len(labels))
        for i, (arm, name, color) in enumerate(zip(ARMS, names, colors, strict=True)):
            ax.bar(x + (i - 1.5) * .18, [100 * table[r, key, arm] for r in region_names], .17, color=color, label=name)
        ax.set(title=title, xticks=x, xticklabels=labels, ylabel="Scene mean (%)")
        ax.grid(axis="y", alpha=.2)
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Held-out NYUv2 · equal depth edit per image", fontsize=14)
    fig.savefig(folder / "equal-edits.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4), layout="constrained", sharey=True)
    shifts = sorted({r["shift"] for r in profiles})
    for shift, ax in zip((shifts[0], shifts[-1]), axes, strict=True):
        for arm, name, color in zip(ARMS, names, colors, strict=True):
            rows = [r for r in profiles if r["shift"] == shift and r["arm"] == arm]
            ax.plot([r["x"] for r in rows], [100 * (r["ratio"] - 1.) for r in rows], label=name, color=color, lw=1.65)
        ax.set(title=f"Color step at x = {shift:+d} px", xlim=(-14, 14), xlabel="Adjacent pair position (px)")
        ax.axvline(shift, color="#b36682", ls=":", lw=1.5)
        ax.axhline(10., color="#8b8d92", ls="--", lw=1)
        ax.grid(alpha=.18)
    axes[0].set_ylabel("Adjacent depth change (%)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("One flat plane, one fixed depth prediction · only the color step moves", fontsize=13)
    fig.savefig(folder / "shifted-texture.png", dpi=170)
    plt.close(fig)


def main():
    cases, source_manifest = roster()
    predictions, paths = input_paths(cases)
    reused = [Path(sys.modules[name].__file__) for name in ("protocol", "nyu_boundary_audit", "local_pilots", "dev_core")]
    reused.extend((Path(dev_core.legacy.__file__), TOOLS / "part2/evaluate_nyu.py"))
    with run(STAGE, Path(__file__), paths, reused, SPEC) as (out, cfg):
        check_input_bindings(document(out / "run.json")["input_sha256"], source_manifest, predictions)
        scores, budgets = [], []
        with h5py.File(DATA, "r") as source:
            for i, case in enumerate(cases, 1):
                by_region, edits = score_image(case, *read_image(source, case["id"]), cfg)
                scores.extend(by_region)
                budgets.extend(edits)
                if i % 50 == 0:
                    print(f"Scored {i}/{len(cases)} development scenes.")
        methods, pairs = summarize(scores, cfg)
        synth, profiles, null_change = synthetic_experiment(cfg)
        for name, entries in (("per-scene", scores), ("depth-budgets", budgets), ("summary", methods), ("paired", pairs),
                              ("synthetic", synth), ("synthetic-profiles", profiles)):
            dev_core.csvout(out / f"{name}.csv", entries)
        plots(out, methods, profiles)
        dev_core.dump(out / "result.json", dict(protocol=cfg, scenes=len(cases), holdout_scenes=169, scores=len(scores),
                      budget_rows=len(budgets), synthetic_rows=len(synth), constant_prediction_max_change_m=null_change))
        print(f"Completed {len(scores)} regional scores on {len(cases)} scenes.")


if __name__ == "__main__":
    main()
