"""Measure error and abstention for fixed metric depth decisions on NYUv2."""

from collections import defaultdict
from pathlib import Path
import sys

import h5py
import numpy as np

from pilot_io import ROOT, TOOLS, dev_core, document, run
from protocol import CI, DATA, OLD_INPUTS, calibration, cv_tables
from nyu_resolution_card import CALIBRATION, DESIGN, FACTORS, FROZEN, HOLDOUT, OUT, VERIFIED
from nyu_resolution_card import csv_rows, load_predictions


STAGE = "nyu-threshold"
SPEC = Path(__file__).with_name("nyu_threshold_spec.json")
ARMS = ("default_margin", "larger_raw_vote", "larger_fixed_vote", "larger_aligned_vote",
        "aligned_disagreement", "fitted_penalty", "strict003_margin")
DOMAINS = ("crop", "near_default")
ORDERS = ("reference_matched", "candidate_matched")
COUNTS = ("candidates", "eligible", "true_inside", "accepted", "judged", "tn", "fp", "fn", "tp", "deferred_inside")
METRICS = ("risk", "false_in", "false_out", "coverage", "unknown_inside", "unknown_outside")


def cohorts():
    frozen, manifest = document(FROZEN), document(OLD_INPUTS)
    result = []
    for split, fold_rows, folder in (("fit", frozen["fit_scenes"], DESIGN), ("holdout", frozen["holdout"], HOLDOUT)):
        result.append([dict(id=r["image_id"], scene=r["scene"], fold=r["fold"], split=split,
                            path=folder / f"{r['image_id']:04}.npz") for r in sorted(fold_rows, key=lambda r: r["image_id"])])
    fit, holdout = result
    cases = fit + holdout
    assert len(fit) == 80 and len(holdout) == 169
    assert len(cases) == len({r["id"] for r in cases}) == len({r["scene"] for r in cases})
    dev_core.legacy.assert_development([r["id"] for r in cases])
    for case in cases:
        image = str(case["id"])
        assert case["scene"] == manifest["group_by_id"][image] and case["fold"] == int(manifest["fold_by_id"][image])
    assert np.isfinite(frozen["factor"]) and frozen["factor"] > 0.
    return fit, holdout, frozen["factor"]


def inputs(cases):
    receipts = [path for folder, qa in VERIFIED.items() for path in (folder / "run.json", qa)]
    calibration_inputs = [CALIBRATION / name for name in ("outer_models.json", "risk_strict.csv")]
    return [DATA, dev_core.legacy.SPLITS, OLD_INPUTS, FROZEN, FACTORS, *receipts, *calibration_inputs,
            *(r["path"] for r in cases)]


def check_bindings(bound, cases):
    def check(path, recorded):
        key = path.relative_to(ROOT).as_posix()
        assert bound[key] == recorded[key], key

    for folder, verification in VERIFIED.items():
        history = document(folder / "run.json")
        qa = document(verification)
        assert history["status"] == "completed" and qa["status"] == "verified"
        assert bound[(folder / "run.json").relative_to(ROOT).as_posix()] == qa["receipt_sha256"]
        paths = [r["path"] for r in cases if r["path"].parent == folder]
        if folder == HOLDOUT:
            paths.extend((FROZEN, FACTORS))
            for name in ("outer_models.json", "risk_strict.csv"):
                check(CALIBRATION / name, history["input_sha256"])
        for path in paths:
            check(path, history["output_sha256"])
        for path in (DATA, dev_core.legacy.SPLITS, OLD_INPUTS):
            check(path, history["input_sha256"])


def read_case(file, case, lookup, fixed, models=None):
    default, larger = load_predictions(case["path"])
    baseline, large = (array[CI].astype(float).ravel() for array in (default, larger))
    ratio = float(np.exp(np.mean(np.log(baseline) - np.log(large))))
    if case["split"] == "holdout":
        np.testing.assert_allclose(ratio, lookup[case["id"]], rtol=0., atol=1e-12)
    maps = dict(default=np.clip(baseline, .001, 10.), larger_raw=np.clip(large, .001, 10.),
                larger_fixed=np.clip(large * fixed, .001, 10.), larger_aligned=np.clip(large * ratio, .001, 10.))
    if models is not None:
        model = models[str(case["fold"])]["risk_strict"]
        rgb = file["images"][case["id"]].transpose(2, 1, 0) if model.get("requires_rgb") else None
        maps["strict003"] = calibration.apply(default, model, rgb)[CI].astype(float).ravel()
    sensor = file["rawDepths"][case["id"]].T[CI].astype(float).ravel()
    return maps, sensor, ratio


def labels(maps, sensor, distance, cfg):
    inside = sensor < distance
    precise = dev_core.valid_gt(sensor) & (np.abs(sensor - distance) > cfg["reference_tie_m"])
    near = np.abs(maps["default"] - distance) <= cfg["near_margin_m"]
    return inside, precise, {"crop": np.ones(sensor.shape, dtype=bool), "near_default": near}


def top_count(n, fraction):
    return int(np.floor(n * fraction + .5))


def sorted_confidence(confidence):
    return np.argsort(-confidence, kind="stable")


def penalty_score(maps, threshold, weight):
    default = maps["default"]
    return np.abs(default - threshold) - weight * np.abs(default - maps["larger_aligned"])


def fit_penalty(file, cases, fixed, cfg):
    reference = cfg["primary_distance_m"]
    eligible_rows, details = [], []
    for case in cases:
        maps, sensor, _ = read_case(file, case, {}, fixed)
        inside, precise, domains = labels(maps, sensor, reference, cfg)
        eligible = precise & domains["near_default"]
        n = int(eligible.sum())
        if n < cfg["minimum_scored_per_scene"]:
            continue
        values = {name: depth[eligible] for name, depth in maps.items()}
        wrong = (values["default"] < reference) ^ inside[eligible]
        accepted = top_count(n, cfg["primary_coverage"])
        for weight in cfg["disagreement_penalties"]:
            confidence = penalty_score(values, reference, weight)
            errors = int(wrong[sorted_confidence(confidence)[:accepted]].sum())
            details.append(dict(id=case["id"], scene=case["scene"], penalty=weight, eligible=n, judged=accepted, errors=errors))
        eligible_rows.append(case["scene"])
    averages = {w: float(np.mean([r["errors"] / r["judged"] for r in details if r["penalty"] == w]))
                for w in cfg["disagreement_penalties"]}
    weight = min(averages, key=lambda w: (averages[w], w))
    return dict(weight=weight, scores=[dict(weight=w, risk=value) for w, value in averages.items()],
                fit_scenes=eligible_rows, reference_m=reference, coverage=cfg["primary_coverage"],
                domain="near_default", order="reference_matched"), details


def methods(maps, distance, weight):
    base = maps["default"] - distance
    base_inside = base < 0
    margin = np.abs(base)
    direction = np.where(base_inside, -1., 1.)
    yield "default_margin", margin, base_inside
    for variant in ("raw", "fixed", "aligned"):
        relative = maps[f"larger_{variant}"] - distance
        yield f"larger_{variant}_vote", np.minimum(margin, direction * relative), base_inside
    yield "aligned_disagreement", -np.abs(maps["default"] - maps["larger_aligned"]), base_inside
    yield "fitted_penalty", penalty_score(maps, distance, weight), base_inside
    corrected = maps["strict003"] - distance
    yield "strict003_margin", np.abs(corrected), corrected < 0


def quota_ledgers(order, truth, eligible, predicted, cfg):
    """Apply per-image quotas in score order on all candidate or scored positions."""
    valid_ranks = np.flatnonzero(eligible[order])
    known = order[valid_ranks]
    outcomes = 2 * truth[known].astype(np.uint8) + predicted[known].astype(np.uint8)
    true_inside = int(truth[known].sum())
    n, m = len(order), len(known)
    for target in cfg["coverages"]:
        for protocol, pool in (("reference_matched", m), ("candidate_matched", n)):
            accepted = top_count(pool, target)
            judged = accepted if protocol == "reference_matched" else int(np.searchsorted(valid_ranks, accepted))
            tn, fp, fn, tp = map(int, np.bincount(outcomes[:judged], minlength=4))
            yield dict(order=protocol, target=target, candidates=pool, eligible=m, true_inside=true_inside,
                       accepted=accepted, judged=judged, tn=tn, fp=fp, fn=fn, tp=tp, deferred_inside=true_inside - tp - fn)


def score_scene(case, maps, sensor, ratio, cfg, weight):
    entries, votes, support = [], [], []
    info = {k: case[k] for k in ("id", "scene", "fold")}
    valid = dev_core.valid_gt(sensor)
    for distance in cfg["distances_m"]:
        truth, eligible, domains = labels(maps, sensor, distance, cfg)
        for domain, candidate in domains.items():
            known = candidate & eligible
            base_labels = maps["default"][known] < distance
            actual = truth[known]
            wrong = base_labels ^ actual
            common = dict(**info, distance=distance, domain=domain, candidates=int(candidate.sum()), eligible=int(known.sum()),
                          true_inside=int(actual.sum()))
            support.append(dict(**common, missing=int((candidate & ~valid).sum()),
                                ties=int((candidate & valid & ~eligible).sum()), paired_factor=ratio))
            for variant in ("raw", "fixed", "aligned"):
                other = maps[f"larger_{variant}"][known] < distance
                disagreement = base_labels ^ other
                votes.append(dict(**common, variant=variant, disagreement=int(disagreement.sum()),
                                  wrong=int(wrong.sum()), wrong_on_disagreement=int((wrong & disagreement).sum()),
                                  wrong_on_agreement=int((wrong & ~disagreement).sum()),
                                  right_on_disagreement=int((~wrong & disagreement).sum())))
        for arm, confidence, prediction in methods(maps, distance, weight):
            ranked = sorted_confidence(confidence)
            for domain, candidate in domains.items():
                order = ranked if domain == "crop" else ranked[candidate[ranked]]
                entries.extend(dict(**info, distance=distance, domain=domain, arm=arm, **r)
                               for r in quota_ledgers(order, truth, eligible, prediction, cfg))
    return entries, votes, support


def divided(n, d):
    return n / d if d else None


def measures(row):
    judged, eligible = row["judged"], row["eligible"]
    unknown = eligible - judged
    return dict(risk=divided(row["fp"] + row["fn"], judged), false_in=divided(row["fp"], judged),
                false_out=divided(row["fn"], judged), coverage=divided(judged, eligible),
                unknown_inside=divided(row["deferred_inside"], eligible),
                unknown_outside=divided(unknown - row["deferred_inside"], eligible))


def summarize(entries, cfg):
    groups = defaultdict(list)
    values = defaultdict(dict)
    for row in entries:
        key = tuple(row[k] for k in ("distance", "domain", "order", "target", "arm"))
        if row["eligible"] >= cfg["minimum_scored_per_scene"]:
            groups[key].append(row)
    summary, paired = [], []
    for (distance, domain, order, target, arm), group in groups.items():
        by_metric = defaultdict(dict)
        for row in group:
            for name, score in measures(row).items():
                if score is not None:
                    by_metric[name][row["id"]] = score
        key = distance, domain, order, target
        values[key][arm] = by_metric
        metrics = {name: float(np.mean(list(by_metric[name].values()))) if by_metric[name] else None for name in METRICS}
        counts = {name: sum(r[name] for r in group) for name in COUNTS}
        summary.append(dict(distance=distance, domain=domain, order=order, target=target, arm=arm,
                            scenes=len(group), scenes_with_judged=len(by_metric["risk"]), **counts, **metrics))
    for (distance, domain, order, target), group in values.items():
        baseline = group["default_margin"]
        for arm in ARMS[1:]:
            for name in ("risk", "false_in", "false_out", "coverage"):
                test, ref = group[arm][name], baseline[name]
                delta = np.asarray([test[i] - ref[i] for i in sorted(test.keys() & ref.keys())])
                n = len(delta)
                rng = np.random.default_rng(cfg["bootstrap_seed"])
                draw = rng.integers(n, size=(cfg["bootstrap_repetitions"], n)) if n >= 5 else None
                lo, hi = np.quantile(delta[draw].mean(axis=1), (.025, .975)) if draw is not None else (None, None)
                paired.append(dict(distance=distance, domain=domain, order=order, target=target, arm=arm, metric=name,
                                   scenes=n, delta=float(delta.mean()) if n else None, ci_low=lo, ci_high=hi))
    return summary, paired


def plot(out, summary, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = dict(default_margin="Default margin", larger_raw_vote="Two sizes, raw meters",
                 larger_aligned_vote="Two sizes, aligned scale", aligned_disagreement="Disagreement alone",
                 fitted_penalty="Margin with fitted penalty", strict003_margin="Calibrated default margin")
    styles = (("#273e55", "-"), ("#a55b3e", "-"), ("#278175", "-"), ("#8565a6", "--"),
              ("#a0884c", "-."), ("#6d879d", "--"))
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6), layout="constrained")
    for ax, domain, title in zip(axes, DOMAINS, ("All eligible crop pixels", "Default predicts 1.5–2.5 m"), strict=True):
        for (arm, name), (color, style) in zip(names.items(), styles, strict=True):
            points = sorted([r for r in summary if r["distance"] == cfg["primary_distance_m"] and r["domain"] == domain
                             and r["order"] == "reference_matched" and r["arm"] == arm], key=lambda r: r["target"])
            ax.plot([100 * r["target"] for r in points], [100 * r["risk"] for r in points],
                    style, color=color, marker="o", ms=3, lw=1.5, label=name)
        ax.set(title=title, xlabel="Share of scorable points answered (%)", ylabel="Wrong among answers (%)")
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Judging whether a pixel is inside 2 meters · held-out NYUv2", fontsize=14)
    fig.savefig(out / "threshold-coverage.png", dpi=170)
    plt.close(fig)


def main():
    fit, holdout, fixed = cohorts()
    prior_scales = {int(r["image_id"]): float(r["paired_factor"]) for r in csv_rows(FACTORS)}
    assert set(prior_scales) == {r["id"] for r in holdout}
    _, _, _, models, _ = cv_tables()
    modules = ("protocol", "nyu_resolution_card", "nyu_card_allocation", "calibration_models", "dev_core")
    reused = [Path(sys.modules[name].__file__) for name in modules]
    reused.extend((Path(dev_core.legacy.__file__), TOOLS / "part2/evaluate_nyu.py"))
    with run(STAGE, Path(__file__), inputs(fit + holdout), reused, SPEC) as (out, cfg):
        check_bindings(document(out / "run.json")["input_sha256"], fit + holdout)
        rows, votes, support = [], [], []
        with h5py.File(DATA, "r") as source:
            fitted, training = fit_penalty(source, fit, fixed, cfg)
            dev_core.dump(out / "frozen-penalty.json", fitted)
            print(f"Froze disagreement penalty {fitted['weight']} using {len(fitted['fit_scenes'])} fitting scenes.")
            for i, case in enumerate(holdout, 1):
                by_arm, agreement, coverage = score_scene(case, *read_case(source, case, prior_scales, fixed, models), cfg, fitted["weight"])
                rows.extend(by_arm)
                votes.extend(agreement)
                support.extend(coverage)
                if i % 50 == 0:
                    print(f"Scored {i}/{len(holdout)} held-out scenes.")
        summary, paired = summarize(rows, cfg)
        for name, records in (("per-scene", rows), ("support", support), ("agreement", votes), ("fit", training),
                              ("summary", summary), ("paired", paired)):
            dev_core.csvout(out / f"{name}.csv", records)
        plot(out, summary, cfg)
        dev_core.dump(out / "result.json", dict(protocol=cfg, fit_scenes=len(fitted["fit_scenes"]), holdout_scenes=len(holdout),
                      fixed_scale=fixed, penalty=fitted["weight"], scoring_rows=len(rows), agreement_rows=len(votes),
                      support_rows=len(support), summary_rows=len(summary), paired_rows=len(paired)))
        print(f"Completed {len(rows)} risk and coverage scores.")


if __name__ == "__main__":
    main()
