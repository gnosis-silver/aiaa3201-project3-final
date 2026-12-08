"""Verify the NYUv2 decision ledgers and replay thresholds on sampled scenes."""

import argparse
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import fmean

import h5py
import numpy as np

from nyu_residual_verify import check_receipt
from nyu_threshold import ARMS, COUNTS, DOMAINS, ORDERS, METRICS, DATA, FACTORS, OUT, ROOT, STAGE
from nyu_threshold import check_bindings, cohorts, csv_rows, cv_tables, dev_core, document, read_case
from pilot_io import fingerprints


def index(rows, columns):
    lookup = {tuple(r[k] for k in columns): r for r in rows}
    assert len(lookup) == len(rows)
    return lookup


def compare(value, expected):
    if expected is None:
        assert value == ""
    else:
        assert isclose(float(value), expected, abs_tol=1e-12, rel_tol=0.), (value, expected)


def views(maps, reference, threshold, cfg):
    good = (reference >= .001) & (reference <= 10.)
    clear = (reference < threshold - cfg["reference_tie_m"]) | (reference > threshold + cfg["reference_tie_m"])
    near = (maps["default"] >= threshold - cfg["near_margin_m"]) & (maps["default"] <= threshold + cfg["near_margin_m"])
    return good, good & clear, {"crop": np.ones(reference.shape, bool), "near_default": near}


def rank(points, confidence, target):
    n = int(len(points) * target + .5)
    return points[np.lexsort((points, -confidence[points]))[:n]]


def check_fitting(file, fit_cases, fixed, folder, cfg):
    metadata = document(folder / "frozen-penalty.json")
    rows = index(csv_rows(folder / "fit.csv"), ("id", "penalty"))
    distance, target = cfg["primary_distance_m"], cfg["primary_coverage"]
    seen, errors = [], defaultdict(list)
    for case in fit_cases:
        maps, raw, _ = read_case(file, case, {}, fixed)
        _, good, domains = views(maps, raw, distance, cfg)
        points = np.flatnonzero(good & domains["near_default"])
        if len(points) < cfg["minimum_scored_per_scene"]:
            continue
        seen.append(case["scene"])
        a, b = maps["default"], maps["larger_aligned"]
        bad = (a < distance) != (raw < distance)
        for weight in cfg["disagreement_penalties"]:
            chosen = rank(points, np.abs(a - distance) - weight * np.abs(b - a), target)
            row = rows[str(case["id"]), str(weight)]
            assert row["scene"] == case["scene"]
            compare(row["eligible"], len(points))
            compare(row["judged"], len(chosen))
            compare(row["errors"], bad[chosen].sum())
            errors[weight].append(bad[chosen].mean())
    assert seen == metadata["fit_scenes"]
    assert len(rows) == len(seen) * len(cfg["disagreement_penalties"])
    for row in metadata["scores"]:
        compare(row["risk"], fmean(errors[row["weight"]]))
    assert metadata["weight"] == min(errors, key=lambda w: (fmean(errors[w]), w))
    return metadata, len(rows)


def replay(file, sample, references, fixed, weight, models, cfg, ledgers):
    per_scene, support, votes = ledgers
    checked = 0
    for case in sample:
        maps, raw, factor = read_case(file, case, references, fixed, models)
        a, aligned, corrected = (maps[k] for k in ("default", "larger_aligned", "strict003"))
        for distance in cfg["distances_m"]:
            good, precise, domains = views(maps, raw, distance, cfg)
            inside = raw < distance
            judge = a < distance
            margin = abs(a - distance)
            disagreement = abs(aligned - a)
            scores = {"default_margin": margin, "aligned_disagreement": -disagreement,
                      "fitted_penalty": margin - weight * disagreement, "strict003_margin": abs(corrected - distance)}
            for name in ("raw", "fixed", "aligned"):
                other = maps[f"larger_{name}"]
                scores[f"larger_{name}_vote"] = np.minimum(margin, np.where(judge, distance - other, other - distance))
            for view, domain in domains.items():
                key = str(case["id"]), str(distance), view
                points, reference = np.flatnonzero(domain), np.flatnonzero(domain & precise)
                actual = inside[reference]
                support_row = support[key]
                for field, n in (("eligible", len(reference)), ("missing", np.count_nonzero(domain & ~good)),
                                 ("ties", np.count_nonzero(domain & good & ~precise)),
                                 ("true_inside", actual.sum()), ("paired_factor", factor)):
                    compare(support_row[field], n)
                compare(support_row["candidates"], len(points))
                wrong = judge[reference] != actual
                for name in ("raw", "fixed", "aligned"):
                    other = (maps[f"larger_{name}"] < distance)[reference]
                    disagree = other != judge[reference]
                    vote = votes[(*key, name)]
                    for field, n in (("disagreement", disagree.sum()), ("wrong", wrong.sum()),
                                     ("wrong_on_disagreement", (disagree & wrong).sum()),
                                     ("wrong_on_agreement", (~disagree & wrong).sum()),
                                     ("right_on_disagreement", (disagree & ~wrong).sum())):
                        compare(vote[field], n)
                for arm, value in scores.items():
                    declared = corrected < distance if arm == "strict003_margin" else judge
                    for order, pool in (("reference_matched", reference), ("candidate_matched", points)):
                        ranked = pool[np.lexsort((pool, -value[pool]))]
                        for target in cfg["coverages"]:
                            selected = ranked[:int(len(pool) * target + .5)]
                            measured = selected[precise[selected]]
                            truth, prediction = inside[measured], declared[measured]
                            row = per_scene[(*key, arm, order, str(target))]
                            expected = dict(candidates=len(pool), eligible=len(reference), true_inside=actual.sum(),
                                            accepted=len(selected), judged=len(measured), tn=(~truth & ~prediction).sum(),
                                            fp=(~truth & prediction).sum(), fn=(truth & ~prediction).sum(),
                                            tp=(truth & prediction).sum(), deferred_inside=actual.sum() - truth.sum())
                            for name, n in expected.items():
                                compare(row[name], n)
                            checked += 1
    return checked


def check_tables(folder, holdout, cfg):
    per_scene = index(csv_rows(folder / "per-scene.csv"), ("id", "distance", "domain", "arm", "order", "target"))
    support = index(csv_rows(folder / "support.csv"), ("id", "distance", "domain"))
    votes = index(csv_rows(folder / "agreement.csv"), ("id", "distance", "domain", "variant"))
    group_size = len(holdout) * len(cfg["distances_m"]) * len(DOMAINS)
    assert len(support) == group_size and len(votes) == group_size * 3
    assert len(per_scene) == group_size * len(ARMS) * len(ORDERS) * len(cfg["coverages"])
    cases = {str(case["id"]): case for case in holdout}
    totals, cases_by_group = defaultdict(list), defaultdict(dict)
    for (image, distance, domain, arm, protocol, target), row in per_scene.items():
        support_row = support[image, distance, domain]
        assert row["scene"] == cases[image]["scene"] == support_row["scene"]
        eligible, far_near = int(row["eligible"]), int(row["true_inside"])
        n, m, k = (int(row[key]) for key in ("candidates", "accepted", "judged"))
        assert n == (eligible if protocol == "reference_matched" else int(support_row["candidates"]))
        assert eligible == int(support_row["eligible"]) and far_near == int(support_row["true_inside"])
        assert m == int(n * float(target) + .5) and 0 <= k <= min(eligible, m)
        if protocol == "reference_matched":
            assert k == m
        tn, fp, fn, tp = (int(row[key]) for key in ("tn", "fp", "fn", "tp"))
        deferred_inside = far_near - tp - fn
        assert 0 <= deferred_inside == int(row["deferred_inside"]) <= eligible - k
        assert min(tn, fp, fn, tp) >= 0 and tn + fp + fn + tp == k
        if float(target) == 1.:
            assert k == eligible
            ref = per_scene[image, distance, domain, arm, "reference_matched", target]
            assert all(row[name] == ref[name] for name in ("tn", "fp", "fn", "tp"))
            if arm != "strict003_margin":
                base = per_scene[image, distance, domain, "default_margin", protocol, target]
                assert all(row[name] == base[name] for name in ("tn", "fp", "fn", "tp"))
        if eligible >= cfg["minimum_scored_per_scene"]:
            group = distance, domain, protocol, target, arm
            totals[group].append(row)
            cases_by_group[group][image] = ([(fp + fn) / k, fp / k, fn / k] if k else [None] * 3) + [
                k / eligible, deferred_inside / eligible, (eligible - k - deferred_inside) / eligible]
    for key, row in support.items():
        assert int(row["candidates"]) == sum(int(row[k]) for k in ("eligible", "missing", "ties"))
        assert row["scene"] == cases[key[0]]["scene"] and 0 <= int(row["true_inside"]) <= int(row["eligible"])
        original = per_scene[(*key, "default_margin", "reference_matched", "1.0")]
        for name in ("raw", "fixed", "aligned"):
            vote = votes[(*key, name)]
            bad, agree, disagree, good = (int(vote[k]) for k in ("wrong", "wrong_on_agreement",
                                                                 "wrong_on_disagreement", "right_on_disagreement"))
            assert bad == agree + disagree == int(original["fp"]) + int(original["fn"])
            assert disagree + good == int(vote["disagreement"])
    details = index(csv_rows(folder / "summary.csv"), ("distance", "domain", "order", "target", "arm"))
    assert details.keys() == totals.keys()
    for group, row in details.items():
        group_rows = totals[group]
        compare(row["scenes"], len(group_rows))
        compare(row["scenes_with_judged"], sum(int(r["judged"]) > 0 for r in group_rows))
        for name in COUNTS:
            compare(row[name], sum(int(r[name]) for r in group_rows))
        for i, name in enumerate(METRICS):
            values = [scores[i] for scores in cases_by_group[group].values() if scores[i] is not None]
            compare(row[name], fmean(values) if values else None)
    contrasts = index(csv_rows(folder / "paired.csv"), ("distance", "domain", "order", "target", "arm", "metric"))
    assert len(contrasts) == len(details) // len(ARMS) * (len(ARMS) - 1) * 4
    draws = {}
    for (*setup, arm, name), row in contrasts.items():
        a, b = (cases_by_group[(*setup, x)] for x in (arm, "default_margin"))
        i = METRICS.index(name)
        delta = np.asarray([a[j][i] - b[j][i] for j in sorted(a.keys() & b.keys(), key=int)
                            if a[j][i] is not None and b[j][i] is not None])
        n = len(delta)
        compare(row["scenes"], n)
        compare(row["delta"], fmean(delta) if n else None)
        if n >= 5:
            if n not in draws:
                draws[n] = np.random.default_rng(cfg["bootstrap_seed"]).integers(n, size=(cfg["bootstrap_repetitions"], n))
            lo, hi = np.quantile(delta[draws[n]].mean(axis=1), (.025, .975))
        else:
            lo, hi = None, None
        compare(row["ci_low"], lo)
        compare(row["ci_high"], hi)
    return (per_scene, support, votes), len(details), len(contrasts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt", type=int, required=True)
    args = parser.parse_args()
    folder = OUT / f"{STAGE}-{args.attempt:03d}"
    receipt = check_receipt(folder)
    for key in ("input_sha256", "source_sha256"):
        assert receipt[key] == fingerprints([ROOT / name for name in receipt[key]])
    fit, holdout, fixed = cohorts()
    check_bindings(receipt["input_sha256"], fit + holdout)
    cfg = document(folder / "source_snapshot/nyu_threshold_spec.json")[STAGE]
    result = document(folder / "result.json")
    ledgers, summary, paired = check_tables(folder, holdout, cfg)
    _, _, _, models, _ = cv_tables()
    references = {int(r["image_id"]): float(r["paired_factor"]) for r in csv_rows(FACTORS)}
    sample = [case for fold in range(5) for case in [r for r in holdout if r["fold"] == fold][:2]]
    with h5py.File(DATA, "r") as source:
        fit_info, fit_rows = check_fitting(source, fit, fixed, folder, cfg)
        count = replay(source, sample, references, fixed, fit_info["weight"], models, cfg, ledgers)
    ledger, support, agreement = map(len, ledgers)
    assert (ledger, support, agreement) == (result["scoring_rows"], result["support_rows"], result["agreement_rows"])
    assert (summary, paired) == (result["summary_rows"], result["paired_rows"])
    assert result["fit_scenes"] == len(fit_info["fit_scenes"]) and result["holdout_scenes"] == len(holdout)
    assert result["protocol"] == cfg and result["penalty"] == fit_info["weight"] and result["fixed_scale"] == fixed
    dev_core.dump(OUT / f"{STAGE}-verification-{args.attempt:03d}.json",
                  dict(status="verified", decision_rows=ledger, support_rows=support, agreement_rows=agreement,
                       summary_rows=summary, paired_rows=paired, independently_rescored_scenes=len(sample),
                       independently_rescored_rows=count, fitting_rows=fit_rows,
                       receipt_sha256=dev_core.legacy.sha(folder / "run.json"),
                       verifier_sha256=dev_core.legacy.sha(Path(__file__))))
    print(f"Verified {ledger} rows with {count} independent decision replays and {fit_rows} fit replays.")


if __name__ == "__main__":
    main()
