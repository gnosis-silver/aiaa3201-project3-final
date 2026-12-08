"""Verify stereo tile scores, equal-area choices and scene-held-out ridge fits."""

import argparse
from itertools import combinations
import json
from pathlib import Path
from statistics import median

import numpy as np

from stereo_budget_scores import SPEC, STAGE
from stereo_local_scores import digest, doc, read_csv


NAMES = ("output_fraction", "lr_risk_per_site", "large_depth_step_fraction", "mean_photo_gap", "mean_gradient")
MEASURES = ("baseline_misses", "fixed", "broken", "net_gain", "replacements", "matching_ms", "padded_input_pixels")


def table(path, keys):
    rows = read_csv(path)
    indexed = {tuple(r[k] for k in keys): r for r in rows}
    assert len(indexed) == len(rows)
    return indexed


def matches_counts(row, actual):
    assert all(float(row[k]) == n for k, n in actual.items()), (row, actual)


def timing(path, scenes, cfg):
    stored = table(path, ("scene", "repeat", "tile"))
    medians = {}
    for scene in scenes:
        line = list(range(-1, cfg["tiles"]))
        vals = {i: [] for i in line}
        for copy in range(1, cfg["timed_repetitions"]+1):
            order = []
            for i in line:
                row = stored.pop((scene, str(copy), str(i)))
                order.append(int(row["order"]))
                elapsed = float(row["matching_ms"])
                assert elapsed > 0 and np.isfinite(elapsed)
                vals[i].append(elapsed)
            assert sorted(order) == list(range(1, len(line)+1))
        medians[scene] = {i: median(v) for i, v in vals.items()}
    assert not stored
    return medians


def point_scores(folder, parent, setup, clock, cfg):
    score = table(folder / "by-tile.csv", ("scene", "tile"))
    full = table(folder / "per-scene.csv", ("scene",))
    parent_info = {r["scene"]: r for r in doc(parent / "scenes.json")["scenes"]}
    by_tile, old_good, original = {}, {}, {}
    partitions = {key: dict(visible_points=0, better=0, worse=0, net_gain=0)
                  for key in ("both", "only_tiled", "only_full_height", "neither")}
    with np.load(parent / "matches.npz", allow_pickle=False) as raw, np.load(folder / "tiles.npz", allow_pickle=False) as packed:
        for scene in setup:
            name = scene["scene"]
            geometry = parent_info[name]
            n, w = scene["native_height"], scene["quarter_width"]
            step, margin = scene["step"], cfg["vertical_context_native_px"]
            k = n // cfg["tiles"]
            assert scene["full_height_exact"] and scene["quarter_exact"]
            assert scene["shared_width"] == next(row["forward_width"] for row in geometry["crops"] if row["variant"] == "shared_crop")
            assert (n,w*step) == (geometry["native_height"], geometry["strip_width_native"])
            a, ref, visible, whole = (raw[f"{name}__{key}"] for key in ("quarter", "reference", "visible", "shared_crop"))
            b, lr, pg, gx = (packed[f"{name}__{key}"] for key in ("tiled_native", "lr_risk_cm", "photo", "gradient"))
            f, d = geometry["focal_baseline_quarter_m_px"], geometry["doffs_quarter_px"]
            output = (a > 0) & (a.astype(float) + d > 0)
            with_ref = output & visible
            assert (lr[~output] == 0).all() and (pg[~output] == 0).all() and (gx[~output] == 0).all()
            z = np.full(a.shape, np.nan)
            z[with_ref] = f / (ref[with_ref].astype(float) + d)
            before = np.full(a.shape, np.nan)
            before[output] = f / (a[output].astype(float) + d)
            variants = {}
            for arm, values in (("whole", whole), ("tile", b)):
                present = output & np.isfinite(values) & (values > 0) & (values.astype(float) + d > 0)
                after = before.copy()
                after[present] = f / (values[present].astype(float) + d)
                variants[arm] = (present, abs(after - z) * 100 <= cfg["tolerance_cm"])
            near_enough = abs(before - z) * 100 <= cfg["tolerance_cm"]
            local, local_good = variants["tile"]
            all_rows = []
            for i, tile in enumerate(scene["tiles"]):
                left, right = k*i, k*(i+1)
                cut = min(max(left-margin, 0), n-k-2*margin)
                end = cut + k + 2*margin
                y = slice(left//step, right//step)
                assert (left % step, right % step, cut % step, end % step) == (0, 0, 0, 0)
                assert left-cut >= min(margin, left) and end-right >= min(margin, n-right)
                area = (end-cut)*scene["full_padded_input_pixels"]//n
                matches_counts(tile, dict(tile=i, native_core_start=left, native_core_stop=right, native_crop_start=cut,
                                         native_crop_stop=end, quarter_start=y.start, quarter_stop=y.stop, padded_input_pixels=area))
                scored = score.pop((name, str(i)))
                valid = output[y]
                misses = with_ref[y] & ~near_enough[y]
                fixed, broken = (misses & local_good[y]).sum(), (near_enough[y] & ~local_good[y]).sum()
                supported = int(valid.sum())
                sites = valid.size
                raw_shift = a[y][valid].astype(float) + d
                extra = cfg["sensitivity_quarter_px"]
                sensitivity = 100*f*extra / (raw_shift * (raw_shift+extra))
                risk = float(np.clip(lr[y][valid].astype(float)/cfg["tolerance_cm"], 0, 1).sum())
                x = [supported/sites, risk/sites, (sensitivity > cfg["tolerance_cm"]).sum()/max(1,supported),
                     pg[y][valid].mean(dtype=float) if supported else 0., gx[y][valid].mean(dtype=float) if supported else 0.]
                np.testing.assert_allclose([float(scored[key]) for key in ("risk_mass", *NAMES)], [risk,*x], rtol=0, atol=1e-12)
                matches_counts(scored, dict(sites=sites, outputs=supported, visible_outputs=with_ref[y].sum(), baseline_good=near_enough[y].sum(),
                                           baseline_misses=misses.sum(), fixed=fixed, broken=broken, net_gain=fixed-broken,
                                           replacements=local[y].sum(), padded_input_pixels=area, matching_ms=clock[name][i]))
                all_rows.append(scored)
            assert len(all_rows) == cfg["tiles"]
            own = full.pop((name,))
            full_mask, full_good = variants["whole"]
            confirmed = local & full_mask
            regions = (confirmed, local & ~full_mask, full_mask & ~local, ~local & ~full_mask)
            for row, mask in zip(partitions.values(), regions, strict=True):
                common = with_ref & mask
                better = int((common & local_good & ~full_good).sum())
                worse = int((common & full_good & ~local_good).sum())
                row["visible_points"] += int(common.sum())
                row["better"] += better
                row["worse"] += worse
                row["net_gain"] += better - worse
            matches_counts(own, dict(outputs=output.sum(), visible_outputs=with_ref.sum(), baseline_good=near_enough.sum(),
                                     shared_height_good=full_good.sum(), all_tiles_good=local_good.sum(),
                                     shared_height_replacements=full_mask.sum(), all_tiles_replacements=local.sum(),
                                     common_native_values=confirmed.sum(), identical_native_values=(confirmed & (b == whole)).sum(),
                                     shared_height_ms=clock[name][-1], all_tiles_ms=sum(clock[name][i] for i in range(cfg["tiles"])),
                                     shared_height_pixels=scene["full_padded_input_pixels"],
                                     all_tiles_pixels=sum(int(r["padded_input_pixels"]) for r in all_rows)))
            by_tile[name], old_good[name], original[name] = all_rows, int(own["baseline_good"]), own
    assert not score and not full
    assert sum(r["visible_points"] for r in partitions.values()) == sum(int(r["visible_outputs"]) for r in original.values())
    assert sum(r["net_gain"] for r in partitions.values()) == sum(int(r["all_tiles_good"])-int(r["shared_height_good"]) for r in original.values())
    assert partitions["neither"]["better"] == partitions["neither"]["worse"] == 0
    return by_tile, old_good, original, partitions


def check_choices(folder, tiles, base, cfg):
    audit = table(folder / "selection.csv", ("scene", "tile_budget", "policy"))
    source = doc(folder / "held-out-fits.json")
    assert source["features"] == list(NAMES)
    fits = {f["scene"]: f for f in source["fits"]}
    assert fits.keys() == tiles.keys()
    group = {s: np.array([[float(r[k]) for k in NAMES] for r in rows]) for s, rows in tiles.items()}
    centers = {s: x.mean(axis=0) for s, x in group.items()}
    responses = {s: np.array([float(r["net_gain"])/int(r["sites"]) for r in rows]) for s, rows in tiles.items()}
    result = {}
    for name, tileset in tiles.items():
        fit = fits[name]
        train = [g for g in tiles if g != name and sum(int(t["visible_outputs"]) for t in tiles[g]) > 0]
        assert fit["trained_on"] == train
        sizes = [int(r["sites"]) for r in tileset]
        assert len(set(sizes)) == 1
        design = np.vstack([group[g] - centers[g] for g in train])
        scales = np.maximum(np.sqrt(np.mean(design**2, axis=0)), cfg["feature_scale_floor"])
        target = np.concatenate([responses[g] - np.mean(responses[g]) for g in train])
        penalty = np.sqrt(cfg["ridge_penalty"]) * np.eye(len(scales))
        coef = np.linalg.lstsq(np.vstack((design/scales, penalty)), np.r_[target, np.zeros(len(scales))], rcond=None)[0]
        estimate = ((group[name] - centers[name]) / scales) @ coef
        for reported, actual in ((fit["scale"], scales), (fit["coefficients"], coef),
                                  (fit["predicted_gain_per_site_centered"], estimate),
                                  ([float(r["learned_gain_per_site"]) for r in tileset], estimate)):
            np.testing.assert_allclose(reported, actual, atol=1e-12, rtol=0)
        risk = [-float(r["risk_mass"]) for r in tileset]
        values = np.array([[float(r[k]) for k in MEASURES] for r in tileset])
        count = len(values)
        for budget in cfg["tile_budgets"]:
            entire_pool = list(combinations(range(count), budget))
            ranks = np.lexsort((np.arange(count), risk)), np.lexsort((np.arange(count), -estimate))
            oracle = max(entire_pool, key=lambda parts: values[list(parts), 3].sum())
            picked = (None, sorted(ranks[0][:budget]), sorted(ranks[1][:budget]), oracle)
            ns = sum(int(row["visible_outputs"]) for row in tileset)
            for arm, choice in zip(("uniform", "risk", "learned_gain", "oracle_gain"), picked, strict=True):
                row = audit.pop((name, str(budget), arm))
                assert int(row["selections"]) == (len(entire_pool) if choice is None else 1)
                assert row["picked"] == ("" if choice is None else " ".join(str(t) for t in choice))
                aggregate = values.sum(axis=0)*budget/count if choice is None else values[list(choice)].sum(axis=0)
                np.testing.assert_allclose([float(row[key]) for key in MEASURES], aggregate, rtol=0, atol=1e-8)
                np.testing.assert_allclose(float(row["final_good"]), base[name] + aggregate[3], rtol=0, atol=1e-10)
                assert int(row["visible_outputs"]) == ns
                result[name, budget, arm] = row
    assert not audit
    return result


def check_summary(result, choice, baselines, cfg):
    data = {k: sum(float(row[k]) for row in baselines.values()) for k in result["whole_and_all_tiles"]}
    np.testing.assert_allclose(list(data.values()), list(result["whole_and_all_tiles"].values()), atol=1e-8, rtol=0)
    assert result["scored_scenes"] == sum(int(row["visible_outputs"]) > 0 for row in baselines.values())
    for summary in result["budget"]:
        budget, arm = summary["tile_budget"], summary["policy"]
        rows = [choice[name,budget,arm] for name in baselines]
        counts = {k: sum(float(v[k]) for v in rows) for k in (*MEASURES, "final_good")}
        counts.update(fraction_of_full_height_time=counts["matching_ms"]/data["shared_height_ms"],
                      fraction_of_full_height_area=counts["padded_input_pixels"]/data["shared_height_pixels"],
                      rate_within_5cm=counts["final_good"]/data["visible_outputs"])
        np.testing.assert_allclose([summary[k] for k in counts], list(counts.values()), rtol=0, atol=1e-8)
    for pair in result["paired"]:
        b, a, c = (pair[k] for k in ("tile_budget", "policy", "control"))
        differences = np.array([(float(choice[s,b,a]["net_gain"]) - float(choice[s,b,c]["net_gain"])) / int(r["visible_outputs"])
                                for s, r in baselines.items() if int(r["visible_outputs"])])
        rng = np.random.default_rng(cfg["bootstrap_seed"])
        ids = rng.integers(len(differences), size=(cfg["bootstrap_repetitions"], len(differences)))
        simulated = differences[ids].mean(axis=1)
        np.testing.assert_allclose([pair["mean_scene_difference"], pair["ci95_low"], pair["ci95_high"]],
                                   [differences.mean(), *np.percentile(simulated, [2.5,97.5])], rtol=0, atol=1e-12)
        assert pair["better_scenes"] == (differences>0).sum() and pair["worse_scenes"] == (differences<0).sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    receipt = doc(args.run / "run.json")
    assert receipt["stage"] == STAGE and receipt["status"] == "completed"
    for key, value in receipt["output_sha256"].items():
        assert digest(args.run / Path(key).name) == value
    setup = doc(args.run / "setup.json")
    for name in ("run.json", "by-scene.csv", "matches.npz", "scenes.json"):
        assert digest(args.previous / name) == receipt["input_sha256"][f"{setup['prior_run']}/{name}"]
    cfg = doc(SPEC)[STAGE]
    assert digest(SPEC) == receipt["source_sha256"][SPEC.relative_to(SPEC.resolve().parents[2]).as_posix()]
    scenes = setup["scenes"]
    clock = timing(args.run / "timings.csv", [r["scene"] for r in scenes], cfg)
    tiles, base, original, partitions = point_scores(args.run, args.previous, scenes, clock, cfg)
    selection = check_choices(args.run, tiles, base, cfg)
    result = doc(args.run / "result.json")
    check_summary(result, selection, original, cfg)
    audit = dict(status="passed", run_sha256=digest(args.run / "run.json"), output_hashes=len(receipt["output_sha256"]),
                 scenes=len(scenes), scored_scenes=result["scored_scenes"], verified_tiles=sum(map(len,tiles.values())),
                 measured_runs=sum(map(len,clock.values())) * cfg["timed_repetitions"], checked_held_out_fits=len(scenes),
                 checked_budget_rows=len(selection), checked_summary_rows=len(result["budget"]), checked_paired_rows=len(result["paired"]),
                 tiled_minus_full_height_by_native_support=partitions)
    with args.receipt.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
