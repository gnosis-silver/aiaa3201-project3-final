"""Check published receipts and recompute geometry from projected 3D points."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import cache
from hashlib import file_digest, sha256
from math import isclose
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat

from analyze import OUTPUT, METHODS, SUBSETS, paired_tables, rows
from nyu import DATA, ROOT, SOURCES, STATES, TOLERANCES, current_depth, cv_tables, dev_core, document


@cache
def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_receipts(locations):
    inputs, outputs = {}, {}
    for stage, folder in locations.items():
        result = document(folder/"result.json")
        run = result if stage == "analysis" else document(folder/"run.json")
        assert run["status"] == "completed"
        for filename, expected in run["source_sha256"].items():
            path = ROOT/filename if stage == "analysis" else folder/"source_snapshot"/filename
            assert digest(path) == expected
        for source, field, target in ((result,"input_sha256",inputs), (run,"output_sha256",outputs)):
            for filename, expected in source.get(field, {}).items():
                assert digest(ROOT/filename) == expected, filename
                target[filename] = expected
        for filename in ("run.json", "result.json"):
            path = folder/filename
            if path.is_file():
                outputs[path.relative_to(ROOT).as_posix()] = digest(path)
    qa_dir = ROOT/"outputs/part2/part2a_nyu/test-frozen-20261114-001"
    old = document(qa_dir/"QA.json")
    assert old["sample_count"] == 654
    assert digest(qa_dir/"FROZEN_PLAN.json") == old["plan_sha256"]
    assert digest(qa_dir/"RESULTS.json") == old["result_sha256"]
    return dict(checksummed_inputs=len(inputs), published_sha256=outputs, official_654_receipt_verified=True)


def grid(camera):
    y, x = np.indices((camera["height"],camera["width"]), dtype=np.float64)
    return x, y, (x-camera["cx"])/camera["fx"], (y-camera["cy"])/camera["fy"]


def interval_from_faces(box, ray_x, ray_y):
    """Find intersections on all six finite box faces independently."""
    lo, hi = np.array(box["low"]), np.array(box["high"])
    rays = np.stack((ray_x, ray_y, np.ones_like(ray_x)), axis=-1)
    start = np.full(ray_x.shape, np.inf)
    end = np.full(ray_x.shape, -np.inf)
    for axis in range(3):
        other = [j for j in range(3) if j != axis]
        for boundary in (lo[axis], hi[axis]):
            direction = rays[...,axis]
            t = np.divide(boundary, direction, out=np.full(ray_x.shape, -1.), where=direction != 0.)
            projected = rays[...,other]*t[...,None]
            valid = (t > 0) & np.all((projected >= lo[other]) & (projected <= hi[other]), axis=-1)
            start = np.minimum(start, np.where(valid, t, np.inf))
            end = np.maximum(end, np.where(valid, t, -np.inf))
    return start, end


def block_2x2(mask):
    return bool(np.count_nonzero(mask[1:,1:] & mask[:-1,1:] & mask[1:,:-1] & mask[:-1,:-1]))


def counts(depth, start, end, x, y, box, ray_x, ray_y, eps, as_sensor):
    rays = start <= end
    known = rays & np.isfinite(depth) & (depth >= .001) & (depth <= 10.)
    passing = known & (depth-end > eps)
    blocked = known & (start-depth > eps)
    # An in-box first return is a back-projected 3D point inside the queried solid.
    z = depth.astype(np.float64)
    lo, hi = box["low"], box["high"]
    points_inside = ((ray_x*z >= lo[0]) & (ray_x*z <= hi[0]) & (ray_y*z >= lo[1]) & (ray_y*z <= hi[1]))
    touching = known & points_inside & (z-start > eps) & (end-z > eps)
    edge = known & ~(passing | blocked | touching)
    strong = block_2x2(touching)
    collision = strong if as_sensor else bool(touching.any())
    result = "hit" if collision else "clear" if np.array_equal(passing, rays) else "unknown"
    center = "hit" if touching[y,x] else "clear" if passing[y,x] else "unknown"
    summary = dict(state=result, center=center, hit_block_2x2=strong, rays=int(rays.sum()),
                   hit_pixels=int(touching.sum()), clear_pixels=int(passing.sum()), blocked_pixels=int(blocked.sum()),
                   boundary_pixels=int(edge.sum()), invalid_pixels=int((rays & ~known).sum()))
    return summary, touching, passing


def same(row, expected):
    for key, value in expected.items():
        assert row[key] == str(value), (key, row[key], value)


def check_synthetic(directory):
    config = document(directory/"scene_geometry.json")
    _, _, ray_x, ray_y = grid(config["camera"])
    query = config["query"]
    start, end = interval_from_faces(query, ray_x, ray_y)
    stats = {r["case"]:r for r in rows(directory/"cases.csv")}
    with np.load(directory/"observations.npz", allow_pickle=False) as maps:
        for name, solids in config["scenes"].items():
            front = np.full(ray_x.shape, 3.6)
            overlap = 0.
            for box in solids:
                entry, _ = interval_from_faces(box, ray_x, ray_y)
                front = np.minimum(entry, front)
                lengths = [max(0., min(box["high"][i], query["high"][i])-max(box["low"][i],query["low"][i])) for i in range(3)]
                overlap += float(np.prod(lengths))
            depth, rgb = maps[f"{name}_depth"], maps[f"{name}_rgb"]
            assert np.array_equal(depth, front)
            for key, arr in (("depth",depth), ("rgb",rgb)):
                assert sha256(np.ascontiguousarray(arr).tobytes()).hexdigest() == stats[name][f"{key}_sha256"]
            expected, _, _ = counts(depth,start,end,160,120,query,ray_x,ray_y,0.,False)
            same(stats[name], expected)
            assert stats[name]["exact_collision"] == str(overlap > 0.)
            assert isclose(float(stats[name]["overlap_m3"]), overlap, abs_tol=1e-12)
        for a,b in (("hidden_clear","hidden_collision"), ("visible_clear","subpixel_collision")):
            assert stats[a]["exact_collision"] != stats[b]["exact_collision"]
            for kind in ("depth","rgb"):
                assert np.array_equal(maps[f"{a}_{kind}"], maps[f"{b}_{kind}"])
    return len(stats)


def verify_rows(queries, paired, support):
    photo_ids = {i["id"]: i for i in queries["images"]}
    boxes = {q["query_id"]:q for q in queries["boxes"]}
    n = len(photo_ids)*len(boxes)*len(TOLERANCES)
    assert n == len(paired) == len(support) == 70218
    assert len(photo_ids) == len({i["scene"] for i in photo_ids.values()}) == 249
    splits = loadmat(dev_core.legacy.SPLITS, variable_names=["trainNdxs","testNdxs"])
    assert photo_ids.keys() <= set(splits["trainNdxs"].ravel()-1)
    assert set(photo_ids).isdisjoint(splits["testNdxs"].ravel()-1)
    cohort_tally = defaultdict(Counter)
    transitions = Counter()
    changes = defaultdict(Counter)
    scene_tally = defaultdict(Counter)
    for eps in TOLERANCES:
        for i, img in photo_ids.items():
            for q, box in boxes.items():
                entry, source_support = paired[eps,i,q], support[eps,i,q]
                assert entry.keys() == set(SOURCES)
                for source, result in entry.items():
                    same(result, dict(scene=img["scene"],fold=img["fold"],u=box["u"],v=box["v"],rays=box["rays"]))
                    hit, clear, blocked, boundary, invalid = [int(result[k]) for k in
                        ("hit_pixels", "clear_pixels", "blocked_pixels", "boundary_pixels", "invalid_pixels")]
                    assert hit+clear+blocked+boundary+invalid == box["rays"]
                    has_evidence = result["hit_block_2x2"] == "True" if source == "sensor" else hit > 0
                    state = "hit" if has_evidence else "clear" if clear == box["rays"] else "unknown"
                    assert result["state"] == state
                    assert result["center"] != "hit" or hit > 0
                    assert result["center"] != "clear" or clear > 0
                ref, sensor = entry["reference"], entry["sensor"]
                shared = int(source_support["shared_hit_pixels"])
                shared_hit = source_support["shared_hit_block_2x2"] == "True"
                clear = source_support["shared_clear"] == "True"
                assert shared <= min(int(ref["hit_pixels"]),int(sensor["hit_pixels"]))
                assert not shared_hit or (shared >= 4 and ref["state"] == sensor["state"] == "hit")
                assert clear == (ref["state"] == sensor["state"] == "clear")
                edge = ref["center"] == "clear" and ref["state"] == "hit"
                included = [name for name, yes in zip(SUBSETS,(True,shared_hit,clear,edge,edge and shared_hit),strict=True) if yes]
                for subset in included:
                    for source, rule in METHODS:
                        state = (eps, subset, source, rule, ref["state"])
                        cohort_tally[state][entry[source][rule]] += 1
                    transitions[eps,subset,ref["state"],entry["unidepth"]["state"],entry["calibrated"]["state"]] += 1
                rollup = changes[eps]
                sc = scene_tally[eps,img["scene"]]
                sc["num_hit"] += shared_hit
                sc["num_clear"] += ref["state"] == "clear"
                for source in ("unidepth","calibrated"):
                    prediction = entry[source]
                    same_ray = int(source_support[f"{source}_hit_on_supported"])
                    assert 0 <= same_ray <= min(shared, int(prediction["hit_pixels"]))
                    if shared_hit:
                        rollup[f"{source}_sensor_confirmed_hit_anywhere"] += prediction["state"] == "hit"
                        rollup[f"{source}_sensor_confirmed_hit_at_same_pixels"] += same_ray > 0
                        sc[f"{source}_same"] += same_ray > 0
                        if edge:
                            rollup[f"{source}_sensor_edge_hit_at_same_pixels"] += same_ray > 0
                    if ref["state"] == "clear":
                        sc[f"{source}_false"] += prediction["state"] == "hit"
                    if prediction["state"] == "hit" and prediction["hit_block_2x2"] == "False":
                        rollup[f"{source}_hits_removed_by_2x2_on_reference_{ref['state']}"] += 1
                if shared_hit and entry["unidepth"]["state"] != "hit" and entry["calibrated"]["state"] == "hit":
                    rollup["new_hits_on_supported_boxes"] += 1
                    rollup["new_hits_at_same_supported_pixels"] += int(source_support["calibrated_hit_on_supported"]) > 0
    return cohort_tally, transitions, changes, scene_tally


def check_summaries(folder, verified):
    cohort, transitions, changes, scene_tally = verified
    result = document(folder/"result.json")
    for row in rows(folder/"confusion.csv"):
        label = (float(row["tolerance_m"]), *(row[k] for k in ("subset","source","rule","reference")))
        counts = cohort[label]
        same(row, {f"predicted_{s}":counts[s] for s in STATES})
        assert int(row["boxes"]) == counts.total()
    for row in rows(folder/"transitions.csv"):
        key = (float(row["tolerance_m"]), *(row[k] for k in ("subset","reference","original","calibrated")))
        assert int(row["boxes"]) == transitions[key]
    for eps, expected in result["diagnostics"].items():
        differences = changes[float(eps)]
        assert expected["scene_count"] == 249
        assert all(expected[k] == v for k,v in differences.items())
    rng = np.random.default_rng(32011121)
    cache_samples = {}
    for row in rows(folder/"scene_intervals.csv"):
        eps = float(row["tolerance_m"])
        measures = [m for (e,_),m in sorted(scene_tally.items()) if e == eps]
        if eps not in cache_samples:
            cache_samples[eps] = rng.integers(0,249,size=(4000,249))
        sample = cache_samples[eps]
        code, denom = ("same","num_hit") if row["metric"] == "hit_at_same_pixels" else ("false","num_clear")
        delta = np.array([m[f"calibrated_{code}"]-m[f"unidepth_{code}"] for m in measures])
        number = np.array([m[denom] for m in measures])
        low, high = np.percentile(delta[sample].sum(axis=1)/number[sample].sum(axis=1), [2.5,97.5])
        assert isclose(float(row["lower_95"]), low, abs_tol=1e-12) and isclose(float(row["upper_95"]), high, abs_tol=1e-12)
        same(row, dict(changes=int(delta.sum()), boxes=int(number.sum())))


def pixel_checks(queries, examples, paired, support):
    boxes = queries["boxes"]
    _,_,ray_x,ray_y = grid(queries["camera"])
    _,_,folds,models,_ = cv_tables()
    common = [boxes[k] for k in (0,26,62,75,111,140)]
    picks = {next(row["id"] for row in queries["images"] if row["fold"] == fold):common.copy() for fold in set(folds.values())}
    for example in examples.values():
        picks.setdefault(example["id"], []).append(example["query"])
    checked = 0
    with h5py.File(DATA,"r") as mat:
        for i, selected in picks.items():
            rgb = mat["images"][i].transpose(2,1,0)
            raw = dev_core.legacy.pred(i)
            cal,_ = current_depth(raw,i,folds,models,rgb)
            depths = (mat["depths"][i].T, mat["rawDepths"][i].T, np.clip(raw,.001,10.), np.clip(cal,.001,10.))
            for q in selected:
                start,end = interval_from_faces(q["box"],ray_x,ray_y)
                assert np.count_nonzero(start <= end) == q["rays"]
                for eps in TOLERANCES:
                    item = (eps,i,q["query_id"])
                    stats = {}
                    for source, depth in zip(SOURCES,depths,strict=True):
                        stats[source] = counts(depth,start,end,q["u"],q["v"],q["box"],ray_x,ray_y,eps,source=="sensor")
                        same(paired[item][source], stats[source][0])
                    joint = stats["reference"][1] & stats["sensor"][1]
                    same(support[item], dict(shared_hit_pixels=int(joint.sum()), shared_hit_block_2x2=block_2x2(joint)))
                    for source in ("unidepth","calibrated"):
                        same(support[item], {f"{source}_hit_on_supported":int((stats[source][1]&joint).sum()),
                                             f"{source}_clear_on_supported":int((stats[source][2]&joint).sum())})
                    checked += 1
    return sorted(picks), checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = ("synthetic", "queries", "score", "analysis")
    for stage in stages:
        parser.add_argument(f"--{stage}-attempt", type=int, default=1)
    args = parser.parse_args()
    indexes = [getattr(args,f"{stage}_attempt") for stage in stages]
    if min(indexes) < 1:
        parser.error("attempt numbers must be positive")
    loc = {stage:OUTPUT/f"{stage}-{i:03}" for stage,i in zip(stages,indexes,strict=True)}
    receipt = verify_receipts(loc)
    synthetic = check_synthetic(loc["synthetic"])
    queries = document(loc["queries"]/"queries.json")
    data, support = paired_tables(loc["score"])
    examples = document(loc["analysis"]/"examples.json")
    check_summaries(loc["analysis"],verify_rows(queries,data,support))
    ids, rescored = pixel_checks(queries,examples,data,support)
    selected = OUTPUT if indexes == [1]*4 else loc["analysis"]
    dev_core.dump(selected/"DELIVERY_QA.json", dict(status="passed", checked_utc=dev_core.stamp(),
                  selected_runs={stage:p.name for stage,p in loc.items()}, synthetic_cases=synthetic, images=len(queries["images"]),
                  query_poses=len(queries["boxes"]), paired_rows=len(data), score_rows=len(data)*len(SOURCES),
                  sample_ids_rescored=ids, placements_rescored=rescored, verifier_sha256=digest(Path(__file__)), **receipt))
    print(f"Verified {synthetic} synthetic cases, {len(data)} paired placements and {rescored} independent 3D spot checks.")


if __name__ == "__main__":
    main()
