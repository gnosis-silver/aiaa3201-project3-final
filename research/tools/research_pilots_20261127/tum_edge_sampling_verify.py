"""Independently score the published TUM four-tap evidence and compare legacy scores."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np


OWNERS = ("DAv2", "VDA")
MODES = ("bilinear", "nearest", "same_surface")
SPEC = Path(__file__).with_name("tum_edge_sampling_spec.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def doc(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read(path, keys):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    bank = {tuple(r[k] for k in keys): r for r in rows}
    assert len(bank) == len(rows), path
    return bank


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)


def typed(row, header):
    return tuple(row[key] for key in header)


def independently_sample(table, cfg, ref):
    a, b = np.modf(table[:,2:4])[0].T
    n = len(table)
    nearest = np.ravel_multi_index(((b>=.5).astype(int), (a>=.5).astype(int)),(2,2))
    weights = np.array([[1-b,b]]).reshape(2,n).T[:,:,None] * np.array([[1-a,a]]).reshape(2,n).T[:,None,:]
    active = weights > 1e-12
    sensor = table[:,6:10].reshape(n,2,2)
    lo, hi = ref["sensor_range_m"]
    valid = (sensor >= lo) & (sensor <= hi)
    target_depth = table[:, 5, None, None]
    sensor_tolerance = np.maximum(ref["pair_depth_absolute_tolerance_m"],
                                  ref["pair_depth_relative_tolerance"] * target_depth)
    compatible = np.abs(sensor - target_depth) <= sensor_tolerance
    compatible &= active & valid
    stroke = np.zeros(n,dtype=bool)
    contiguous = np.zeros(n,dtype=bool)
    for dim in (1,2):
        gap = np.abs(np.diff(sensor,axis=dim))
        lower = np.minimum(np.take(sensor,0,axis=dim), np.take(sensor,1,axis=dim))
        threshold = np.maximum(cfg["edge_absolute_m"], cfg["edge_relative"] * lower)
        present = np.all(active & valid,axis=dim)
        stroke |= np.any(present & (np.squeeze(gap,axis=dim)>=threshold),axis=1)
        contiguous |= np.any(np.all(compatible,axis=dim),axis=1)
    total = np.sum(weights * compatible,axis=(1,2))
    common = total > 0.
    predicted = table[:,12:].reshape(n,2,2,2)
    top = predicted[:,:,0,0] * (1-a[:,None]) + predicted[:,:,0,1] * a[:,None]
    bottom = predicted[:,:,1,0] * (1-a[:,None]) + predicted[:,:,1,1] * a[:,None]
    plain = top * (1-b[:,None]) + bottom * b[:,None]
    rounded = predicted.reshape(n,2,4)[np.arange(n),:,nearest]
    partial = np.full((n,2),np.nan)
    weights_for_model = (weights * compatible)[:,None,:,:]
    partial[common] = (predicted[common]*weights_for_model[common]).sum((2,3)) / total[common,None]
    estimates = np.stack([plain,rounded,partial],axis=-1) - table[:,10:12,None]
    nearest_ok = compatible.reshape(n,4)[np.arange(n),nearest]
    return estimates, stroke, np.any(active & ~valid,axis=(1,2)), common, contiguous, total, nearest_ok


def verify_pairs(folder, metadata, previous, cfg, flow_tolerance):
    index = ("clip","first","last","cohort","group")
    rows = read(folder/"per-pair.csv",index)
    cover = read(folder/"geometry-coverage.csv",index[:3])
    counters = defaultdict(int)
    with (np.load(folder/"four-taps.npz",allow_pickle=False) as points,
          np.load(previous,allow_pickle=False) as legacy):
        for item in metadata["pairs"]:
            name = item["key"]
            ids = item["clip"], str(item["first"]), str(item["last"])
            baseline = legacy[name]
            pose = points[name+"__screened_pose"]
            flow = points[name+"__screened_flow"]
            mixed = points[name+"__edge_check"]
            audit = cover[ids]
            assert int(audit["previous_pose"]) == len(baseline) == len(pose)
            assert int(audit["previous_flow"]) == len(flow) and int(audit["accepted"]) == len(mixed)
            assert (0 <= int(audit["accepted"]) <= int(audit["majority_candidates"]) <= int(audit["mixed_candidates"])
                    <= int(audit["projected_inside"]) <= int(audit["source_candidates"]))
            expected_flow = (baseline[:,1] == 1) & (baseline[:,2] <= flow_tolerance)
            np.testing.assert_array_equal(pose[:,0],baseline[:,0])
            np.testing.assert_array_equal(pose[:,1],expected_flow)
            np.testing.assert_array_equal(flow[:,0],baseline[expected_flow,0])
            for name, table in (("screened_pose",pose),("screened_flow",flow),("edge_check",mixed)):
                estimates, crossed, missing, available, contiguous, weight, nearest_ok = independently_sample(table,cfg,metadata["reference"])
                reference = (table[:,4]-table[:,5])/(table[:,4]*table[:,5])
                edge = table[:,0] == 1
                all_points = np.ones(len(edge),bool)
                if name == "screened_pose":
                    close(estimates[:,:,0],baseline[:,[5,7]])
                    close(reference,baseline[:,3])
                    categories = {"all":all_points,"near_edge":edge,"flow_close_near_edge":edge&expected_flow}
                elif name == "screened_flow":
                    close(estimates[:,:,0],baseline[expected_flow][:,[6,8]])
                    close(reference,baseline[expected_flow,3])
                    categories = {"all":all_points,"near_edge":edge}
                else:
                    assert (crossed|missing).all() and (weight>=cfg["minimum_same_side_weight"]).all() and contiguous.all()
                    assert (crossed.sum(),missing.sum()) == (int(audit["accepted_cross"]),int(audit["accepted_gap"]))
                    categories = {"cross":crossed,"cross_only":crossed&~missing,"gap_only":missing&~crossed,
                                  "strict_cross":crossed&(weight>=cfg["strict_same_side_weight"])}
                counters[name] += len(table)
                for group, mask in categories.items():
                    row = rows.pop((*ids,name,group))
                    use = mask & available
                    counts = tuple(int(a.sum()) for a in [mask,use,crossed&mask,missing&mask,mask&~nearest_ok])
                    assert counts == tuple(map(int,typed(row,("points","matched","confirmed_cross","missing_taps","nearest_disagrees"))))
                    close(float(row["zero_change_error_sum"]),np.abs(reference[use]).sum())
                    for m, owner in enumerate(OWNERS):
                        gain,span = item["fits"][owner]
                        for j,sampler in enumerate(MODES):
                            guess = estimates[use,m,j]
                            close(float(row[f"{owner}_{sampler}_error_sum"]),np.abs(gain*guess-reference[use]).sum())
                            close(float(row[f"{owner}_{sampler}_residual_sum"]),np.abs(guess).sum()/span)
                    counters["score_rows"] += 1
    assert not rows
    return counters


def check_aggregates(folder, result):
    keys = ("cohort","group","lag")
    records = read(folder/"by-recording.csv",(*keys,"sequence"))
    clips = read(folder/"by-clip.csv",(*keys,"sequence","clip"))
    columns = tuple(f"{model}_{mode}_{score}" for model in OWNERS for mode in MODES for score in ("error","residual"))
    in_recording = defaultdict(list)
    for key,r in clips.items():
        in_recording[key[:-1]].append(r)
    for key,row in records.items():
        members = in_recording[key]
        assert int(row["matched"]) == sum(int(r["matched"]) for r in members)
        for stat in columns:
            if row[stat]:
                close(float(row[stat]),mean(float(r[stat]) for r in members if r[stat]))
    for row in result["summary"]:
        key = row["cohort"], row["group"], str(row["lag"])
        members = [r for tag,r in records.items() if tag[:3] == key and int(r["matched"])]
        assert row["recordings"] == len(members) and row["matched"] == sum(int(r["matched"]) for r in members)
        for stat in columns:
            if members:
                close(row[stat],mean(float(r[stat]) for r in members))
    for row in result["cross_recording_sensitivity"]:
        members = [r for tag,r in records.items() if tag[:3] == ("edge_check","cross",str(row["lag"]))
                   and tag[3] != row["omitted"] and int(r["matched"])]
        assert row["retained_points"] == sum(int(r["matched"]) for r in members)
        for stat in (c for c in columns if c.endswith("_error")):
            close(row[stat],mean(float(r[stat]) for r in members))
    pairs = read(folder/"per-pair.csv",("clip","first","last","cohort","group"))
    for row in result["screened_on_crossing_frame_pairs"]:
        ids = [key[:3] for key,r in pairs.items() if r["lag"] == str(row["lag"]) and key[3:] == ("edge_check","cross")
               and int(r["matched"])]
        by_clip = defaultdict(list)
        for ident in ids:
            point = pairs[(*ident,"screened_pose","near_edge")]
            if int(point["matched"]):
                by_clip[point["sequence"],point["clip"]].append(point)
        grouped = defaultdict(list)
        assert row["matched"] == sum(int(r["matched"]) for b in by_clip.values() for r in b)
        for (sequence,_), clip in by_clip.items():
            total = sum(int(r["matched"]) for r in clip)
            grouped[sequence].append({c:sum(float(r[c+"_sum"]) for r in clip)/total for c in columns})
        assert row["recordings"] == len(grouped)
        for stat in columns:
            close(row[stat],mean(mean(r[stat] for r in clip) for clip in grouped.values()))
    return len(records),len(result["summary"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    folder = args.run
    cfg = doc(SPEC)["tum-edge-sampling"]
    prior = folder.parent/f"video-region-motion-{cfg['regional_attempt']:03d}"/"tum-regional-points.npz"
    prior_index = prior.with_name("inputs.json")
    receipt = doc(folder/"run.json")
    assert receipt["status"] == "completed" and receipt["stage"] == "tum-edge-sampling"
    assert sha(SPEC) == receipt["source_sha256"][f"tools/research_pilots_20261127/{SPEC.name}"]
    key = "outputs/part3/research-pilots-20261127/" + prior.parent.name + "/" + prior.name
    assert sha(prior) == receipt["input_sha256"][key]
    assert sha(prior_index) == receipt["input_sha256"][key.removesuffix(prior.name) + prior_index.name]
    for rel,digest in receipt["output_sha256"].items():
        assert sha(folder/Path(rel).name) == digest
    metadata = doc(folder/"inputs.json")
    counts = verify_pairs(folder,metadata,prior,cfg,doc(prior_index)["retained_tum_point_tolerance_px"])
    result = doc(folder/"result.json")
    by_recording, overall = check_aggregates(folder,result)
    evidence = dict(status="verified", frame_pairs=len(metadata["pairs"]), stored_rows=dict(counts),
                    checked_recording_rows=by_recording, checked_global_rows=overall,
                    run_sha256=sha(folder/"run.json"), result_sha256=sha(folder/"result.json"))
    text = json.dumps(evidence,indent=2) + "\n"
    if args.output:
        with args.output.open("x",encoding="utf-8") as out:
            out.write(text)
    print(text,end="")


if __name__ == "__main__":
    main()
