"""Compare placement decisions and illustrate paired real-scene changes."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from nyu import CROP, DATA, ROOT, SOURCES, Box, Camera, CLEAR, HIT, STATES, current_depth, cv_tables, dev_core, document, evidence, fingerprints, footprint

HERE = Path(__file__).resolve().parent
OUTPUT = ROOT/"outputs/part3/round10-20261119"
METHODS = (("reference", "center"), ("sensor", "state"), ("unidepth", "center"), ("unidepth", "state"),
           ("calibrated", "center"), ("calibrated", "state"))
SUBSETS = ("all", "same_surface_sensor_hit", "sensor_clear", "center_clear_hit", "sensor_supported_center_clear_hit")


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def key(row):
    return float(row["tolerance_m"]), int(row["id"]), int(row["query_id"])


def paired_tables(score):
    data = defaultdict(dict)
    for row in rows(score/"per_placement.csv"):
        group = data[key(row)]
        assert row["source"] not in group
        group[row["source"]] = row
    support = {key(r): r for r in rows(score/"sensor_agreement.csv")}
    assert support.keys() == data.keys()
    return data, support


def membership(r, s):
    edge = r["state"] == HIT and r["center"] == CLEAR
    confirmed_hit = s["shared_hit_block_2x2"] == "True"
    confirmed_clear = s["shared_clear"] == "True"
    return dict(zip(SUBSETS, (True, confirmed_hit, confirmed_clear, edge, edge and confirmed_hit), strict=True))


def matrices(data, sensor):
    groups = defaultdict(Counter)
    scenes = defaultdict(set)
    for idx, sources in data.items():
        r = sources["reference"]
        for subset, included in membership(r, sensor[idx]).items():
            if included:
                scenes[idx[0], subset].add(r["scene"])
                for source, rule in METHODS:
                    groups[idx[0], subset, source, rule][r["state"], sources[source][rule]] += 1
    out = []
    for (eps, subset, source, rule), counts in sorted(groups.items()):
        for state in STATES:
            s = {f"predicted_{category}": counts[state, category] for category in STATES}
            out.append(dict(tolerance_m=eps, subset=subset, source=source, rule=rule, reference=state, boxes=sum(s.values()),
                            subset_scenes=len(scenes[eps,subset]), **s))
    return out


def changes(data, sensor):
    counts = defaultdict(Counter)
    transitions = defaultdict(Counter)
    scene_counts = defaultdict(Counter)
    for (eps, i, q), sources in data.items():
        r = sources["reference"]
        raw, scaled = sources["unidepth"], sources["calibrated"]
        group = membership(r, sensor[eps,i,q])
        for subset, included in group.items():
            if included:
                transitions[eps,subset,r["state"]][raw["state"], scaled["state"]] += 1
        s = sensor[eps,i,q]
        measures = scene_counts[eps,r["scene"]]
        if group["same_surface_sensor_hit"]:
            measures["sensor_hits"] += 1
            for source, prediction in (("unidepth", raw), ("calibrated", scaled)):
                same = int(s[f"{source}_hit_on_supported"]) > 0
                counts[eps][f"{source}_sensor_confirmed_hit_anywhere"] += prediction["state"] == HIT
                counts[eps][f"{source}_sensor_confirmed_hit_at_same_pixels"] += same
                measures[f"{source}_hit_at_same_pixels"] += same
                if group["sensor_supported_center_clear_hit"]:
                    counts[eps][f"{source}_sensor_edge_hit_at_same_pixels"] += same
            if scaled["state"] == HIT and raw["state"] != HIT:
                counts[eps]["new_hits_on_supported_boxes"] += 1
                counts[eps]["new_hits_at_same_supported_pixels"] += int(s["calibrated_hit_on_supported"]) > 0
        for source, prediction in (("unidepth", raw), ("calibrated", scaled)):
            if prediction["state"] == HIT and prediction["hit_block_2x2"] == "False":
                counts[eps][f"{source}_hits_removed_by_2x2_on_reference_{r['state']}"] += 1
        if r["state"] == CLEAR:
            measures["reference_clear"] += 1
            measures["unidepth_false_hit"] += raw["state"] == HIT
            measures["calibrated_false_hit"] += scaled["state"] == HIT
    shifts = [dict(tolerance_m=e, subset=subset, reference=ref, original=a, calibrated=b, boxes=counts[a,b])
              for (e,subset,ref), counts in sorted(transitions.items()) for a in STATES for b in STATES]
    paired = []
    rng = np.random.default_rng(32011121)
    for eps, c in sorted(counts.items()):
        cohort = [measures for (e,_), measures in sorted(scene_counts.items()) if e == eps]
        c["scene_count"] = len(cohort)
        sampled = rng.integers(0, len(cohort), size=(4000,len(cohort)))
        for name, denominator in (("hit_at_same_pixels", "sensor_hits"), ("false_hit", "reference_clear")):
            delta = np.array([m[f"calibrated_{name}"]-m[f"unidepth_{name}"] for m in cohort])
            totals = np.array([m[denominator] for m in cohort])
            boot = delta[sampled].sum(axis=1)/totals[sampled].sum(axis=1)
            low, high = np.percentile(boot, [2.5, 97.5])
            paired.append(dict(tolerance_m=eps, metric=name, changes=int(delta.sum()), boxes=int(totals.sum()),
                               diff=delta.sum()/totals.sum(), lower_95=low, upper_95=high,
                               scenes_improved=int((delta > 0).sum()) if name == "hit_at_same_pixels" else int((delta < 0).sum()),
                               scenes_worsened=int((delta < 0).sum()) if name == "hit_at_same_pixels" else int((delta > 0).sum())))
    return shifts, {e: dict(c) for e,c in counts.items()}, paired


def choose_examples(data, sensor):
    recoveries, false_alarms = [], []
    for idx, sources in data.items():
        if idx[0] != .02:
            continue
        r, raw, scaled = (sources[k] for k in ("reference", "unidepth", "calibrated"))
        s = sensor[idx]
        if scaled["state"] != HIT or scaled["hit_block_2x2"] != "True" or raw["state"] != CLEAR:
            continue
        if r["center"] == CLEAR and s["shared_hit_block_2x2"] == "True" and int(s["calibrated_hit_on_supported"]) > 0:
            recoveries.append((int(s["calibrated_hit_on_supported"])/int(r["rays"]), idx))
        if s["shared_clear"] == "True":
            false_alarms.append((int(scaled["hit_pixels"])/int(r["rays"]), idx))
    return {"recovered_edge": max(recoveries)[1], "new_false_collision": max(false_alarms)[1]}


def shaded(rgb, depth, area, eps, show_sensor=False):
    _, hits, through = evidence(depth, area, eps, show_sensor)
    out = rgb.copy()
    tile = out[area.region]
    unresolved = area.inside & ~hits & ~through
    for mask, color, alpha in ((hits,(222,80,28),.67), (through,(42,184,150),.36), (unresolved,(109,114,149),.48)):
        tile[mask] = (1-alpha)*tile[mask] + alpha*np.asarray(color)
    return out


def render_examples(out, queries, data, sensor):
    selected = choose_examples(data, sensor)
    camera = Camera(**queries["camera"])
    _, _, folds, models, _ = cv_tables()
    dev_core.legacy.assert_development([idx[1] for idx in selected.values()])
    records = {}
    fig, axes = plt.subplots(2, 5, figsize=(13.8, 4.9), layout="constrained")
    with h5py.File(DATA, "r") as mat:
        for row_n, (name, (eps, i, q)) in enumerate(selected.items()):
            rgb = mat["images"][i].transpose(2,1,0)
            query = queries["boxes"][q]
            box = Box(**query["box"])
            area = footprint(camera, box, CROP)
            raw = dev_core.legacy.pred(i)
            calibrated, _ = current_depth(raw, i, folds, models, rgb)
            sources = (mat["depths"][i].T, mat["rawDepths"][i].T, np.clip(raw,.001,10.), np.clip(calibrated,.001,10.))
            poly = cv2.convexHull(camera.project(box.corners).astype(np.float32)).reshape(-1,2)
            poly = np.vstack((poly,poly[0]))
            mean = camera.project(box.center)
            horizontal_span = max(98., np.ptp(poly[:,0])*.95, np.ptp(poly[:,1])*1.24)
            stats = data[eps,i,q]
            images = (rgb, *(shaded(rgb, d, area, eps, kind == "sensor") for d,kind in zip(sources,SOURCES,strict=True)))
            names = (f"NYUv2 image {i}", "Filled reference", "Projected sensor", "UniDepthV2", "Calibrated")
            labels = {"hit": "collision", "clear": "clear", "unknown": "unknown"}
            for col, (ax, overlay, title) in enumerate(zip(axes[row_n], images, names, strict=True)):
                ax.imshow(overlay, interpolation="nearest")
                ax.plot(*poly.T, color="#104453", linewidth=2.1)
                ax.plot(*poly.T, color="white", linewidth=.7)
                ax.scatter(*mean, s=13, color="#fff7de", edgecolor="#163842", linewidth=.7, zorder=4)
                ax.set(xlim=(mean[0]-horizontal_span,mean[0]+horizontal_span),
                       ylim=(mean[1]+horizontal_span*.66,mean[1]-horizontal_span*.66))
                ax.set_axis_off()
                subtitle = "recovered edge" if row_n == 0 else "false collision"
                if col:
                    subtitle = labels[stats[SOURCES[col-1]]["state"]]
                ax.set_title(f"{title}\n{subtitle}", fontsize=10.8, loc="left", color="#1e3946")
            records[name] = dict(id=i, query=query, tolerance_m=eps, source_stats=stats, support=sensor[eps,i,q])
    legend = [Patch(facecolor=c,label=n) for c,n in (("#de501c","In box"),("#2ab896","Beyond box"),("#6d7295","Screened, invalid or near boundary"))]
    fig.legend(handles=legend, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(out/"nyu_examples.png", dpi=180, facecolor="white")
    plt.close(fig)
    dev_core.dump(out/"examples.json", records)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("attempt", "queries-attempt", "score-attempt"):
        parser.add_argument(f"--{name}", type=int, default=1)
    args = parser.parse_args()
    if min(args.attempt, args.queries_attempt, args.score_attempt) < 1:
        parser.error("attempt numbers must be positive")
    score, frozen = OUTPUT/f"score-{args.score_attempt:03}", OUTPUT/f"queries-{args.queries_attempt:03}"
    record = document(score/"run.json")
    assert record["status"] == "completed"
    inputs = fingerprints([score/"run.json", frozen/"queries.json", *(ROOT/k for k in record["output_sha256"])])
    assert all(inputs[k] == digest for k,digest in record["output_sha256"].items())
    query_key = (frozen/"queries.json").relative_to(ROOT).as_posix()
    assert inputs[query_key] == document(score/"result.json")["input_sha256"][query_key]
    out = OUTPUT/f"analysis-{args.attempt:03}"
    out.mkdir()
    data, sensor = paired_tables(score)
    matrix = matrices(data,sensor)
    transitions, counts, intervals = changes(data,sensor)
    dev_core.csvout(out/"confusion.csv", matrix)
    dev_core.csvout(out/"transitions.csv", transitions)
    dev_core.csvout(out/"scene_intervals.csv", intervals)
    examples = render_examples(out, document(frozen/"queries.json"), data, sensor)
    dev_core.dump(out/"result.json", dict(status="completed", paired_rows=len(data), confusion_rows=len(matrix),
                  transition_rows=len(transitions), examples={kind: (r["id"],r["query"]["query_id"]) for kind,r in examples.items()},
                  diagnostics=counts, input_sha256=inputs, output_sha256=fingerprints(sorted(out.iterdir())),
                  source_sha256=fingerprints([HERE/"analyze.py", HERE/"geometry.py", HERE/"nyu.py"])))
    print(f"Summarized {len(data)} paired placements and rendered {len(examples)} real examples.")


if __name__ == "__main__":
    main()
