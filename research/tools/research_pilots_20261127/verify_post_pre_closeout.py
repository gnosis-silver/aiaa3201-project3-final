"""Verify completed post-Pre receipts and independently total key result tables."""

from collections import defaultdict
import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PILOTS = ROOT / "outputs/part3/research-pilots-20261127"
OUT = ROOT / "outputs/part3/post-pre-closeout-20261202"
FORMAL = ROOT / "outputs/part2/part2a_nyu/test-frozen-20261114-001"
RUNS = (
    "course-video-diagnostics-001", "application-repair-budget-001",
    "application-budget-followup-001", "stereo-candidate-ledger-001",
    "nyu-model-complement-001", "nyu-model-complement-holdout-001",
    "video-thin-recovery-002", "course-video-stream-001", "stereo-confidence-004",
    "stereo-view-controls-001", "video-alignment-gates-001", "alternate-depth-transfer-001",
    "stereo-hole-transfer-001",
)
VIDEO = ROOT / "outputs/part2/part2b_video/comparison-dav2-vda-001"
APP = ROOT / "outputs/part3/continuation-20261112/application-delivery-001"


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def get(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def tally(rows, fields):
    return {k:sum(int(r[k]) for r in rows) for k in fields}


def check_receipts(archive):
    summary = []
    for name in RUNS:
        folder = PILOTS / name
        receipt = get(folder/"run.json")
        assert receipt["status"] == "completed", name
        verified = {"input_sha256":0,"source_sha256":0,"output_sha256":0}
        source_snapshots = []
        unavailable = []
        for kind in verified:
            for relative, expected in receipt[kind].items():
                path = ROOT / relative
                if kind == "source_sha256":
                    snapshot = folder / "source_snapshot" / path.name
                    if snapshot.is_file() and digest(snapshot)==expected:
                        if not path.is_file() or digest(path)!=expected:
                            source_snapshots.append(relative)
                        path=snapshot
                if not path.is_file() and archive:
                    unavailable.append(relative)
                    continue
                assert path.is_file(), path
                assert digest(path)==expected, (name,kind,relative)
                verified[kind] += 1
        assert verified["output_sha256"] >= 2
        for file in ("FROZEN_PLAN.json","RESULTS.json"):
            path = FORMAL / file
            assert receipt["input_sha256"][path.relative_to(ROOT).as_posix()] == digest(path)
        summary.append(dict(run=name, files_verified=verified, omitted_in_archive=sorted(unavailable), earlier_source_snapshots=sorted(source_snapshots)))
    return summary


def check_app():
    d = PILOTS/"application-budget-followup-001"
    result = get(d/"result.json")
    records = table(d/"decisions.csv")
    queried = {}
    for row in result["summary"]:
        key = (row["policy"],row["budget"],row["noise_m"])
        data = [r for r in records if (r["policy"],int(r["requested_budget"]),float(r["noise_m"]))==key]
        counts = tally(data,("supported","actual_budget","fixed","harmed"))
        assert len(data)==row["placements"]
        assert (counts["supported"],counts["actual_budget"],counts["fixed"],counts["harmed"]) == (
            row["supported"],row["total"],row["fixed"],row["harmed"])
        if key[1:] == (16,.03):
            queried[key[0]] = data
    scene_order = sorted({r["scene"] for r in records})
    assert len(scene_order) == result["independent_scenes"] == 60
    averages = {}
    for policy, cases in queried.items():
        grouped = defaultdict(list)
        for r in cases:
            grouped[r["scene"]].append((int(r["fixed"])-int(r["harmed"]))/int(r["actual_budget"]))
        averages[policy] = np.array([np.mean(grouped[s]) for s in scene_order])
    sample = np.random.default_rng(32011216).integers(60,size=(10000,60))
    output = {}
    for alt in ("uniform","depth_edges"):
        diff = averages["near_predicted_threshold"]-averages[alt]
        output[alt] = dict(scene_average_net_repairs_per_query=float(diff.mean()),
                          paired_scene_interval_95=np.quantile(diff[sample].mean(axis=1),[.025,.975]).tolist(),
                          positive_scenes=int((diff>0).sum()))
    paired = [r for r in get(PILOTS/"application-repair-budget-001/result.json")["summary"]
              if r["support"]=="fully_matched" and r["distance"]=="all"]
    assert len(paired)==4 and {r["cases"] for r in paired}=={15}
    return output


def check_stereo():
    d = PILOTS/"stereo-confidence-004"
    r = get(d/"result.json")
    candidates = table(PILOTS/"stereo-candidate-ledger-001/by-candidate.csv")
    rank = table(d/"rankings.csv")
    calibration = table(d/"probability-bins.csv")
    for s in r["selection"]:
        chosen=[a for a in rank if a["cohort"]==s["cohort"] and a["policy"]==s["policy"] and float(a["fraction"])==s["fraction"]]
        assert all(tally(chosen,("accepted","supported","correct","wrong","unverified","no_answer"))[key]==s[key]
                   for key in ("accepted","supported","correct","wrong","unverified","no_answer"))
        assert s["accepted"] == s["wrong"] + s["correct"] + s["unverified"]
    for s in r["shared_reference"]:
        chosen=[a for a in candidates if a["cohort"]==s["cohort"] and a["candidate"]==s["candidate"] and a["region"]=="common"]
        c=tally(chosen,("points","correct","output","bad4"))
        assert (s["reference"],s["within1"],s["wrong_over1"],s["absent"]) == (
            c["points"], c["correct"], c["output"]-c["correct"], c["points"]-c["output"])
    for cohort in {t["cohort"] for t in rank}:
        supports = [g for g in rank if g["cohort"]==cohort and g["policy"]=="uniform" and float(g["fraction"])==.5]
        assert sum(int(x["scored_pool"]) for x in supports) == sum(int(x["points"]) for x in calibration if x["cohort"]==cohort)
    return len(rank)


def check_models():
    cohorts = []
    for key in ("nyu-model-complement-001","nyu-model-complement-holdout-001"):
        d = PILOTS/key
        r = get(d/"result.json")
        scores = table(d/"scores.csv")
        ids = {(a["scene"],a["id"]) for a in scores}
        assert len({s for s,_ in ids})==len(ids)==r["images"]==60
        cohorts.append({s for s,_ in ids})
        for method, values in r["models"].items():
            data = [a for a in scores if a["method"] == method]
            assert len(data)==60
            recall = sum(int(row["found_sensor_confirmed_edges"]) for row in data)/sum(int(row["sensor_confirmed_edges"]) for row in data)
            precision = sum(int(row["correct_predicted_edges"]) for row in data)/sum(int(row["predicted_edges"]) for row in data)
            assert np.isclose(recall,values["sensor_recall"]) and np.isclose(precision,values["precision"])
            assert np.isclose(np.mean([float(a["AbsRel"]) for a in data]),values["AbsRel"])
    assert cohorts[0].isdisjoint(cohorts[1])
    return sum(len(c) for c in cohorts)


def check_video():
    import cv2

    d = PILOTS/"course-video-stream-001"
    timing = table(d/"timing.csv")
    recorded = get(d/"result.json")
    for policy in recorded["policies"]:
        future = policy["future"]
        chosen = [r for r in timing if int(r["future"])==future]
        assert [int(r["frame"]) for r in chosen] == list(range(70))
        assert all(int(r["source_available"]) == min(int(r["frame"])+future,69) for r in chosen)
        assert np.isclose(float(chosen[-1]["arrival_to_result_ms"]), policy["last_result_ms"])
    results = {}
    for name,path,fps,frames in (("course_comparison",VIDEO/"rgb_dav2_vda_comparison.mp4",24,70),
                                ("course_detail",PILOTS/"course-video-diagnostics-001/course-detail.mp4",None,None)):
        if not path.exists():
            continue
        cap = cv2.VideoCapture(str(path))
        assert cap.isOpened()
        playback = cap.get(cv2.CAP_PROP_FPS)
        count = 0
        while cap.grab():
            count += 1
        cap.release()
        assert count > 0
        if fps is not None:
            assert count == frames and abs(playback-fps) < 1e-6
        results[name] = dict(frames=count,fps=playback)
    return results


def pack_demo():
    OUT.mkdir(parents=True,exist_ok=True)
    bundle = OUT/"depth_results.zip"
    items = {
        "course_rgb_dav2_vda.mp4":VIDEO/"rgb_dav2_vda_comparison.mp4",
        "course_comparison_metadata.json":VIDEO/"comparison_metadata.json",
        "click_focus_comparison.png":APP/"example/result_comparison.png",
        "click_focus_output.png":APP/"example/result.png",
        "click_focus_parameters.json":APP/"example/result.png.json",
    }
    assert all(p.is_file() for p in items.values())
    with ZipFile(bundle.with_suffix(".tmp"),"w",compression=ZIP_DEFLATED) as file:
        for name,source in items.items():
            file.write(source,name)
    bundle.with_suffix(".tmp").replace(bundle)
    with ZipFile(bundle) as file:
        assert file.testzip() is None
        assert set(file.namelist()) == set(items)
        entries = {name:hashlib.sha256(file.read(name)).hexdigest() for name in items}
    assert entries == {name:digest(path) for name,path in items.items()}
    return dict(sha256=digest(bundle), entries=entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",action="store_true",help="Verify available artifacts in the Git handoff")
    parser.add_argument("--build-demo",action="store_true",help="Pack and check local inference examples")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    report = dict(receipts=check_receipts(args.archive), application=check_app(), stereo_rows=check_stereo(),
                  independent_nyu_scenes=check_models(), video=check_video())
    if args.build_demo:
        report["demo"]=pack_demo()
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(verified=len(report["receipts"]),**{key:value for key,value in report.items() if key!="receipts"}),indent=2))


if __name__=="__main__":
    main()
