"""Reconcile ledgers and denominators; bind the exact delivered reports, data and code."""
from collections import Counter,defaultdict
from pathlib import Path
import re
from urllib.parse import unquote
import numpy as np
from scipy.io import loadmat

from evidence import ROOT,OUT,PILOTS,DEV,read,save,digest,csvrows,by_group

HERE=Path(__file__).resolve().parent
DF=OUT/"depthfm-evaluation-001"
STABLE=OUT/"depthfm/sdpa640-seed0"
DOC=ROOT/"outputs/Part3研究逐项核对_2026-12-03.md"


def verify_depth():
    official=loadmat(ROOT/"sources/datasets/nyuv2/splits.mat")
    dev=set((official["trainNdxs"].ravel()-1).tolist())
    test=set((official["testNdxs"].ravel()-1).tolist())
    assert len(dev)==795 and len(test)==654 and dev.isdisjoint(test) and 0 in test
    assert dev==set(read(DEV/"input_manifest.json")["development_ids"])
    groups={i:read_groups for i,read_groups in read(DEV/"input_manifest.json")["group_by_id"].items()}
    for ds,n in (("nyu",795),("ibims",100),("stereo",11)):
        maps={p.stem for p in (STABLE/ds).glob("*.npy")}
        assert len(maps)==n
        if ds=="nyu":
            assert set(map(int,maps))==dev
        if ds=="stereo":
            assert maps==set(read(PILOTS/"stereo-thin-structure-001/sites.json"))
            continue
        result=read(DF/(ds+"-result.json"))["cohorts"]["full"]
        assert result["images"]==n
        if ds=="nyu":
            assert result["groups"]==249
        ledger=defaultdict(Counter)
        for name in maps:
            path=STABLE/ds/(name+".npy")
            meta=read(path.with_suffix(".json"))
            row=read(DF/ds/(name+".json"))
            assert meta["sha256"]==digest(path)==row["prediction_sha256"] and row["source_rgb_sha256"]==meta["input_rgb_sha256"]
            v={r["method"]:r for r in row["rows"]}
            for m,r in v.items():
                assert r["image"]==name and r["points"]>0 and r["anchors"]>0
                if ds=="nyu":
                    assert r["group"]==groups[str(int(name))]
                for mode in ("fixed","equal"):
                    c=r[mode]
                    assert c["hit_pred"]<=c["pred"] and c["hit_confirm"]<=c["confirmed"]
                    assert c["hit_confirm"]-v["strict"][mode]["hit_confirm"]==c["donor_only"]-c["base_only"]
                    if mode=="equal":
                        assert c["pred"]==v["strict"][mode]["pred"]
                    ledger[m,mode].update(c)
        for m,score in result["scores"].items():
            for mode in ("fixed","equal"):
                assert dict(ledger[m,mode])==score[mode]["counts"]
    pair=read(DF/"stereo-result.json")["scores"]
    assert pair["all/rod/depthfm"]["n"]==16 and pair["all/print/depthfm"]["n"]==37
    sens=read(DF/"sensitivity.json")
    assert len(sens)==5 and sens["nyu/edge640-seed0"]["images"]==4
    assert all(r["images"]==12 for k,r in sens.items() if "edge640" not in k)
    return dict(development=795,external_ibims=100,real_stereo_scenes=11,test_debug_id=0,formal_test_images_scored=0)


def verify_tables():
    head=read(OUT/"feature-head-review-001/result.json")
    assert head["checks"]=={"output_sha256":43,"source_sha256":7,"input_sha256":817} and head["held_images"]==795
    assert all(max(r["cpu_replay_max_abs_m"])<1e-4 for r in head["folds"])
    for m,d in head["local"].items():
        assert d["block_fixed"]<=d["block_base_wrong"]<=d["block_total"]
    for ds,count in (("nyu",160),("ibims",100)):
        score=csvrows(OUT/"pair-risk-001"/(ds+"-scores.csv"))
        den=defaultdict(set)
        for r in score:
            den[r["image"],r["domain"],r["coverage"]].add((r["eligible"],r["accepted"]))
            assert int(r["wrong"])<=int(r["accepted"])
        assert len(den)==count*8 and all(len(v)==1 for v in den.values())
        reports=read(OUT/"pair-risk-001"/(ds+"-query-result.json"))
        queries=defaultdict(list)
        for row in csvrows(OUT/"pair-risk-001"/(ds+"-query-replay.csv")):
            answered,judged,wrong=(int(row[k]) for k in ("answered","judged","wrong"))
            assert wrong<=judged<=answered and answered*2==int(row["candidates"])==4096
            assert answered==judged+int(row["tie"])+int(row["no_reference"])
            queries[row["domain"]+"/"+row["method"]].append(row)
        assert set(queries)==set(reports)
        for key,rows in queries.items():
            score=reports[key]
            assert len({r["image"] for r in rows})==count
            for k in ("answered","judged","wrong","tie","no_reference"):
                assert score[k]==sum(int(r[k]) for r in rows)
            with_reference=[r for r in rows if int(r["judged"])]
            assert score["images_with_reference"]==len(with_reference)
            risk=by_group([int(r["wrong"])/int(r["judged"]) for r in with_reference],[r["group"] for r in with_reference])
            np.testing.assert_allclose([risk.mean(),score["judged"]/score["answered"]],[score["risk"],score["judgeable"]])
    video=read(OUT/"temporal-adapter-001/result.json")
    assert (video["clips"],video["pairs"],video["track_rows"])==(21,423,163915)
    assert len(read(OUT/"temporal-adapter-001/nested-selection.json"))==4
    t=read(OUT/"dense-video-donors-001/result.json")
    assert t["real_profiles"]==75 and len(t["real_recordings"])==2
    events=csvrows(OUT/"dense-video-donors-001/events.csv")
    reference={(r["clip"],r["frame"],r["site"]):int(r["joint"]) for r in events if r["method"]=="vda"}
    observed=defaultdict(Counter)
    visited=defaultdict(set)
    for r in events:
        key=(r["clip"],r["frame"],r["site"])
        assert key not in visited[r["method"]]
        visited[r["method"]].add(key)
        prior=reference[key]
        detected=int(r["joint"])
        group="/".join((r["arm"],r["kind"],"hidden" if r["hidden"]=="True" else "visible",r["method"]))
        observed[group].update(events=1,detected=detected,fixed_vs_vda=int(detected>prior),lost_vs_vda=int(detected<prior))
    assert len(visited)==7 and all(sites==set(reference) for sites in visited.values())
    assert dict(observed)==t["counts"]
    for k,r in t["counts"].items():
        before=t["counts"][k.rsplit("/",1)[0]+"/vda"]["detected"]
        assert r["detected"]==before+r["fixed_vs_vda"]-r["lost_vs_vda"]
    for ds in ("ibims","eth3d"):
        v=read(OUT/"card-foreground-001"/(ds+"-result.json"))
        assert len({r["points"] for k,r in v.items() if k.startswith("all/")})==1
        assert len({r["placements"] for k,r in v.items() if k.startswith("2m/")})==1
    st=read(OUT/"stereo-pseudo-001/result.json")
    for f in st["folds"].values():
        assert set(f["training"]).isdisjoint(f["evaluation"])
    assert len(st["sources"])==26 and len(st["folds"]["all_trainQ"]["evaluation"])==11
    a=read(OUT/"appearance-cues-001/result.json")
    assert a["layouts"]==32 and len(csvrows(OUT/"appearance-cues-001/relief.csv"))==256
    assert a["support"]["platform"]["closer_5cm"]==32
    light=read(OUT/"appearance-cues-001/lighting-observer.json")
    assert light["cases_per_arm"]==64 and light["correct"]=={"correct_light":64,"swapped_light":0}
    return dict(head_scenes=head["scenes"],pair_images=[160,100],recordings=4,synthetic_layouts=t["synthetic_layouts"],real_profiles=t["real_profiles"],
                prior_scene_hashes=len(st["sources"]),appearance_seeds=32)


def verify_guard():
    folder=OUT/"depthfm-guard-001"
    design=read(folder/"design.json")
    assert design["code"]==digest(HERE/"donor_guard.py")
    controls=read(folder/"controls.json")
    data=[r for r in csvrows(folder/"by-image.csv") if r["mode"]=="equal"]
    totals=defaultdict(set)
    for r in data:
        totals[r["dataset"],r["image"]].add((int(r["pred"]),int(r["pixels"])))
    assert len(totals)==220 and all(len(v)==1 for v in totals.values())
    scores=controls["full"]["ibims"]["minus_base_only"]
    assert scores["recall"]["ci95"][0]>0 and scores["precision"]["ci95"][0]>=-.01 and scores["flat_false"]["ci95"][1]<=.0005
    rows=csvrows(folder/"sensitivity-by-image.csv")
    fixed=defaultdict(set)
    for r in rows:
        fixed[r["dataset"],r["mode"]].add(r["image"])
    for ds in ("nyu","ibims"):
        seeds=fixed[ds,"sdpa640-seed19"]
        assert seeds==fixed[ds,"sdpa384-seed0"] and len(seeds)==12 and seeds<=fixed[ds,"sdpa640-seed0"]
        for mode in ("sdpa640-seed0","sdpa640-seed19","sdpa384-seed0"):
            assert controls["sensitivity"][ds+"/"+mode]["images"]==12
    assert len(fixed["nyu","edge640-seed0"])==4
    return {"detail_rule_development_images":120,"detail_rule_external_images":100,"detail_sensitivity_images_each_domain":12}


def main():
    counts=dict(**verify_depth(),**verify_tables(),**verify_guard())
    text=DOC.read_text(encoding="utf-8-sig")
    for label,n,prefix in (("双目",28,"S"),("单图",20,"S"),("视频",24,"V")):
        ids=[]
        for line in text.splitlines():
            if line.startswith("| "+label+" |"):
                ids+=re.findall(prefix+r"\d\d",line.split("|")[2])
        assert sorted(ids)==[f"{prefix}{i:02d}" for i in range(1,n+1)],(label,ids)
    docs=[DOC,OUT/"研究结果与交接.md",HERE/"README.md",ROOT.parent/"temp/aiaa3201-project-2026-current-response.md"]
    for f in docs:
        for target in re.findall(r"\]\(([^)]+)\)",f.read_text(encoding="utf-8-sig")):
            if "://" in target or target.startswith("#"):
                continue
            path=(f.parent/unquote(target.partition("#")[0].strip("<>"))).resolve()
            if path!=OUT/"verified.json":
                assert path.exists(),(f,target)
    files=[p for p in OUT.rglob("*") if p.is_file() and p.name!="verified.json"]
    assert not any(p.suffix in (".tmp",".partial") for p in files)
    sources=[*HERE.glob("*.py"),HERE/"README.md",DOC,ROOT/"sources/SOURCE_REGISTER.md"]
    src=[ROOT/"tools/research_20261202"/f for f in ("video_transfer.py","card_demo.py","mono.py","study_io.py","design.json")]
    src+=[ROOT/"tools/research_pilots_20261127"/f for f in ("nyu_boundary_audit.py","nyu_model_complement.py","video_thin_recovery.py","video_depth_pro_continuous.py","stereo_thin_structure.py","tum_video_geometry.py")]
    frozen=read(STABLE/"model.json")
    assert digest(HERE/"depthfm_infer.py")==frozen["code_sha256"]
    assert digest(ROOT/"sources/checkpoints/depthfm-v1.ckpt")==frozen["model_sha256"]
    assert digest(ROOT/"sources/checkpoints/depthfm-vae/diffusion_pytorch_model.safetensors")==frozen["vae_sha256"]
    save(OUT/"verified.json",dict(status="verified",counts=counts,verified_local_documents=len(docs),
         documents={p.relative_to(ROOT.parent).as_posix():digest(p) for p in docs},
         outputs={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files)},
         code_and_sources={p.relative_to(ROOT).as_posix():digest(p) for p in sorted(set(sources+src))}))
    print("Verified",counts,len(files),"outputs",flush=True)


if __name__=="__main__":
    main()

