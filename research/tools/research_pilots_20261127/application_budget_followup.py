"""Test sparse occlusion queries on NYUv2 scenes excluded from the matched repair experiment."""

from collections import defaultdict
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np

from application_repair_budget import ROSTER
from pilot_io import ROOT, document, dev_core, run
from nyu_boundary_audit import load_maps
from nyu_boundary_card import CAMERA, CROP, FIXED_DISTANCES, REFERENCE_TIE, intrinsics, placement
from protocol import DATA, DEVELOPMENT, OLD, OLD_INPUTS, cv_tables, scene_sample
from nyu_experiments import clicks_from_rgb


STAGE = "application-budget-followup"
SPEC = Path(__file__).with_name("application_budget_followup_spec.json")


def main():
    ids, groups, folds, models, _ = cv_tables()
    excluded = [r["id"] for r in document(ROSTER)]
    cfg = document(SPEC)[STAGE]
    cases = scene_sample(ids, groups, folds, cfg["scene_count"], excluded)
    assert not ({groups[i] for i in cases} & {groups[i] for i in excluded})
    paths = [DATA, ROSTER, OLD_INPUTS, CAMERA, CAMERA.with_name("source.json"),
             OLD / "calibration-risk-003/outer_models.json"]
    paths += [DEVELOPMENT / "raw_predictions" / f"{i:04d}.npy" for i in cases]
    modules = ("application_repair_budget", "nyu_boundary_audit", "nyu_boundary_card", "protocol", "nyu_experiments")
    with run(STAGE, Path(__file__), paths, [Path(sys.modules[m].__file__) for m in modules], SPEC) as (out, cfg):
        camera = intrinsics()
        rng = np.random.default_rng(cfg["seed"])
        left, top, right, bottom = CROP
        rows = []
        with h5py.File(DATA, "r") as store:
            for idx in cases:
                rgb, _, depth, _, raw = load_maps(store, idx, models[str(folds[idx])]["risk_strict"])
                disparity = np.log(depth.clip(.001, 10.0))
                gradient = np.hypot(cv2.Sobel(disparity, cv2.CV_32F, 1, 0), cv2.Sobel(disparity, cv2.CV_32F, 0, 1))
                for name, position in clicks_from_rgb(rgb).items():
                    for z in cfg["meters"]:
                        op = next(k for k,v in FIXED_DISTANCES.items() if v == z)
                        _, _, (x0,y0,x1,y1) = placement(depth, position, op, camera)
                        region = np.s_[max(top,y0):min(bottom,y1), max(left,x0):min(right,x1)]
                        pred = depth[region].flatten()
                        ref = raw[region].flatten()
                        edge = gradient[region].flatten()
                        valid = dev_core.valid_gt(ref) & (abs(ref - z) > REFERENCE_TIE)
                        if not valid.any():
                            continue
                        correct_front = ref < z
                        prior = pred < z
                        wrong = valid & (prior != correct_front)
                        proximity = abs(np.log(pred.clip(.001, 10.)) - np.log(z))
                        orderings = {"uniform": rng.permutation(len(ref)), "near_predicted_threshold": np.argsort(proximity, kind="stable"),
                                     "depth_edges": np.argsort(-edge, kind="stable")}
                        noise = rng.normal(size=len(ref))
                        for policy, order in orderings.items():
                            for budget in cfg["budgets"]:
                                at = order[:budget]
                                originally_wrong = wrong[at]
                                for sigma in cfg["noise_m"]:
                                    updated = ref[at] + sigma * noise[at] < z
                                    wrong_after = valid[at] & (updated != correct_front[at])
                                    fixed = originally_wrong & ~wrong_after
                                    harmed = ~originally_wrong & wrong_after
                                    rows.append(dict(id=idx, scene=groups[idx], click=name, distance=z, policy=policy,
                                         actual_budget=len(at), requested_budget=budget, noise_m=sigma,
                                         scored=int(valid.sum()), baseline_wrong=int(wrong.sum()), supported=int(valid[at].sum()),
                                         fixed=int(fixed.sum()), harmed=int(harmed.sum()),
                                         net_per_query=float((fixed.sum()-harmed.sum()) / len(at))))
        table = defaultdict(list)
        for r in rows:
            key = tuple(r[k] for k in ("policy","requested_budget","noise_m"))
            table[key].append(r)
        summary = []
        for (policy, budget, sigma), items in sorted(table.items()):
            annotated = defaultdict(list)
            for row in items:
                annotated[row["scene"]].append(row["net_per_query"])
            summary.append(dict(policy=policy, budget=budget, noise_m=sigma, placements=len(items), scenes=len(annotated),
                                supported=sum(r["supported"] for r in items), total=sum(r["actual_budget"] for r in items),
                                fixed=sum(r["fixed"] for r in items), harmed=sum(r["harmed"] for r in items),
                                net_per_query=float(np.mean([np.mean(case) for case in annotated.values()]))))
        assert len({row["placements"] for row in summary}) == 1
        dev_core.csvout(out / "decisions.csv", rows)
        dev_core.csvout(out / "summary.csv", summary)
        dev_core.dump(out / "result.json", dict(independent_scenes=len(cases), ids=cases, summary=summary))


if __name__ == "__main__":
    main()
