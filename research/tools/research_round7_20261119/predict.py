"""Freeze trainQ and mobile stereo selections before opening reference maps."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

from assets import ASSETS, INPUTS, SCENES
from protocol import OLD, ROOT, dev_core, document, event, fingerprints
from stereo_audit import load_arrays
from stereo_experiment import DATASET, family, gray, pair_candidates, parse_middlebury_calibration, usable
from stereo_pilots import consistency
from transfer import FILLS, hole_graph, selectors
from votes import POLICIES, TRAIN_MARGIN, match_window, propagate, sample_votes, self_check

ASSET_CONFIG = dev_core.PILOTS/"dav2-assets.json"
CURRENT_CONFIG = OLD/"models/stereo_risk_recommended.json"
RESIDUAL_CONFIG = dev_core.OUT/"stereo-006/result.json"
DAV2_REPO = ROOT/"sources/repositories/depth-anything-v2-pilot"


def mobile_model():
    import torch

    asset = document(ASSET_CONFIG)
    checkpoint = ROOT/Path(asset["checkpoint"])
    actual = subprocess.check_output(["git", "-C", str(DAV2_REPO), "rev-parse", "HEAD"], text=True).strip()
    assert actual == asset["code_ref"]
    differences = subprocess.check_output(["git", "-C", str(DAV2_REPO), "diff", "--name-only",
                                          "HEAD", "--", "depth_anything_v2"], text=True)
    untracked = subprocess.check_output(["git", "-C", str(DAV2_REPO), "ls-files", "--others",
                                       "--exclude-standard", "--", "depth_anything_v2"], text=True)
    assert not differences.strip() and all(Path(name).suffix == ".pyc" for name in untracked.splitlines())
    assert dev_core.legacy.sha(checkpoint) == asset["checkpoint_sha256"]
    sys.path.insert(0, str(DAV2_REPO))
    from depth_anything_v2.dpt import DepthAnythingV2

    model = DepthAnythingV2(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model = model.cuda().eval()
    return model, checkpoint, dict(code_ref=actual, cuda=torch.cuda.get_device_name(), torch=torch.__version__)


def mobile_inputs(left, right, calib, model):
    from aiaa3201_depth.part1_stereo import build_matcher
    import torch

    lg, rg = [cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) for rgb in (left, right)]
    matcher, _ = build_matcher("sgbm", calib)
    observed = matcher.compute(lg, rg).astype(np.float32)/16
    reverse = matcher.compute(rg[:, ::-1].copy(), lg[:, ::-1].copy())[:, ::-1].astype(np.float32)/16
    lr, _, in_frame = consistency(observed, reverse, lg, rg, calib)
    trusted = usable(observed, calib) & in_frame & (lr <= 1)
    with torch.inference_mode():
        relative = model.infer_image(cv2.cvtColor(left, cv2.COLOR_RGB2BGR), input_size=518)
    continuous = document(CURRENT_CONFIG)["config"]
    existing_spec = document(RESIDUAL_CONFIG)["candidates"]
    earlier = min(existing_spec, key=lambda r: r["inner_family_CV"])
    residue = dict(field=earlier["field"], amplitude=earlier["all_development_amplitude"])
    simple, residual, current, _, _ = pair_candidates(left, observed, relative, trusted, calib, continuous, residue)
    match, strength = match_window(gray(left), gray(right), calib["ndisp"], 7)
    return dict(initial=observed, simple=simple, residual=residual, current=current,
                correlation_match=match, correlation_strength=strength)


def quarter_images(left, right, calib):
    height, width = left.shape[:2]
    assert left.shape == right.shape
    assert sorted((height, width)) == sorted((calib["height"], calib["width"]))
    assert height % 4 == width % 4 == 0
    w, h = width//4, height//4
    size = w, h
    rgb = [cv2.resize(image, size, interpolation=cv2.INTER_AREA) for image in (left, right)]
    reduced = dict(calib, width=w, height=h, ndisp=np.ceil(calib["ndisp"]/4), doffs=calib["doffs"]/4,
                   focal_px=calib["focal_px"]/4, cx_px=(calib["cx_px"]+.5)/4-.5, cy_px=(calib["cy_px"]+.5)/4-.5)
    return *rgb, reduced


def select_maps(a, left, right, calib, p, margin):
    holes, anchors = p["whole_labels"] > 0, p["anchors"]
    fills = np.stack([a[name] for name in FILLS])
    current, match = a["current"], a["correlation_match"]
    assert np.array_equal(~holes, usable(a["initial"], calib))
    assert np.array_equal(anchors, holes & (a["correlation_strength"] >= margin) & (match > 0))
    assert np.isfinite(fills).all() and (fills > 0).all()
    assert all(np.array_equal(fill[~holes], a["initial"][~holes]) for fill in fills)
    report = {f"fill_{k}": a[k] for k in FILLS} | {"initial":a["initial"], "match":match, "anchors":anchors,
              "whole_labels":p["whole_labels"], "surface_labels":p["surface_labels"], "pointwise":p["pointwise"]}
    large, strength = match_window(gray(left), gray(right), calib["ndisp"], 11)
    joint = anchors & (strength >= margin) & (abs(match-large) <= 1)
    report.update(window_agree=joint, large_match=large, large_strength=strength)
    surface = hole_graph(holes, cv2.cvtColor(left, cv2.COLOR_RGB2BGR), a["simple"])
    for mode, graph in (("whole", None), ("surface", surface)):
        groups = p[f"{mode}_labels"]
        supports = sample_votes(groups, anchors, joint, a["correlation_strength"])
        report[f"{mode}_supports"] = np.stack([supports[name] for name in POLICIES])
        predicted = [propagate(holes, p, graph, groups, support, match, fills) for support in supports.values()]
        assert np.array_equal(predicted[0], p[mode]), mode
        assert all(np.array_equal(guess[anchors], p["pointwise"][anchors]) and not guess[~holes].any()
                   for guess in predicted)
        report[f"{mode}_choices"] = np.stack(predicted)
    assert np.array_equal(report["fill_current"], current)
    return report


def evaluate(run, mode, previous, sixth, assets):
    self_check()
    assert mode in ("train", "mobile")
    prior_inputs = previous/"stereo-inputs-002"
    last_audit = previous/"stereo-audit-002"
    prior_predict = sixth/"predict-001"
    runtime = dict(opencv=cv2.__version__, numpy=np.__version__)
    if mode == "train":
        old = document(prior_inputs/"result.json")
        scenes = old["scenes"]
        paths = [DATASET/"data"/name for name in scenes]
        base = [prior_inputs/"arrays"/f"{s}.npz" for s in scenes]
        prior_maps = [prior_predict/"arrays"/f"{s}.npz" for s in scenes]
        margin_spec = last_audit/"held_family_margins.json"
        receipts = [prior_inputs/"result.json", prior_predict/"result.json", margin_spec]
        expected = {**old["input_sha256"], **old["array_sha256"], **document(prior_predict/"result.json")["array_sha256"],
                    **document(previous/"DELIVERY_QA.json")["published_sha256"]}
        margins = {r["held_family"]: r["selected"]["margin"] if r["selected"] else np.inf
                   for r in document(margin_spec) if r["matcher"] == "correlation"}
        assert np.median(list(margins.values())) == TRAIN_MARGIN
    else:
        asset_receipt = assets/"result.json"
        assert document(assets/"run.json")["status"] == "completed"
        source = document(asset_receipt)
        assert tuple(source["scenes"]) == SCENES
        scenes = SCENES
        paths = [ASSETS/s for s in scenes]
        base, prior_maps = [], []
        model, checkpoint, model_receipt = mobile_model()
        runtime.update(model_receipt)
        receipts = [asset_receipt, checkpoint, ASSET_CONFIG, CURRENT_CONFIG, RESIDUAL_CONFIG]
        expected = source["assets_sha256"]
    filenames = [*receipts, *base, *prior_maps, *(path/name for path in paths for name in INPUTS)]
    hashes = fingerprints(filenames)
    for path, expected_hash in expected.items():
        if path in hashes:
            assert hashes[path] == expected_hash, path
    (run/"arrays").mkdir()
    ledger = []
    for scene, path in zip(scenes, paths, strict=True):
        images = [cv2.cvtColor(cv2.imread(str(path/f"im{i}.png")), cv2.COLOR_BGR2RGB) for i in (0, 1)]
        calib = parse_middlebury_calibration(path/"calib.txt")
        calibration_dimensions_match = images[0].shape[:2] == (calib["height"], calib["width"])
        if mode == "mobile":
            left, right, calib = quarter_images(*images, calib)
            margin = TRAIN_MARGIN
            a = mobile_inputs(left, right, calib, model)
            p = selectors(a, cv2.cvtColor(left, cv2.COLOR_RGB2BGR), margin)
        else:
            left, right = images
            margin = margins[family(scene)]
            a = load_arrays(prior_inputs/"arrays"/f"{scene}.npz")
            p = load_arrays(prior_predict/"arrays"/f"{scene}.npz")
        report = select_maps(a, left, right, calib, p, margin)
        np.savez_compressed(run/"arrays"/f"{scene}.npz", **report)
        summary = dict(scene=scene, family=family(scene) if mode == "train" else scene,
                       margin=margin, width=left.shape[1], height=left.shape[0],
                       calibration_dimensions_match=calibration_dimensions_match,
                       original=int(report["anchors"].sum()), joint=int(report["window_agree"].sum()))
        ledger.append(summary)
        event("votes_predicted", **summary)
    dev_core.csvout(run/"scenes.csv", ledger)
    return dict(scenes=ledger, input_sha256=hashes, runtime=runtime, methods=POLICIES,
                array_sha256=fingerprints(sorted((run/"arrays").glob("*.npz"))))

