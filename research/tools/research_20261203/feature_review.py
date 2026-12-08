"""Replay archived heads and test a matched 14-input PCA/appearance pair on identical labels."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"

from collections import Counter
import math
import sys

import h5py
import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file, save_file

from evidence import ROOT, PILOTS, OUT, DEV, read, save, digest, csvrows, table, by_group, interval
sys.path.insert(0, str(ROOT / "tools/research_pilots_20261127"))
import pilot_io
from protocol import CI, DATA, DEVELOPMENT
from depth_curve import sample_apply

SRC = PILOTS / "nyu-frozen-feature-head-005"
LABELS = PILOTS / "nyu-lora-001"
DEST = OUT / "feature-head-review-001"
CFG = read(ROOT / "tools/research_pilots_20261127/nyu_frozen_feature_head_spec.json")["nyu-frozen-feature-head"]
METHODS = ["raw", "few_scale", "few_curve", "strict003", "lora", "frozen_feature_head", "rgb_depth_head", "pca_head", "matched_rgb"]
BANDS = ["all", "under_2", "2_to_4", "4_to_6", "6_plus"]


def network(dim):
    return nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, 1))


def correct(net, x, base):
    return (base * torch.exp(net(x).squeeze(-1).clamp(-.7, .7))).clamp(.001, 10.)


def fitted(features, base, gt, fold):
    seed = CFG["train_seed"] + 10 * fold
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = network(14)
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    mu = features.mean(axis=(0, 1))
    sd = np.maximum(features.std(axis=(0, 1)), 1e-5)
    x = torch.from_numpy((features - mu) / sd)
    base, gt = (torch.from_numpy(a) for a in (base, gt))
    optimizer = torch.optim.AdamW(net.parameters(), lr=CFG["learning_rate"], weight_decay=0.)
    history = []
    for epoch in range(CFG["epochs"]):
        losses = []
        for ix in rng.permutation(len(x)).reshape(-1, CFG["images_per_update"]):
            optimizer.zero_grad(set_to_none=True)
            z = correct(net, x[ix], base[ix])
            loss = (z / gt[ix] - 1).abs().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), CFG["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
    return net.eval(), mu, sd, history


def apply_head(net, feat, mu, sd, raw):
    with torch.inference_mode():
        return correct(net, torch.from_numpy((feat.astype("float32") - mu) / sd),
                       torch.from_numpy(raw)).numpy()


def archived(fold, name, dim):
    net = network(dim)
    state = load_file(str(SRC / f"{name}-head-fold-{fold}.safetensors"))
    net.load_state_dict({k.removeprefix("layers."): v for k, v in state.items()})
    with np.load(SRC / f"{name}-normalization-fold-{fold}.npz") as p:
        return net.eval(), p["mean"], p["scale"]


def order_stats(z, gt, base):
    # Fixed disjoint pixel pairs. Require 10% separation in measured depth.
    actual = np.sign(gt[0::2] - gt[1::2])
    valid = np.maximum(gt[0::2], gt[1::2]) >= 1.1 * np.minimum(gt[0::2], gt[1::2])
    ok = valid & (np.sign(z[0::2] - z[1::2]) == actual)
    old = valid & (np.sign(base[0::2] - base[1::2]) == actual)
    close = gt < 2
    q, p = z < 2, base < 2
    return dict(order_total=int(valid.sum()), order_base_wrong=int((valid & ~old).sum()),
                order_fixed=int((ok & ~old).sum()), order_lost=int((old & ~ok).sum()),
                threshold_fixed=int(((q == close) & (p != close)).sum()),
                threshold_lost=int(((q != close) & (p == close)).sum()))


def block_stats(z, gt, base, xy):
    # Regular 4x4 blocks on the archived normalized coordinates, at least 32 points.
    cell = np.clip(np.floor((xy+1)*2), 0, 3).astype(int)
    key = cell[:, 0] + 4*cell[:, 1]
    ids = [np.flatnonzero(key == k) for k in range(16)]
    kept = [ix for ix in ids if len(ix) >= 32]
    med = np.array([[np.median(v[ix]) for v in (z, gt, base)] for ix in kept])
    a, b = np.triu_indices(len(med), 1)
    large = np.maximum(med[a,1], med[b,1]) >= 1.1*np.minimum(med[a,1], med[b,1])
    direction = np.sign(med[a,1]-med[b,1])
    orig = np.sign(med[a,2]-med[b,2]) == direction
    new = np.sign(med[a,0]-med[b,0]) == direction
    return dict(block_total=int(large.sum()), block_base_wrong=int((large & ~orig).sum()),
                block_fixed=int((large & ~orig & new).sum()), block_lost=int((large & orig & ~new).sum()))


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    run = read(SRC / "run.json")
    checks = {}
    for family in ("output_sha256", "source_sha256", "input_sha256"):
        for path, expected in run[family].items():
            candidate = ROOT / path
            if not candidate.exists():
                candidate = SRC / path
            actual = digest(candidate)
            assert actual == expected, (family, path)
        checks[family] = len(run[family])
    print("Manifest verified", checks, flush=True)
    plan, fits = read(LABELS / "label-plan.json"), read(LABELS / "output-fits.json")
    manifest = read(DEV / "input_manifest.json")
    scenes = manifest["group_by_id"]
    ids = manifest["development_ids"]
    assert set(ids) == {i for f in plan for i in f["held_ids"]} and len(set(ids)) == 795
    epochs = csvrows(SRC / "training-epochs.csv")
    assert all(sorted(int(r["epoch"]) for r in epochs if r["fold"] == str(f) and r["method"] == name)
               == list(range(1,13)) for f in range(5) for name in ("frozen_feature", "rgb_depth"))
    train = np.load(LABELS / "training-labels.npz")
    cached = np.load(DEV / "calibration-003/samples.npz")
    ci_p, ci_g = cached["p"], cached["g"]
    positions = {int(i): n for n, i in enumerate(cached["ids"])}
    train_x, train_l = [np.load(SRC / ("training-"+s+".npy"), mmap_mode="r") for s in ("features", "low-dimensional")]
    rows, diagnostics, folds = [], [], []
    with h5py.File(DATA) as h:
        for f, roster in enumerate(plan):
            train_ids = train["ids"][f]
            assert list(train_ids) == roster["train_ids"] and len(set(roster["train_scenes"])) == 24
            assert set(roster["train_scenes"]).isdisjoint(roster["held_scenes"])
            assert roster["train_scenes"] == [scenes[str(i)] for i in train_ids]
            assert roster["held_scenes"] == [scenes[str(i)] for i in roster["held_ids"]]
            for j, i in enumerate(train_ids):
                ix = train["flat_indices"][f,j]
                assert len(np.unique(ix)) == len(ix) == 1024
                np.testing.assert_array_equal(h["depths"][i].T[CI].ravel()[ix], train["truth"][f,j])
                np.testing.assert_array_equal(np.load(DEVELOPMENT / "raw_predictions" / f"{i:04d}.npy")[CI].ravel()[ix], train["raw"][f,j])
            pack = dict(np.load(SRC / f"evaluation-fold-{f}.npz"))
            assert list(pack["ids"]) == roster["held_ids"] and len(pack["ids"]) == 159
            pos = [positions[int(i)] for i in pack["ids"]]
            for key, ref in (("raw",ci_p),("truth",ci_g)):
                np.testing.assert_array_equal(ref[pos], pack[key])
            assert all(int(manifest["fold_by_id"][str(i)]) == f for i in pack["ids"])
            tr = train_x[f].reshape(-1,768).astype("float32")
            center = tr.mean(axis=0)
            tr -= center
            eig, vec = np.linalg.eigh(tr.T @ tr / (len(tr)-1))
            proj = np.ascontiguousarray(vec[:, -14:][:, ::-1])
            pca = (tr @ proj).reshape(24,1024,14)
            pca_net, pm, ps, ph = fitted(pca, train["raw"][f], train["truth"][f], f)
            rgb_net, rm, rs, rh = fitted(train_l[f], train["raw"][f], train["truth"][f], f)
            np.savez(DEST / f"transform-{f}.npz", center=center, components=proj, pca_mean=pm, pca_std=ps, rgb_mean=rm, rgb_std=rs)
            for k, net in (("pca",pca_net),("rgb",rgb_net)):
                save_file(net.state_dict(), str(DEST / f"{k}-{f}.safetensors"))
            historical = [archived(f,"feature",768), archived(f,"rgb-depth",14)]
            xs, ls = [np.load(SRC / f"evaluation-{s}-fold-{f}.npy", mmap_mode="r") for s in ("features","low-dimensional")]
            gain, low = [], []
            biggest = [0.,0.]
            for j, i in enumerate(pack["ids"]):
                base, gt = pack["raw"][j], pack["truth"][j]
                x, l = xs[j].astype("float32"), ls[j]
                for k, (feat, name) in enumerate(((x,"frozen_feature_head"),(l,"rgb_depth_head"))):
                    net, mu, sd = historical[k]
                    replay = apply_head(net, feat, mu, sd, base)
                    biggest[k] = max(biggest[k], float(np.max(np.abs(replay - pack[name][j]))))
                gain.append(apply_head(pca_net, (x-center) @ proj, pm, ps, base))
                low.append(apply_head(rgb_net, l, rm, rs, base))
                pred = {k:pack[k][j] for k in METHODS if k in pack}
                pred.update(pca_head=gain[-1], matched_rgb=low[-1])
                pred.update({k:sample_apply(base[None], fits[str(f)][key])[0] for k,key in (("few_scale","scale"),("few_curve","curve"))})
                for method in METHODS:
                    z = np.clip(pred[method], .001, 10.).astype(float)
                    error = abs(z / gt.astype(float) - 1.)
                    info = dict(id=int(i), scene=scenes[str(i)], fold=f, method=method)
                    diagnostics.append(dict(**info, **order_stats(z,gt,np.clip(base,.001,10)), **block_stats(z, gt, np.clip(base,.001,10),l[:,3:5])))
                    for band, mask in zip(BANDS,(np.ones(len(gt), bool), gt<2,(gt>=2)&(gt<4),(gt>=4)&(gt<6),gt>=6)):
                        if mask.any():
                            rows.append(dict(**info, band=band, pixels=int(mask.sum()), absrel=float(error[mask].mean())))
            assert max(biggest) < 1e-4, biggest
            np.savez_compressed(DEST / f"predictions-{f}.npz", ids=pack["ids"], pca_head=gain, matched_rgb=low)
            folds.append(dict(fold=f, explained_variance=float(eig[-14:].sum()/eig.sum()), cpu_replay_max_abs_m=biggest,
                              pca_epoch_loss=ph, rgb_epoch_loss=rh))
            print("Verified fold", f, biggest, flush=True)
    table(DEST / "absrel-by-image.csv", rows)
    table(DEST / "order-by-image.csv", diagnostics)
    summary, effects, diagnostic = {}, {}, {}
    reference = {(r["method"],r["band"]):r["absrel"] for r in read(SRC / "result.json")["summaries"]}
    for band in BANDS:
        current = [r for r in rows if r["band"] == band]
        summary[band] = {}
        for m in METHODS:
            v = [r for r in current if r["method"] == m]
            val = float(np.mean(by_group([r["absrel"] for r in v], [r["scene"] for r in v])))
            summary[band][m] = val
            if (m,band) in reference:
                assert abs(reference[m,band]-val)<1e-8, (m,band,val,reference[m,band])
    for m in METHODS:
        v = [r for r in rows if r["band"]=="all" and r["method"]==m]
        for b in ("raw","few_scale","matched_rgb"):
            w = [r for r in rows if r["band"]=="all" and r["method"]==b]
            assert [r["id"] for r in v] == [r["id"] for r in w]
            d = np.array([i["absrel"]-j["absrel"] for i,j in zip(v,w)])
            scene_delta = by_group(d,[r["scene"] for r in v])
            comparison = interval(scene_delta, CFG["bootstrap_seed"] + METHODS.index(m))
            if b=="raw" and m in METHODS[1:7]:
                archived_ci = next(a for a in read(SRC/"result.json")["paired_scene_bootstrap_vs_raw"] if a["method"]==m)
                np.testing.assert_allclose(comparison["ci95"], [archived_ci["ci95_low"],archived_ci["ci95_high"]], atol=1e-9)
            effects[m+"-"+b] = dict(**comparison, better_images=int((d<0).sum()), worse_images=int((d>0).sum()), worse_2pp=int((d>.02).sum()))
        di = [r for r in diagnostics if r["method"]==m]
        diagnostic[m] = {k:sum(r[k] for r in di) for k in di[0] if k not in ("fold","id","scene","method")}
    save(DEST/"result.json", dict(checks=checks, scenes=len(set(scenes[str(i)] for i in ids)), held_images=len(ids),
                                  parameters=[49281,1025,1025], folds=folds, absrel=summary, effects=effects, local=diagnostic,
                                  code=digest(__import__("pathlib").Path(__file__))))
    print("Saved", DEST, flush=True)


if __name__ == "__main__":
    main()

