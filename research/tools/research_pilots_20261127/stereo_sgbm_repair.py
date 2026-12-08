"""Test whether local window candidates can repair measured SGBM errors on held-out scenes."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from nyu_card_allocation import fit_predictions, scene_weights
from pilot_io import ROOT, dev_core, document, run
from stereo import consistency, match, usable
from stereo_dense_match import predict_grid
from stereo_surface_gate import (
    EPIPOLAR_SPEC, OUT, PHOTO_SPEC, RADIUS, WINDOW, mobile_scene, rgb_support, scoring_regions, train_scene,
)
from stereo_surface_support import AREA, unpack, weighted_zncc


STAGE = "stereo-sgbm-repair"
SPEC = Path(__file__).with_name("stereo_sgbm_repair_spec.json")
ACTIONS = ("fill", "replace")
MODES = ("photo", "agreement", "scene_holdout", "dataset_holdout")
GROUPS = ("common", "edge", "interior", "outside", "unknown")
FEATURES = ("rgb_arm", "cost", "gap", "roundtrip", "other_window_agrees",
            "mask_fraction", "color_jump", "texture", "disparity_change", "sgbm_roundtrip",
            "candidate_sgbm_roundtrip", "same_window_cost_gain", "sgbm_cost_available")


@dataclass
class Scene:
    cohort: str
    name: str
    base: np.ndarray
    regions: np.ndarray
    strip: int
    oracle: np.ndarray
    points: np.ndarray
    candidates: np.ndarray
    active: np.ndarray
    outcomes: np.ndarray
    features: np.ndarray

    @property
    def key(self):
        return f"{self.cohort}__{self.name}"


def same_window_costs(gray, other, rgb, y, x, original, candidate_cost, side, minimum):
    """Read the original fractional SGBM disparity with each candidate's own left support."""
    gains = np.zeros_like(candidate_cost)
    available = np.zeros(candidate_cost.shape, dtype=bool)
    target_x = x - original
    width = gray.shape[1]
    valid = (original > 0) & (target_x >= RADIUS) & (target_x <= width - 1 - RADIUS)
    packed, _ = rgb_support(rgb, side)
    dy, dx = np.indices((WINDOW, WINDOW)).reshape(2, AREA) - RADIUS
    eligible = np.flatnonzero(valid)
    for start in range(0, len(eligible), 8192):
        keep = eligible[start:start + 8192]
        rows = y[keep, None] + dy
        left = gray[rows, x[keep, None] + dx].astype(np.float64) / 255.
        target = target_x[keep, None] + dx
        lower = np.floor(target).astype(np.int32)
        blend = target - lower
        right = (other[rows, lower] * (1. - blend) +
                 other[rows, np.minimum(lower + 1, width - 1)] * blend) / 255.
        mask = unpack(packed[y[keep] - RADIUS, x[keep] - RADIUS])
        for arm, weights in enumerate((np.ones(mask.shape, dtype=bool), mask)):
            score = weighted_zncc(left, right, weights, weights.sum(axis=1), minimum)
            finite = np.isfinite(score)
            gains[keep[finite], arm] = score[finite] - candidate_cost[keep[finite], arm]
            available[keep[finite], arm] = True
    return gains, available


def prepare_scene(item, old, dense, photo, epipolar, side, prior, cfg):
    cohort, name = item["cohort"], item["scene"]
    left, right, gt, visibility, cal, _ = train_scene(name) if cohort == "trainQ" else mobile_scene(name, photo)
    limit = int(cal["ndisp"])
    lg, grids, _ = predict_grid(left, right, limit, side, prior, dense["row_batch"], dense["column_batch"], dense["device"])
    rg = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)
    native, sgbm = match(lg, rg, cal, "none")
    base = np.where(usable(native, cal), native, -1)
    np.testing.assert_array_equal(base, old["sgbm_native"])
    strip = sgbm["numDisparities"]
    reflected, _ = match(rg[:, ::-1].copy(), lg[:, ::-1].copy(), cal, "none")
    reverse = np.ascontiguousarray(reflected[:, ::-1])
    pad = (RADIUS, RADIUS)
    proposals = []
    for field, policy in (("full", "full7"), ("rgb", "rgb_all")):
        proposed = np.where(grids[f"{field}_kept"], grids[f"{field}_winner"], -1).astype(np.int16)
        proposed = np.pad(proposed, pad, constant_values=-1)
        np.testing.assert_array_equal(proposed, old[policy])
        proposals.append(proposed)
    proposals = np.stack(proposals, axis=-1)

    active = (proposals > 0) & (np.arange(gt.shape[1])[:, None] >= strip)
    active &= (base[..., None] <= 0) | (abs(proposals - base[..., None]) >= cfg["minimum_disparity_change_px"])
    y, x = np.where(active.any(axis=2))
    coordinates = np.ravel_multi_index((y, x), gt.shape).astype(np.int32)
    original = base[y, x]
    candidate = proposals[y, x]
    loc = (y - RADIUS, x - RADIUS)
    pooled = {field: np.column_stack([grids[f"{name}_{field}"][loc] for name in ("full", "rgb")])
              for field in ("cost", "gap", "roundtrip")}
    agree = (candidate > 0).all(axis=1) & (abs(candidate[:, 0] - candidate[:, 1]) <= cfg["agreement_px"])
    tilt, has_cost = same_window_costs(lg, rg, left, y, x, original, pooled["cost"], side,
                                      prior["minimum_patch_variance"])
    old_lr, _, _ = consistency(base, reverse, lg, rg, cal)
    cand_lr = []
    for arm in range(2):
        alternative_lr, _, _ = consistency(proposals[..., arm].astype(np.float32), reverse, lg, rg, cal)
        cand_lr.append(alternative_lr[y, x].clip(0, 5))
    shared = lambda values: np.broadcast_to(np.asarray(values)[:, None], candidate.shape)
    features = np.stack((
        np.broadcast_to(np.array([0, 1]), candidate.shape), pooled["cost"], pooled["gap"], pooled["roundtrip"],
        shared(agree), shared(grids["mask_fraction"][loc]), shared(grids["color_jump"][loc]),
        shared(grids["local_contrast"][loc]),
        np.where(original[:, None] > 0, abs(candidate - original[:, None]), 0),
        shared(old_lr[y, x].clip(0, 5)), np.column_stack(cand_lr), tilt, has_cost,
    ), axis=2).astype(np.float32)
    assert np.isfinite(features).all()

    # Reference enters only after deciding which coordinates and candidates can be used.
    support = scoring_regions(gt, visibility, lg, limit, epipolar)
    regions = np.zeros(gt.shape, dtype=np.uint8)
    regions[support["interior"]] = 1
    regions[support["depth_edge"]] = 2
    regions[support["outside_right"]] = 3
    good = np.abs(proposals - gt[..., None]) <= prior["reference_tolerance_px"]
    correct = (proposals > 0) & good & support["common"][..., None]
    oracle = (proposals[..., 0] > 0).astype(np.uint8) | (proposals[..., 1] > 0).astype(np.uint8) * 2
    oracle |= correct[..., 0].astype(np.uint8) * 4 | correct[..., 1].astype(np.uint8) * 8
    bad = (candidate > 0) & (abs(candidate - gt[y, x, None]) > 4) & support["common"][y, x, None]
    flags = active[y, x].astype(np.uint8) | correct[y, x].astype(np.uint8) * 2 | bad.astype(np.uint8) * 4
    return Scene(cohort, name, base, regions, strip, oracle, coordinates, candidate, active[y, x], flags, features)


def candidate_actions(scene):
    fill = scene.base.ravel()[scene.points] <= 0
    return {"fill": fill, "replace": ~fill}


def fit_models(scenes, parent_masks, cfg):
    rng = np.random.default_rng(cfg["seed"])
    fits = {}
    for action in ACTIONS:
        features, utility, names, cohorts = [], [], [], []
        for scene in scenes:
            scoreable = np.isin(scene.regions.ravel()[scene.points], (1, 2))
            possible = np.flatnonzero(scoreable & candidate_actions(scene)[action])
            cap = min(len(possible), cfg["training_positions_per_scene_and_action"])
            chosen = np.sort(rng.choice(possible, cap, replace=False))
            coords = scene.points[chosen]
            chosen_active = scene.active[chosen]
            target = 2. * ((scene.outcomes[chosen] & 2) != 0) - 1.
            present = scene.base.ravel()[coords] > 0
            original = (parent_masks[scene.key].ravel()[coords] & 2) != 0
            baseline = 2. * original - present
            features.append(scene.features[chosen][chosen_active])
            utility.append((target - baseline[:, None])[chosen_active])
            names.extend([scene.key] * chosen_active.sum())
            cohorts.extend([scene.cohort] * chosen_active.sum())
        x, y = np.concatenate(features).astype(np.float64), np.concatenate(utility)
        names, cohorts = np.array(names), np.array(cohorts)
        _, _, weights = scene_weights(names)
        for mode, fold in (("scene_holdout", names), ("dataset_holdout", cohorts)):
            _, fit = fit_predictions(x, y, fold, names, weights, cfg["ridge_penalty"])
            for row in fit:
                fits[action, mode, row["fold"]] = row
    return fits


def rank_candidates(scene, action, fits):
    positions = np.flatnonzero(candidate_actions(scene)[action])
    features = scene.features[positions].astype(np.float64)
    valid = scene.active[positions]
    columns = {name: features[..., i] for i, name in enumerate(FEATURES)}
    if action == "fill":
        photo = -columns["cost"]
        confirm = 3. * columns["other_window_agrees"] + columns["gap"]
    else:
        photo = np.where(columns["sgbm_cost_available"] > 0., columns["same_window_cost_gain"], -2.01)
        confirm = columns["sgbm_roundtrip"] - columns["candidate_sgbm_roundtrip"]
    scores = {"photo": photo, "agreement": confirm}
    for mode, fold in (("scene_holdout", scene.key), ("dataset_holdout", scene.cohort)):
        fit = fits[action, mode, fold]
        assert scene.key in fit["heldout_scenes"] and scene.key not in fit["fit_scenes"]
        if mode == "dataset_holdout":
            assert all(not name.startswith(scene.cohort + "__") for name in fit["fit_scenes"])
        adjusted = (features - fit["feature_mean"]) / fit["feature_sd"]
        beta = fit["coefficients"]
        scores[mode] = beta[0] + adjusted @ beta[1:]
    for name, raw in scores.items():
        score = np.where(valid, raw, -np.inf)
        arm = score.argmax(axis=1)
        ordered_score = score[np.arange(len(arm)), arm]
        assert np.isfinite(ordered_score).all()
        order = np.lexsort((scene.points[positions], -ordered_score))
        chosen = np.column_stack((positions[order], arm[order])).astype(np.int32)
        yield name, chosen, ordered_score[order]


def row_counts(scene, old, action, mode, budget, selected):
    coords = scene.points[selected[:, 0]]
    flags = scene.outcomes[selected[:, 0], selected[:, 1]]
    assert (flags & 1 != 0).all()
    current = scene.regions.ravel()[coords]
    original = old.ravel()[coords]
    new_good, old_good = (flags & 2) != 0, (original & 2) != 0
    new_bad4, old_bad4 = (flags & 4) != 0, (original & 4) != 0
    scores = (np.isin(current, (1, 2)), current == 2, current == 1, current == 3, current == 0)
    full = scene.regions
    domains = (np.isin(full, (1, 2)), full == 2, full == 1, full == 3, full == 0)
    for name, sample, domain in zip(GROUPS, scores, domains, strict=True):
        repaired = (new_good & ~old_good & sample).sum()
        damaged = (old_good & ~new_good & sample).sum()
        changed = sample.sum()
        accountable = name in ("common", "edge", "interior")
        yield dict(cohort=scene.cohort, scene=scene.name, action=action, policy=mode, budget=budget, group=name,
                   region_pixels=int(domain.sum()), edits=int(changed), repaired=int(repaired), damaged=int(damaged),
                   new_bad4=int((new_bad4 & ~old_bad4 & sample).sum()),
                   removed_bad4=int((old_bad4 & ~new_bad4 & sample).sum()),
                   wrong_final=int((~new_good & sample).sum()) if accountable else None,
                   utility=int(2 * (repaired - damaged) - (changed if action == "fill" else 0)) if accountable else None)


def oracle_rows(scene, previous):
    e = scene.regions == 2
    common = np.isin(scene.regions, (1, 2))
    left = np.arange(scene.base.shape[1]) < scene.strip
    kept = (previous & 1) != 0
    good = (previous & 2) != 0
    domains = (("common", common), ("edge", e), ("inner", scene.regions == 1),
               ("edge_left_strip", e & left), ("edge_beyond_strip", e & ~left))
    for name, mask in domains:
        for issue, valid in (("wrong", kept & ~good), ("hole", ~kept)):
            index = scene.oracle[mask & valid]
            correct = (index & 12) != 0
            yield dict(cohort=scene.cohort, scene=scene.name, group=name, issue=issue, pixels=len(index),
                       has_candidate=int((index & 3 != 0).sum()), full_correct=int((index & 4 != 0).sum()),
                       rgb_correct=int((index & 8 != 0).sum()), either_correct=int(correct.sum()),
                       rgb_only_correct=int(((index & 12) == 8).sum()))


def evaluate(scenes, parent_masks, fits, cfg):
    oracle, outcomes, evidence = [], [], {}
    for scene in scenes:
        old = parent_masks[scene.key]
        evidence[f"{scene.key}/oracle"] = scene.oracle
        evidence[f"{scene.key}/points"] = scene.points
        evidence[f"{scene.key}/outcomes"] = scene.outcomes
        oracle.extend(oracle_rows(scene, old))
        for action in ACTIONS:
            orders = {name: (picks, scores) for name, picks, scores in rank_candidates(scene, action, fits)}
            learned_order, learned_scores = orders["scene_holdout"]
            amount = {f"{fraction:.3f}": min(round(scene.base.size * fraction), len(learned_order))
                      for fraction in cfg["image_edit_fractions"]}
            amount["positive"] = int((learned_scores >= cfg["minimum_predicted_utility"]).sum())
            for mode, (ranking, _) in orders.items():
                evidence[f"{scene.key}/{action}/{mode}"] = ranking[:max(amount.values())]
                for label, count in amount.items():
                    outcomes.extend(row_counts(scene, old, action, mode, label, ranking[:count]))
        print(f"{scene.key}: {len(scene.points):,} eligible coordinates outside native search strip", flush=True)
    return oracle, outcomes, evidence


def summarize(rows, cfg):
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[name] for name in ("cohort", "action", "policy", "budget", "group"))
        groups[key].append(row)
    stats = []
    rng = np.random.default_rng(cfg["seed"])
    for key, values in sorted(groups.items()):
        group = dict(zip(("cohort", "action", "policy", "budget", "group"), key))
        if group["group"] in ("outside", "unknown"):
            continue
        net = np.array([100. * (r["repaired"] - r["damaged"]) / r["region_pixels"] for r in values])
        rngs = rng.integers(0, len(values), (cfg["bootstrap_repetitions"], len(values)))
        totals = {name: sum(r[name] for r in values) for name in
                  ("edits", "repaired", "damaged", "wrong_final", "new_bad4", "removed_bad4", "utility")}
        stats.append(dict(**group, **totals, net_correct_pp=float(net.mean()),
                          interval_pp=np.quantile(net[rngs].mean(axis=1), [.025, .975])))
    return stats


def plot(folder, summary, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {"photo": ("#7C5547", "Photometric cost"), "agreement": ("#B08143", "Agreement"),
              "scene_holdout": ("#277267", "Learned, hold out scene"),
              "dataset_holdout": ("#416E98", "Learned on other dataset")}
    figure, axes = plt.subplots(2, 2, figsize=(10, 6.7), layout="constrained", sharex=True)
    for row, cohort in enumerate(("trainQ", "mobile2021")):
        for col, action in enumerate(ACTIONS):
            axis = axes[row, col]
            for mode, (color, title) in styles.items():
                rows = [r for r in summary if (r["cohort"], r["action"], r["policy"], r["group"]) ==
                        (cohort, action, mode, "edge") and r["budget"] != "positive"]
                rows.sort(key=lambda r: float(r["budget"]))
                axis.plot([100. * float(r["budget"]) for r in rows], [r["net_correct_pp"] for r in rows],
                          color=color, marker="o", label=title)
            axis.axvline(100. * cfg["primary_fraction"], color="#838891", linewidth=.7, linestyle="--")
            axis.axhline(0, color="#838891", linewidth=.7)
            axis.set(title=f"{cohort} | {'Fill holes' if action == 'fill' else 'Replace emitted values'}",
                     xlabel="Maximum edits (% of image)", ylabel="Net correct on depth edges (pp)")
            axis.grid(alpha=.2)
    axes[0, 0].legend(frameon=False, fontsize=8)
    figure.suptitle("Repairing SGBM beyond its native left search strip")
    figure.savefig(folder / "sgbm-repair-budget.png", dpi=155)
    plt.close(figure)


def main():
    cfg = document(SPEC)[STAGE]
    old = OUT / f"stereo-surface-dense-{cfg['dense_attempt']:03d}"
    receipt = document(old / "run.json")
    verified = old.with_name(f"stereo-surface-dense-verification-{cfg['dense_attempt']:03d}.json")
    assert receipt["status"] == "completed"
    assert document(verified)["run_sha256"] == dev_core.legacy.sha(old / "run.json")
    roster = document(old / "result.json")
    dense = roster["settings"]
    views = [(item, old / f"disparity-{item['key']}.npz") for item in roster["scenes"]]
    gate_path = OUT / f"stereo-surface-gate-{dense['gate_attempt']:03d}/result.json"
    gate = document(gate_path)["settings"]
    support = OUT / f"stereo-surface-support-{gate['support_attempt']:03d}/result.json"
    side = document(support)["settings"]
    search = OUT / f"stereo-ambiguity-{side['previous_attempt']:03d}/result.json"
    prior = document(search)["settings"]
    assert prior["reference_tolerance_px"] == 1.
    photo = document(PHOTO_SPEC)["stereo-photometry"]
    epipolar = document(EPIPOLAR_SPEC)["stereo-epipolar"]
    inputs = [old / f for f in ("run.json", "result.json", "score-masks.npz")]
    inputs.extend([verified, gate_path, support, search, PHOTO_SPEC, EPIPOLAR_SPEC, *(path for _, path in views)])
    assets = {path: digest for path, digest in receipt["input_sha256"].items() if path.startswith("sources/datasets/")}
    inputs.extend(ROOT / name for name in assets)
    helpers = [Path(sys.modules[name].__file__) for name in
               ("nyu_card_allocation", "stereo", "stereo_dense_match", "stereo_surface_gate", "stereo_surface_support")]
    with run(STAGE, Path(__file__), inputs, helpers, SPEC) as (folder, cfg):
        bound = document(folder / "run.json")["input_sha256"]
        assert all(bound[name] == digest for name, digest in assets.items())
        carry = receipt["output_sha256"]
        assert all(bound[name] == carry[name] for name in bound.keys() & carry.keys())
        cv2.setNumThreads(dense["cpu_threads"])
        torch.set_num_threads(dense["cpu_threads"])
        torch.set_float32_matmul_precision("highest")
        scenes, originals = [], {}
        with np.load(old / "score-masks.npz", allow_pickle=False) as evidence:
            for item, path in views:
                with np.load(path, allow_pickle=False) as old_maps:
                    scene = prepare_scene(item, old_maps, dense, photo, epipolar, side, prior, cfg)
                assert np.array_equal(scene.regions, evidence[f"{scene.key}/regions"])
                originals[scene.key] = evidence[f"{scene.key}/states"][roster["score_policies"].index("sgbm_native")]
                assert np.array_equal(scene.base > 0, originals[scene.key] & 1 != 0)
                scenes.append(scene)
                print(f"{scene.key}: recovered baseline and local candidates", flush=True)
        fits = fit_models(scenes, originals, cfg)
        oracle, outcomes, audit = evaluate(scenes, originals, fits, cfg)
        results = summarize(outcomes, cfg)
        dev_core.csvout(folder / "candidate-recovery.csv", oracle)
        dev_core.csvout(folder / "edit-scores.csv", outcomes)
        dev_core.dump(folder / "models.json", [dict(action=key[0], policy=key[1], features=FEATURES, **row)
                                               for key, row in fits.items()])
        np.savez_compressed(folder / "edit-evidence.npz", **audit)
        plot(folder, results, cfg)
        dev_core.dump(folder / "result.json", dict(
            settings=cfg, scenes=[dict(key=s.key, cohort=s.cohort, scene=s.name, shape=s.base.shape, strip=s.strip)
                                  for s in scenes],
            candidate_points=sum(len(s.points) for s in scenes), oracle_rows=len(oracle), score_rows=len(outcomes),
            fit_count=len(fits), summary=results,
        ))


if __name__ == "__main__":
    main()
