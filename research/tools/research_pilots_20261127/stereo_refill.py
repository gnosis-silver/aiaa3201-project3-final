"""Compare left-strip refills without changing accepted stereo estimates."""

from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from stereo import consistency, match, usable
from stereo_border_control import BASE, image_pair, inputs_for
from stereo_border_support import BORDER_SPEC
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


SPEC = Path(__file__).with_name("stereo_refill_spec.json")
COHORTS = ("trainQ", "mobile")
COUNTS = ("added", "visible", "correct", "bad3", "outside", "unconfirmed", "no_reference")


def reverse_residual(left, right, forward, calib, treatment):
    flipped, _ = match(right[:, ::-1].copy(), left[:, ::-1].copy(), calib, treatment)
    n = forward.shape[1]
    reverse = np.ascontiguousarray(flipped[:, ::-1][:, :n])
    error, _, allowed = consistency(forward, reverse, left[:, :n], right[:, :n], calib)
    return error, allowed


def photometric_cost(left, right, disparity, index, cfg):
    """Score fractional correspondences using only paired samples inside both RGBs."""
    h, w = left.shape
    y, x = np.unravel_index(index, disparity.shape)
    gy, gx = np.mgrid[-2:3, -2:3]
    yy = y[:, None] + gy.ravel()
    xx = x[:, None] + gx.ravel()
    u = xx - disparity.ravel()[index, None]
    support = (yy >= 0) & (yy < h) & (xx >= 0) & (xx < w) & (u >= 0) & (u <= w - 1)
    yy = yy.clip(0, h - 1)
    first = np.clip(np.floor(u).astype(np.int32), 0, w - 1)
    frac = u - np.floor(u)
    a = left[yy, xx.clip(0, w - 1)] / 255.0
    b = ((1 - frac) * right[yy, first] + frac * right[yy, np.minimum(first + 1, w - 1)]) / 255.0
    n = support.sum(axis=1)
    if not np.all(n > 0):
        raise ValueError("A stereo candidate has no true image samples")
    a = np.where(support, a - ((a * support).sum(axis=1) / n)[:, None], 0)
    b = np.where(support, b - ((b * support).sum(axis=1) / n)[:, None], 0)
    va, vb = np.square(a).sum(axis=1), np.square(b).sum(axis=1)
    numerator = (a * b).sum(axis=1)
    denominator = np.sqrt(va * vb)
    corr = np.divide(numerator, denominator, out=np.zeros_like(denominator), where=denominator > 0)
    enough = (n >= cfg["min_real_patch_pixels"]) & (np.minimum(va, vb) >= n * cfg["min_texture_std"]**2)
    return np.where(enough, 1 - corr.clip(-1, 1), np.inf), n


def ranks(left, right, depth, residual, pool, corroboration, calib, cfg, tie):
    pts = np.flatnonzero(pool)
    cost, pixels = photometric_cost(left, right, depth, pts, cfg)
    matching = usable(corroboration, calib).ravel()[pts] & (abs(corroboration - depth).ravel()[pts] <= cfg["agreement_px"])
    # Ties use the same seeded order across rankings at this location.
    lr = residual.ravel()[pts]
    control = tie[pts]
    return dict(reverse=pts[np.lexsort((control, lr))], photo=pts[np.lexsort((control, -pixels, cost))],
                agreement=pts[np.lexsort((control, lr, cost, ~matching))],
                agreed=pts[matching])


def measure(arrays, proposal, selected, tolerance, bad):
    visible = arrays["visible"].ravel()[selected]
    outside = arrays["outside"].ravel()[selected]
    unknown = arrays["inside_unconfirmed"].ravel()[selected]
    gt = arrays["reference"].ravel()[selected]
    delta = np.abs(gt - proposal.ravel()[selected])
    label_gap = ~(visible | outside | unknown)
    tally = dict(added=len(selected), visible=int(visible.sum()), correct=int((visible & (delta <= tolerance)).sum()),
                 bad3=int((visible & (delta > bad)).sum()), outside=int(outside.sum()),
                 unconfirmed=int(unknown.sum()), no_reference=int(label_gap.sum()))
    assert tally["visible"] + tally["outside"] + tally["unconfirmed"] + tally["no_reference"] == tally["added"]
    return tally


def common_positions(arrays, first, second, overlap, tolerance):
    comparable = overlap & arrays["visible"]
    first_ok = comparable & (abs(first - arrays["reference"]) <= tolerance)
    second_ok = comparable & (abs(second - arrays["reference"]) <= tolerance)
    return dict(positions=int(overlap.sum()), visible=int(comparable.sum()), outside=int((overlap & arrays["outside"]).sum()),
                both_correct=int((first_ok & second_ok).sum()), variable_only_correct=int((first_ok & ~second_ok).sum()),
                reflect_only_correct=int((second_ok & ~first_ok).sum()))


def summary(records, grouping):
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[k] for k in grouping)].append(row)
    aggregate = []
    for key, rows in groups.items():
        values = {col: sum(r[col] for r in rows) for col in COUNTS}
        added = values["added"]
        aggregate.append(dict(zip(grouping, key, strict=True), **values,
                              scenes_with_additions=int(sum(r["added"] > 0 for r in rows)),
                              correct_fraction=values["correct"] / added if added else None,
                              outside_fraction=values["outside"] / added if added else None))
    return aggregate


def figure(folder, within, selected, support, left, cfg):
    names = {"reverse": "Left–right agreement", "photo": "Patch correlation", "agreement": "Cross-matcher agreement"}
    colors = {"reverse": "#7c6c96", "photo": "#bb6c41", "agreement": "#268270"}
    fig, ax = plt.subplots(2, 2, figsize=(12., 7.7), constrained_layout=True, sharex=True, sharey="row")
    for col, cohort in enumerate(COHORTS):
        for method, label in names.items():
            values = sorted((r for r in within if r["cohort"] == cohort and r["method"] == method), key=lambda row: row["fraction"])
            x = [100 * v["fraction"] for v in values]
            ax[0, col].plot(x, [100 * v["correct_fraction"] for v in values], "o-", color=colors[method], label=label)
            ax[1, col].plot(x, [100 * v["outside_fraction"] for v in values], "o-", color=colors[method])
        ax[0, col].set_title("Middlebury trainQ" if col == 0 else "Middlebury 2021, quarter scale")
        ax[1, col].set(xticks=[25, 50, 75, 100], xlabel="Share of column-dependent candidates selected (%)")
        for row in range(2):
            ax[row, col].grid(alpha=.24)
    for row, metric in enumerate(("correct_fraction", "outside_fraction")):
        values = [100 * item[metric] for item in within]
        low = max(0, np.floor(min(values) - 2))
        high = np.ceil(max(values) + 1.5)
        ax[row, 0].set_ylim(low, high)
    ax[0, 0].set_ylabel("Correct shared correspondences / additions (%)")
    ax[1, 0].set_ylabel("True out-of-view pixels / additions (%)")
    handles, legend = ax[0, 1].get_legend_handles_labels()
    fig.legend(handles, legend, frameon=False, fontsize=9, loc="outside upper center", ncol=3)
    fig.savefig(folder / "matched-budget.png", dpi=152)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 5.1), constrained_layout=True)
    base = support["reflect_full_lr"] > 0
    visible, outside = support["visible"], support["outside"]
    gt = support["reference"]
    palette = ListedColormap(["#23282a", "#a9b8bd", "#4ca98c", "#d37848", "#8b6ba5"])
    axes[0].imshow(left[:, :gt.shape[1]], cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(cfg["visual_scene"][1] + " · Left image")
    for axis, (name, choice, proposal) in zip(axes[1:], selected, strict=True):
        image = np.zeros(gt.shape, np.uint8)
        image[base] = 1
        good = visible & (abs(proposal - gt) <= 1)
        image[choice] = 3
        image[choice & good] = 2
        image[choice & outside] = 4
        axis.imshow(image, cmap=palette, vmin=0, vmax=4, interpolation="nearest")
        axis.set_title(name)
    for ax in axes:
        ax.axis("off")
    fig.legend(handles=[Patch(color=palette.colors[i], label=name) for i, name in enumerate(
        ("No output", "Locked estimate", "Correct addition", "Other addition", "Addition at out-of-view point"))],
        loc="outside lower center", frameon=False, fontsize=8, ncol=3)
    fig.savefig(folder / "refill-example.png", dpi=152)
    plt.close(fig)


def main():
    cfg = document(SPEC)["stereo-refill"]
    prior_dir = BASE / f"stereo-border-{cfg['border_attempt']:03d}"
    draw_dir = BASE / f"stereo-border-control-{cfg['control_attempt']:03d}"
    source = document(prior_dir / "result.json")
    parents = {folder: document(folder / "run.json") for folder in (prior_dir, draw_dir)}
    files = [BORDER_SPEC, *(folder / filename for folder in parents for filename in ("run.json", "result.json"))]
    for scene in source["scenes"]:
        files.extend([*(folder / scene["output"] for folder in parents), *inputs_for(scene)])
    source_files = [Path(sys.modules[name].__file__) for name in ("stereo", "stereo_border_control", "stereo_pilots")]
    with run("stereo-refill", Path(__file__), files, source_files, SPEC) as (folder, cfg):
        receipt = document(folder / "run.json")["input_sha256"]
        for parent in parents.values():
            assert parent["status"] == "completed"
            for mapping in (parent["input_sha256"], parent["output_sha256"]):
                assert all(receipt[name] == digest for name, digest in mapping.items() if name in receipt)
        team_files = [Path(sys.modules[n].__file__) for n in ("aiaa3201_depth.part1_stereo", "aiaa3201_depth.common")]
        assert source["team_source_sha256"] == {p.name: dev_core.legacy.sha(p) for p in team_files}
        settings = document(BORDER_SPEC)["stereo-border"]
        tol, bad = settings["correctness_threshold_px"], cfg["bad_error_px"]
        comparison, origins, policy, totals, overlaps = [], [], [], [], []
        examples, choices = {}, {}
        rng = np.random.default_rng(cfg["seed"])
        for scene in source["scenes"]:
            label = {k: scene[k] for k in ("cohort", "scene", "family")}
            left, right, calib = image_pair(scene, settings)
            with np.load(prior_dir / scene["output"], allow_pickle=False) as archive, np.load(draw_dir / scene["output"], allow_pickle=False) as draw:
                arrays = {k: archive[k] for k in ("reference", "outside", "inside_unconfirmed", "visible", "reflect_full_lr",
                                                 "reflect_lr", "paths_partial_lr", "reflect_forward")}
                variable_raw, variable = draw["raw"], draw["lr"]
            locked, reflect = arrays["reflect_full_lr"], arrays["reflect_lr"]
            occupied = usable(locked, calib)
            tie = rng.permutation(locked.size)
            partial = arrays["paths_partial_lr"]
            available = {"variable": (variable_raw, variable, "none"), "reflect": (arrays["reflect_forward"], reflect, "reflect101")}
            order = {}
            for name, (forward, proposed, pad) in available.items():
                error, allowed = reverse_residual(left, right, forward, calib, pad)
                reconstructed = np.where(allowed & (error <= settings["left_right_threshold_px"]), forward, -1)
                assert np.array_equal(reconstructed, proposed), label
                order[name] = ranks(left, right, proposed, error, usable(proposed, calib) & ~occupied,
                                    partial, calib, cfg, tie)
            var_order, ref_order = order["variable"], order["reflect"]
            key = f"{scene['cohort']}-{scene['scene']}"
            choices.update({f"{key}_{rule}": indices.astype(np.int32) for rule, indices in var_order.items()})
            choices[f"{key}_reflected_photo"] = ref_order["photo"].astype(np.int32)
            pool, counterpart = len(var_order["reverse"]), len(ref_order["reverse"])
            common = min(pool, counterpart)
            joint = ~occupied & usable(variable, calib) & usable(reflect, calib)
            overlaps.append(dict(**label, **common_positions(arrays, variable, reflect, joint, tol)))
            for fraction in cfg["fractions"]:
                for method in ("reverse", "photo", "agreement"):
                    selected = var_order[method][:int(np.ceil(fraction * pool))]
                    comparison.append(dict(**label, method=method, fraction=fraction, **measure(arrays, variable, selected, tol, bad)))
                for origin, candidates in (("variable", var_order), ("reflect", ref_order)):
                    selected = candidates["photo"][:int(np.ceil(fraction * common))]
                    origins.append(dict(**label, method=origin, fraction=fraction,
                                        **measure(arrays, available[origin][1], selected, tol, bad)))
            agreed = var_order["agreed"]
            policy_choices = {"agreement_gate": agreed, "reverse": var_order["reverse"][:len(agreed)],
                              "photo": var_order["photo"][:len(agreed)]}
            for method, selected in policy_choices.items():
                selected_mask = np.zeros_like(occupied)
                selected_mask.ravel()[selected] = True
                final = np.where(selected_mask, variable, locked)
                assert np.array_equal(final[occupied], locked[occupied])
                assert np.array_equal(usable(final, calib), occupied | selected_mask)
                policy.append(dict(**label, method=method, **measure(arrays, variable, selected, tol, bad)))
            full_pool = var_order["reverse"]
            all_var = measure(arrays, variable, full_pool, tol, bad)
            all_ref = measure(arrays, reflect, ref_order["reverse"], tol, bad)
            old = measure(arrays, locked, np.flatnonzero(occupied), tol, bad)
            totals += [dict(**label, method=name, **counts) for name, counts in
                       (("locked", old), ("variable_pool", all_var), ("removed_reflect_pool", all_ref))]
            if [scene["cohort"], scene["scene"]] == cfg["visual_scene"]:
                plots = []
                for rule, name in (("reverse", "Left–right rank"), ("agreement", "Cross-matcher rank")):
                    plot_mask = np.zeros_like(occupied)
                    plot_mask.ravel()[var_order[rule][:int(np.ceil(.5 * pool))]] = True
                    plots.append((name, plot_mask, variable))
                examples.update(selected=plots, support=arrays, left=left)
            print(f"{scene['cohort']} {scene['scene']}: {pool:,} available, {len(agreed):,} with second-matcher agreement", flush=True)
        within = summary(comparison, ("cohort", "method", "fraction"))
        source_summary = summary(origins, ("cohort", "method", "fraction"))
        gate = summary(policy, ("cohort", "method"))
        for name, data in (("within-pool", comparison), ("same-budget-sources", origins), ("agreement-gate", policy),
                           ("pools", totals), ("common-positions", overlaps)):
            dev_core.csvout(folder / f"{name}.csv", data)
        np.savez_compressed(folder / "candidate-index.npz", **choices)
        figure(folder, within, **examples, cfg=cfg)
        dev_core.dump(folder / "result.json", dict(within_pool=within, same_budget_sources=source_summary,
                      fixed_agreement_gate=gate, pools=summary(totals, ("cohort", "method")),
                      common_positions={name: {field: sum(r[field] for r in overlaps if r["cohort"] == name)
                                               for field in overlaps[0] if field not in ("cohort", "scene", "family")}
                                        for name in COHORTS},
                      fixed_budget_definition="Per-scene additions counted on all candidate pixels before reading reference masks.",
                      scope="Two previously examined stereo cohorts. GT only scores the frozen choices. Full-window reflected estimates remain locked."))


if __name__ == "__main__":
    main()
