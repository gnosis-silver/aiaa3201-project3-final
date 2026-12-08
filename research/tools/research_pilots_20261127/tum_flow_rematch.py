"""Move input brightness compensation before Farneback and score the resulting candidates."""

from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from protocol import array_digest
from tum_flow_filter import STAGE as FILTER, local_cost
from tum_photometry_replay import OUT, STAGE as REPLAY, csv_rows, edit_frame, flow_samples, pair_key, sources_for
from tum_photometry_scores import summarize
from tum_video_geometry import bilinear


STAGE = "tum-flow-rematch"
SPEC = Path(__file__).with_name("tum_flow_rematch_spec.json")
METHODS = ("raw", "global_affine", "local_contrast")
COLUMNS = ("target_x", "target_y", "cycle_error_px", "in_bounds", "local_zncc_cost")


def uint8(values):
    return np.clip(np.rint(values), 0., 255.).astype(np.uint8)


def normalize_contrast(image, cfg):
    a = image.astype(np.float64)
    span = (cfg["contrast_window_px"],) * 2
    mean = cv2.boxFilter(a, cv2.CV_64F, span, borderType=cv2.BORDER_REFLECT101)
    second = cv2.boxFilter(a * a, cv2.CV_64F, span, borderType=cv2.BORDER_REFLECT101)
    spread = np.sqrt(np.maximum(second - mean * mean, cfg["contrast_std_floor_gray"] ** 2))
    return uint8(127.5 + cfg["output_std_gray"] * (a - mean) / spread)


def candidate_maps(first, last, measure_first, measure_last, xy, filter_cfg):
    shape = first.shape
    grid = np.column_stack(np.indices(shape)[::-1].reshape(2, -1))
    dense = flow_samples(first, last, grid, last).reshape(*shape, -1)
    x, y = xy.T
    mx, my, fb, residual, inside = np.moveaxis(dense[..., :5], -1, 0)
    eligible = (inside == 1) & (fb < 1.5)
    observed_warped = cv2.remap(measure_last, mx.copy(), my.copy(), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    cost, _ = local_cost(measure_first, observed_warped, eligible, filter_cfg)
    kept = np.column_stack([a[y, x] for a in (mx, my, fb, inside, cost)])
    assert kept.shape == (len(xy), len(COLUMNS)) and np.isfinite(kept).all()
    return kept, residual[y, x]


def candidate_score(arm, identical, uv, tolerance, area):
    where = np.linalg.norm(arm[:, :2] - uv, axis=1)
    original = np.linalg.norm(identical[:, :2] - uv, axis=1)
    near = (arm[:, 3] == 1) & (where <= tolerance)
    baseline = (identical[:, 3] == 1) & (original <= tolerance)
    eligible = (arm[:, 3] == 1) & (arm[:, 2] < 1.5)
    n = int(area.sum())
    new, lost = int((area & near & ~baseline).sum()), int((area & baseline & ~near).sum())
    assert new - lost == int((area & near).sum()) - int((area & baseline).sum())
    return dict(points=n, correct=int((area & near).sum()), new_correct=new, lost_correct=lost,
                correct_rate=float(near[area].mean()), net_correct_pp=100. * (new - lost) / n,
                eligible_correct_rate=float((eligible & near)[area].mean()), inside_rate=float((arm[area, 3] == 1).mean()),
                endpoint_mean_px=float(where[area].mean()))


def rank_for_budget(arm, eligible):
    ix = np.flatnonzero(eligible)
    return ix[np.lexsort((ix, arm[ix, 2], arm[ix, 4]))]


def budget_rows(arms, target, cutoff, old_bad, ident, tolerance):
    eligible = {m: (a[:, 3] == 1) & (a[:, 2] < 1.5) for m, a in arms.items()}
    close = {m: np.linalg.norm(a[:, :2] - target, axis=1) <= tolerance for m, a in arms.items()}
    shared = min(old_bad, *(int((eligible[m] & ~close[m]).sum()) for m in arms))
    total = len(target)
    compare = {}
    for method, arm in arms.items():
        ordered = rank_for_budget(arm, eligible[method])
        good = close[method]
        incorrect = np.flatnonzero(~good[ordered])
        stop = incorrect[shared] if len(incorrect) > shared else len(ordered)
        rules = {"equal_wrong": ordered[:stop], "local_fixed": ordered[arm[ordered, 4] < cutoff]}
        for name, selected in rules.items():
            right = int(good[selected].sum())
            wrong = len(selected) - right
            if name == "equal_wrong":
                assert wrong == shared
            if method == "raw":
                compare[name] = right
            yield dict(**ident, method=method, rule=name, points=total, old_wrong_budget=old_bad,
                       shared_wrong_budget=shared, right=right, wrong=wrong, retained=len(selected),
                       correct_rate=right / total, wrong_rate=wrong / total,
                       net_correct_pp=100. * (right - compare[name]) / total)


def motion_masks(track, cfg, clip_map, clipping_cfg):
    target = track[:, 2:4]
    movement = np.linalg.norm(target - track[:, :2], axis=1)
    low, high = cfg["motion_thresholds_px"]
    mask = {"geometry": np.ones(len(target), dtype=bool), f"motion_under_{low}px": movement < low,
            f"motion_{low}_to_{high}px": (movement >= low) & (movement < high), f"motion_at_least_{high}px": movement >= high}
    if clip_map is not None:
        window = (clipping_cfg["local_clipping_window_px"],) * 2
        spans = cv2.boxFilter(clip_map.astype(np.float64), cv2.CV_64F, window,
                             borderType=cv2.BORDER_REFLECT101)
        local = bilinear(spans, target)
        mask.update(no_local_clipping=local == 0., heavy_local_clipping=local >= clipping_cfg["local_clipping_fraction"])
    return mask


def plot(path, before_filter, after_filter):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), layout="constrained")
    labels = ("Original", "Global affine", "Clipped gain", "Shading")
    conditions = ("original", "affine", "clipped_gain", "shade")
    names = ("Raw images", "Global brightness fit", "Local standardization", "Unedited control")
    colors = ("#656971", "#27788d", "#b9683c", "#424971")
    x = np.arange(4)
    for row, lag in zip(axes, (1, 15), strict=True):
        for ax, table, rule, title in ((row[0], before_filter, "domain", "Before filtering"),
                                        (row[1], after_filter, "rule", "After filtering at equal wrong count")):
            wanted = "geometry" if rule == "domain" else "equal_wrong"
            table = {(r["condition"], r["method"]): r for r in table if r["lag"] == lag and r["kind"] == "all" and r[rule] == wanted}
            for method, name, color in zip((*METHODS, "clean_control"), names, colors, strict=True):
                if (conditions[0], method) not in table:
                    continue
                y = [100 * table[c, method]["metrics"]["correct_rate"]["mean"] for c in conditions]
                ax.plot(x, y, "o--" if method == "clean_control" else "o-", color=color, label=name)
            ax.set(title=f"{title} · lag {lag}", ylabel="Correct coverage (%)", xticks=x, xticklabels=labels, ylim=(0, None))
            ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    cfg = document(SPEC)[STAGE]
    filtered = OUT / f"{FILTER}-{cfg['filter_attempt']:03d}"
    filter_spec = filtered / "source_snapshot/tum_flow_filter_spec.json"
    filter_cfg = document(filter_spec)[FILTER]
    replay = OUT / f"{REPLAY}-{filter_cfg['replay_attempt']:03d}"
    replay_spec = replay / "source_snapshot/tum_photometry_spec.json"
    original_cfg = document(replay_spec)[REPLAY]
    truth, frames, _, _ = sources_for(original_cfg)
    previous_scores = OUT / f"tum-photometry-scores-{filter_cfg['score_attempt']:03d}"
    scoring_cfg = document(previous_scores / "source_snapshot/tum_photometry_spec.json")["tum-photometry-scores"]
    plan = document(replay / "plan.json")
    same_clip = defaultdict(list)
    for item in plan:
        same_clip[item["clip"]].append(item)
    parents = {filtered: ("result.json", "brightness-fits.csv", "point-costs.npz", "pair-scores.csv"),
               replay: ("result.json", "replays.csv", "plan.json", "flow-samples.npz"),
               truth: ("tracks.npz",), frames: tuple(f"{clip}.npz" for clip in same_clip)}
    files = [d / name for d, names in parents.items() for name in (*names, "run.json")]
    files.extend((filter_spec, replay_spec, previous_scores / "source_snapshot/tum_photometry_spec.json"))
    deps = [Path(sys.modules[k].__file__) for k in ("tum_flow_filter", "tum_photometry_replay", "tum_photometry_scores", "tum_video_geometry", "camera_math")]
    cv2.setNumThreads(2)
    with run(STAGE, Path(__file__), files, deps, SPEC) as (out, cfg):
        bound = document(out / "run.json")["input_sha256"]
        for folder, names in parents.items():
            receipt = document(folder / "run.json")
            assert receipt["status"] == "completed"
            for name in names:
                path = (folder / name).relative_to(ROOT).as_posix()
                assert bound[path] == receipt["output_sha256"][path]
        fits = {(pair_key(r), r["condition"]): r for r in csv_rows(filtered / "brightness-fits.csv")}
        historical = {(pair_key(r), r["condition"]): r for r in csv_rows(filtered / "pair-scores.csv")
                      if r["method"] == "local_zncc" and r["budget"] == "equal_wrong"}
        dose = {(r["pair"], r["condition"]): r for r in csv_rows(replay / "replays.csv") if r["model"] == "input"}
        modes = {"original": None, **original_cfg["conditions"]}
        candidate_rows, scores, predictions = [], [], {}
        qc = {"reference_cases": 0, "matching_old_filter_rows": 0, "reduced_budgets": 0}
        tol = original_cfg["reference_pixel_tolerance"]
        cutoff = 1. - filter_cfg["native_local_correlation"]
        with (np.load(truth / "tracks.npz", allow_pickle=False) as refs,
              np.load(replay / "flow-samples.npz", allow_pickle=False) as original_flows,
              np.load(filtered / "point-costs.npz", allow_pickle=False) as original_cost):
            for clip, cases in same_clip.items():
                with np.load(frames / f"{clip}.npz", allow_pickle=False) as src:
                    rgb = src["rgb"]
                for pair in cases:
                    tag = pair_key(pair)
                    i, j = pair["first"], pair["last"]
                    first, clean = (cv2.cvtColor(rgb[t], cv2.COLOR_RGB2GRAY) for t in (i, j))
                    normalized_first = normalize_contrast(first, cfg)
                    reference = refs[tag]
                    uv = reference[:, 2:4]
                    xy = reference[:, :2].astype(int)
                    clean_flow = original_flows[tag + "/original"]
                    for condition, operation in modes.items():
                        ident = {key: pair[key] for key in ("clip", "sequence", "kind", "first", "last", "lag")}
                        ident["condition"] = condition
                        key = tag + "/" + condition
                        if operation is None:
                            last, clipped = clean, None
                        else:
                            image, clipped = edit_frame(rgb[j], operation)
                            assert dose[tag, condition]["edited_rgb_sha256"] == array_digest(image)
                            last = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                        raw, raw_res = candidate_maps(first, last, first, last, xy, filter_cfg)
                        prior = original_flows[key]
                        np.testing.assert_array_equal(raw[:, :4], prior[:, [0, 1, 2, 4]])
                        np.testing.assert_array_equal(raw_res, prior[:, 3])
                        np.testing.assert_allclose(raw[:, 4], original_cost[key][:, 4], atol=1e-12, rtol=0.)
                        coef = fits[tag, condition]
                        corrected = uint8(float(coef["gain"]) * last + float(coef["offset_gray"]))
                        globally, _ = candidate_maps(first, corrected, first, last, xy, filter_cfg)
                        locally, _ = candidate_maps(normalized_first, normalize_contrast(last, cfg), first, last, xy, filter_cfg)
                        arms = dict(zip(METHODS, (raw, globally, locally), strict=True))
                        predictions[key] = np.stack(list(arms.values()))
                        previous = historical[tag, condition]
                        added = list(budget_rows(arms, uv, cutoff, int(previous["baseline_wrong"]), ident, tol))
                        if added[0]["shared_wrong_budget"] == int(previous["baseline_wrong"]):
                            assert added[0]["wrong"] == int(previous["wrong"]) and added[0]["right"] == int(previous["correct"])
                            qc["matching_old_filter_rows"] += 1
                        else:
                            qc["reduced_budgets"] += 1
                        scores.extend(added)
                        masks = motion_masks(reference, cfg, clipped, scoring_cfg)
                        unedited = clean_flow[:, [0, 1, 2, 4]]
                        for domain, mask in masks.items():
                            if mask.sum() < cfg["min_stratum_points"]:
                                continue
                            for method, arm in {**arms, "clean_control": unedited}.items():
                                results = candidate_score(arm, raw, uv, tol, mask)
                                candidate_rows.append(dict(**ident, domain=domain, method=method, **results))
                        qc["reference_cases"] += 1
                print(f"{clip}: raw and normalized Farneback rechecked", flush=True)
        assert qc["reference_cases"] == len(historical) == len(predictions)
        dev_core.csvout(out / "candidates.csv", candidate_rows)
        dev_core.csvout(out / "filter-scores.csv", scores)
        np.savez_compressed(out / "point-candidates.npz", **predictions)
        cm = ("correct_rate", "net_correct_pp", "eligible_correct_rate", "inside_rate", "endpoint_mean_px")
        bm = ("correct_rate", "wrong_rate", "net_correct_pp")
        candidate_summary = summarize(candidate_rows, ("lag", "condition", "method", "domain"), cm)
        filter_summary = summarize(scores, ("lag", "condition", "method", "rule"), bm)
        plot(out / "candidate-generation.png", candidate_summary, filter_summary)
        dev_core.dump(out / "result.json", dict(scope=cfg["protocol"], pairs=len(plan),
                      points=sum(r["points"] for r in plan), filter_rows=len(scores), candidate_rows=len(candidate_rows),
                      verification=qc, methods=METHODS, candidate_columns=COLUMNS,
                      candidates=candidate_summary, filtering=filter_summary))


if __name__ == "__main__":
    main()
