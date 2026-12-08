"""Compare photometric rejection rules on the same TUM flow estimates."""

from collections import defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from protocol import array_digest
from tum_photometry_replay import OUT, STAGE as REPLAY, csv_rows, edit_frame, flow_samples, pair_key, sources_for
from tum_photometry_scores import summarize


SPEC = Path(__file__).with_name("tum_flow_filter_spec.json")
STAGE = "tum-flow-filter"
METHODS = ("raw", "global_affine", "local_zncc", "round_trip")
BUDGETS = ("fixed_rule", "equal_retained", "equal_wrong")
METRICS = ("correct_rate", "wrong_rate", "retained_rate", "endpoint_mean_px", "delta_correct_pp", "delta_wrong_pp")


def fit_brightness(start, warped, eligible, cfg, excluded_stride):
    y, x = np.indices(start.shape)
    sample = ((x % cfg["fit_stride"] == 1) & (y % cfg["fit_stride"] == 1)
              & ((x % excluded_stride != excluded_stride // 2) | (y % excluded_stride != excluded_stride // 2)))
    low, high = cfg["fit_guard_gray"]
    values = eligible & sample & (start > low) & (start < high) & (warped > low) & (warped < high)
    a, b = warped[values].astype(np.float64), start[values].astype(np.float64)
    if len(a) < cfg["fit_minimum_samples"] or np.ptp(np.quantile(a, [.1, .9])) < cfg["fit_minimum_span_gray"]:
        return (1., 0.), values, False
    design = np.column_stack((a, np.ones(len(a))))
    coefs = np.linalg.lstsq(design, b, rcond=None)[0]
    for _ in range(cfg["huber_iterations"]):
        residual = b - design @ coefs
        sigma = 1.4826 * np.median(abs(residual - np.median(residual)))
        limit = max(1.5 * sigma, cfg["huber_minimum_gray"])
        weight = np.sqrt(np.minimum(1., limit / np.maximum(abs(residual), 1e-8)))
        coefs = np.linalg.lstsq(design * weight[:, None], b * weight, rcond=None)[0]
    gain, offset = map(float, coefs)
    usable = gain > 0 and np.isfinite(coefs).all()
    return (gain, offset) if usable else (1., 0.), values, bool(usable)


def local_cost(start, warped, eligible, cfg):
    window = cfg["local_window"]

    def average(image):
        return cv2.boxFilter(image, cv2.CV_64F, (window, window), borderType=cv2.BORDER_CONSTANT)

    a, b = start.astype(np.float64), warped.astype(np.float64)
    weights = eligible.astype(np.float64)
    support = average(weights)
    denom = np.maximum(support, 1e-9)
    mean_a, mean_b = average(a * weights) / denom, average(b * weights) / denom
    var_a = np.maximum(average(a * a * weights) / denom - mean_a * mean_a, 0.)
    var_b = np.maximum(average(b * b * weights) / denom - mean_b * mean_b, 0.)
    covariance = average(a * b * weights) / denom - mean_a * mean_b
    good = (support >= cfg["local_minimum_support"]) & (np.minimum(var_a, var_b) >= cfg["local_minimum_std_gray"] ** 2)
    correlation = np.divide(covariance, np.sqrt(var_a * var_b), out=np.zeros_like(covariance), where=good)
    return np.where(good, 1. - np.clip(correlation, -1., 1.), 2.01), good


def measure_candidates(start, end, points, observed, cfg, stride):
    shape = start.shape
    grid = np.column_stack(np.indices(shape)[::-1].reshape(2, -1))
    dense = flow_samples(start, end, grid, end).reshape(*shape, -1)
    x, y = points.T
    np.testing.assert_array_equal(dense[y, x, :5], observed[:, :5])
    mx, my, cycle, raw, inside = np.moveaxis(dense[..., :5], -1, 0)
    can_use = (inside > 0) & (cycle < 1.5)
    warped = cv2.remap(end, mx.copy(), my.copy(), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
    np.testing.assert_array_equal(raw, abs(start.astype(np.float32) - warped))
    (gain, offset), fitted, can_fit = fit_brightness(start, warped, can_use, cfg, stride)
    assert not fitted[y, x].any()
    corrected = np.clip(gain * warped.astype(np.float64) + offset, 0., 255.)
    affine = abs(start.astype(np.float64) - corrected)
    zncc, textured = local_cost(start, warped, can_use, cfg)
    cost = np.column_stack([v[y, x] for v in (raw, affine, zncc, cycle)])
    evidence = dict(fit_pixels=int(fitted.sum()), gain=gain, offset_gray=offset, fit_usable=can_fit,
                    fit_mae_raw=float(raw[fitted].mean()) if fitted.any() else None,
                    fit_mae_corrected=float(affine[fitted].mean()) if fitted.any() else None,
                    eligible_textured_reference_points=int((can_use & textured)[y, x].sum()))
    return cost, can_use[y, x], evidence


def ranks(cost, eligible):
    positions = np.flatnonzero(eligible)
    cycle = cost[positions, METHODS.index("round_trip")]
    return {name: positions[np.lexsort((positions, cycle, cost[positions, i]))] for i, name in enumerate(METHODS)}


def make_ledger(cost, eligible, distances, ident, tol, cfg):
    close = distances <= tol
    ordered = ranks(cost, eligible)
    raw_kept = eligible & (cost[:, 0] < 20)
    max_count, budget_bad = int(raw_kept.sum()), int((raw_kept & ~close).sum())
    cutoffs = (20, 20, 1. - cfg["native_local_correlation"], 1.5)
    baseline = {}
    rows = []
    for slot, method in enumerate(METHODS):
        ranked = ordered[method]
        errors = np.flatnonzero(~close[ranked])
        until = errors[budget_bad] if budget_bad < len(errors) else len(ranked)
        sets = (ranked[cost[ranked, slot] < cutoffs[slot]], ranked[:max_count], ranked[:until])
        for budget, selected in zip(BUDGETS, sets, strict=True):
            correct = int(close[selected].sum())
            wrong = len(selected) - correct
            if method == "raw":
                baseline[budget] = correct, wrong
            if budget == "equal_retained":
                assert len(selected) == max_count
            if budget == "equal_wrong":
                assert wrong == budget_bad
            old_correct, old_wrong = baseline[budget]
            size = len(cost)
            rows.append(dict(**ident, method=method, budget=budget, points=size, eligible_points=int(eligible.sum()),
                             eligible_correct=int((eligible & close).sum()), baseline_retained=max_count, baseline_wrong=budget_bad,
                             correct=correct, wrong=wrong, retained=len(selected), correct_rate=correct / size,
                             wrong_rate=wrong / size, retained_rate=len(selected) / size,
                             endpoint_mean_px=float(distances[selected].mean()) if len(selected) else None,
                             delta_correct_pp=100 * (correct - old_correct) / size, delta_wrong_pp=100 * (wrong - old_wrong) / size))
    return rows


def plot(path, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.3), layout="constrained")
    conditions = ("original", "affine", "clipped_gain", "shade")
    captions = ("Original", "Global affine", "Clipped gain", "Shading")
    colors = ("#307d80", "#ad6849", "#6d65a3")
    labels = ("Global brightness fit", "Local ZNCC", "Round trip only")
    x = np.arange(len(conditions))
    for panels, lag in zip(axes, (1, 15), strict=True):
        for ax, budget, heading in zip(panels, BUDGETS[1:], ("Same total kept", "Same wrong kept"), strict=True):
            selected = {(r["condition"], r["method"]): r for r in summary
                        if r["lag"] == lag and r["kind"] == "all" and r["budget"] == budget}
            for method, label, color, dx in zip(METHODS[1:], labels, colors, (-.23, 0., .23), strict=True):
                values = [selected[condition, method]["metrics"]["delta_correct_pp"]["mean"] for condition in conditions]
                ax.bar(x + dx, values, .2, label=label, color=color)
            ax.set(title=f"{heading} · lag {lag}", ylabel="Change in correct coverage (pp)", xticks=x, xticklabels=captions)
            ax.axhline(0, color="#555555", lw=.8)
            ax.grid(axis="y", alpha=.18)
    axes[0, 1].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    cfg = document(SPEC)[STAGE]
    replay = OUT / f"{REPLAY}-{cfg['replay_attempt']:03d}"
    old_scores = OUT / f"tum-photometry-scores-{cfg['score_attempt']:03d}"
    old_cfg_file = replay / "source_snapshot/tum_photometry_spec.json"
    original_cfg = document(old_cfg_file)[REPLAY]
    truth, images, _, truth_cfg = sources_for(original_cfg)
    plan = document(replay / "plan.json")
    inputs = defaultdict(list)
    for folder, files in ((replay, ("plan.json", "flow-samples.npz", "replays.csv")),
                          (old_scores, ("flow-by-pair.csv", "result.json")), (truth, ("tracks.npz",))):
        inputs[folder].extend(folder / f for f in files)
    by_clip = defaultdict(list)
    for case in plan:
        by_clip[case["clip"]].append(case)
    inputs[images].extend(images / f"{clip}.npz" for clip in by_clip)
    refs = [old_cfg_file, *(p for folder, files in inputs.items() for p in (folder / "run.json", *files))]
    deps = [Path(sys.modules[k].__file__) for k in ("tum_photometry_replay", "tum_photometry_scores", "tum_video_truth", "protocol")]
    cv2.setNumThreads(2)
    with run(STAGE, Path(__file__), refs, deps, SPEC) as (out, cfg):
        bound = document(out / "run.json")["input_sha256"]
        for directory, items in inputs.items():
            previous = document(directory / "run.json")
            assert previous["status"] == "completed"
            for p in items:
                path = p.relative_to(ROOT).as_posix()
                assert bound[path] == previous["output_sha256"][path]
        assert document(old_scores / "result.json")["replay"] == replay.name
        historical = {(r["clip"], int(r["first"]), int(r["last"]), r["condition"]): r
                      for r in csv_rows(old_scores / "flow-by-pair.csv") if r["domain"] == "geometry"}
        dose = {(r["pair"], r["condition"]): r for r in csv_rows(replay / "replays.csv") if r["model"] == "input"}
        conditions = {"original": None, **original_cfg["conditions"]}
        tol, stride = original_cfg["reference_pixel_tolerance"], truth_cfg["track_stride"]
        rows, fits, checks = [], [], {}
        center_total = 0
        with np.load(truth / "tracks.npz", allow_pickle=False) as tracks, np.load(replay / "flow-samples.npz", allow_pickle=False) as saved:
            for clip, pairs in by_clip.items():
                with np.load(images / f"{clip}.npz", allow_pickle=False) as source:
                    rgb = source["rgb"]
                for pair in pairs:
                    tag = pair_key(pair)
                    i, j = pair["first"], pair["last"]
                    start = cv2.cvtColor(rgb[i], cv2.COLOR_RGB2GRAY)
                    references = tracks[tag]
                    centers = references[:, :2].astype(int)
                    assert np.all(centers % stride == stride // 2)
                    meta = {k: pair[k] for k in ("clip", "sequence", "kind", "lag", "first", "last")}
                    for condition, recipe in conditions.items():
                        key = tag + "/" + condition
                        end = rgb[j] if recipe is None else edit_frame(rgb[j], recipe)[0]
                        if recipe is not None:
                            assert array_digest(end) == dose[tag, condition]["edited_rgb_sha256"]
                        gray = cv2.cvtColor(end, cv2.COLOR_RGB2GRAY)
                        candidate = saved[key]
                        cost, keep, evidence = measure_candidates(start, gray, centers, candidate, cfg, stride)
                        distances = np.linalg.norm(candidate[:, :2] - references[:, 2:4], axis=1)
                        identity = dict(**meta, condition=condition)
                        new = make_ledger(cost, keep, distances, identity, tol, cfg)
                        old = historical[clip, i, j, ("affine" if condition == "original" else condition)]
                        prefix = "original" if condition == "original" else "edit"
                        base = new[0]
                        assert base["points"] == int(old["points"])
                        for metric, field in (("correct_rate", "kept_close"), ("wrong_rate", "kept_wrong"), ("retained_rate", "kept")):
                            assert abs(base[metric] - float(old[prefix + "_" + field])) <= 1e-12
                        checks[key] = np.column_stack((keep, distances, cost))
                        center_total += len(centers)
                        fits.append(dict(**identity, **evidence))
                        rows.extend(new)
                print(f"{clip}: fixed endpoints and re-scored brightness", flush=True)
        assert center_total == len(conditions) * sum(p["points"] for p in plan)
        summary = summarize(rows, ("lag", "condition", "method", "budget"), METRICS)
        dev_core.csvout(out / "pair-scores.csv", rows)
        dev_core.csvout(out / "brightness-fits.csv", fits)
        np.savez_compressed(out / "point-costs.npz", **checks)
        plot(out / "fixed-candidate-results.png", summary)
        dev_core.dump(out / "result.json", dict(scope=cfg["protocol"], original_flow_reproductions=len(fits), candidates_reproduced=center_total,
                      fit_fallbacks=sum(not r["fit_usable"] for r in fits), pair_rows=len(rows), pairs=len(plan),
                      reference_points=sum(p["points"] for p in plan), point_fields=["eligible", "endpoint_distance_px", *METHODS],
                      methods=METHODS, summary=summary))


if __name__ == "__main__":
    main()
