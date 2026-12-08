"""Measure the accuracy and survival of long TUM optical-flow paths."""

from pathlib import Path
import sys

import cv2
import numpy as np

from pilot_io import ROOT, dev_core, document, run
from tum_flow_filter import STAGE as FILTER
from tum_flow_rematch import STAGE as REMATCH, normalize_contrast
from tum_photometry_replay import OUT, STAGE as REPLAY, pair_key, sources_for
from tum_photometry_scores import summarize
from tum_video_geometry import bilinear, continuous, geometry_match, screen_projection, world_points
from camera_math import in_camera


STAGE = "tum-flow-chain"
SPEC = Path(__file__).with_name("tum_flow_chain_spec.json")
ARMS = ("direct", "two_steps", "adjacent", "adjacent_normalized")
VISIBILITY = ("supported", "nearer_surface", "outside", "no_sensor", "unverified")
GATES = ("passed", "outside", "roundtrip", "photometric", "after_path_exit")


def in_flow_bounds(uv, shape):
    h, w = shape
    return np.isfinite(uv).all(axis=1) & (uv[:, 0] >= 1) & (uv[:, 0] < w - 2) & (uv[:, 1] >= 1) & (uv[:, 1] < h - 2)


def dense_edge(a, b, input_a, input_b):
    params = (.5, 4, 21, 3, 7, 1.5, 0)
    vectors = (cv2.calcOpticalFlowFarneback(input_a, input_b, None, *params),
               cv2.calcOpticalFlowFarneback(input_b, input_a, None, *params))
    grid = np.indices(a.shape, dtype=np.float32)[::-1].transpose(1, 2, 0)
    result = []
    for source, dest, direction, opposite in ((a, b, *vectors), (b, a, *vectors[::-1])):
        coords = grid + direction
        mx, my = [np.ascontiguousarray(x) for x in np.moveaxis(coords, -1, 0)]
        reverse = cv2.remap(opposite, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
        cycle = np.linalg.norm(direction + reverse, axis=2)
        photo = abs(source.astype(np.float32) - cv2.remap(dest, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101))
        result.append(np.dstack((coords, cycle, photo)))
    return result


def sample_field(field, uv):
    return np.column_stack([bilinear(field[..., k], uv) for k in range(field.shape[-1])])


def walk(xy, times, fields, cfg):
    pos = [xy.astype(np.float64)]
    gates, raw_end = [], []
    for source, dest in zip(times[:-1], times[1:], strict=True):
        previous = pos[-1]
        field = fields[source, dest]
        shape = field.shape[:2]
        active = in_flow_bounds(previous, shape)
        sampled = np.full((len(xy), 4), np.nan)
        if active.any():
            sampled[active] = sample_field(field, previous[active])
        inside = in_flow_bounds(sampled[:, :2], shape)
        gate = np.select((~active, ~inside, sampled[:, 2] >= cfg["step_roundtrip_px"], sampled[:, 3] >= cfg["step_photo_gray"]),
                         (4, 1, 2, 3), default=0).astype(np.uint8)
        raw_end.append(sampled)
        gates.append(gate)
        pos.append(np.where(inside[:, None], sampled[:, :2], np.nan))
    return np.stack(pos), np.stack(gates), np.stack(raw_end)


def reference_trace(track, i, j, sensor, sensor_times, camera, rotations, positions, cfg):
    xy = track[:, :2].astype(int)
    depth, world = world_points(i, xy, sensor, camera, rotations, positions)
    np.testing.assert_array_equal(depth, track[:, 4])
    known = (xy, depth, world)
    h, w = sensor.shape[-2:]
    base = xy[:, 1] * w + xy[:, 0]
    uv_by_step, states = [], []
    for k in range(i, j + 1):
        point = in_camera(world, rotations[k], positions[k])
        uv, in_frame = screen_projection(point, camera, w, h, 2.)
        visibility = np.full(len(xy), 4, dtype=np.uint8)
        visibility[~in_frame] = 2
        if k == i:
            uv, visibility = xy.astype(float), np.zeros(len(xy), dtype=np.uint8)
        elif not np.isfinite(sensor_times[k]):
            visibility[in_frame] = 3
        else:
            z = sensor[k]
            support = continuous(z, cfg)
            matched, _ = geometry_match(known, i, k, sensor, {k: support}, camera, rotations, positions, cfg)
            index = matched["first_uv"].astype(np.int64)
            found = np.isin(base, index[:, 1] * w + index[:, 0])
            visibility[found] = 0
            px = np.flatnonzero(in_frame & ~found)
            x, y = np.floor(uv[px]).astype(int).T
            flat = support[y, x] & support[y + 1, x] & support[y, x + 1] & support[y + 1, x + 1]
            viable = px[flat]
            measured = bilinear(z, uv[viable])
            true = point[viable, 2]
            tolerance = np.maximum(cfg["pair_depth_absolute_tolerance_m"], cfg["pair_depth_relative_tolerance"] * true)
            visibility[viable[measured < true - tolerance]] = 1
            if k == j:
                assert found.all()
                for key, old in (("last_uv", track[:, 2:4]), ("pose_z", track[:, 5]), ("sensor_z", track[:, 6])):
                    np.testing.assert_allclose(matched[key], old, rtol=0., atol=1e-12)
        uv_by_step.append(uv)
        states.append(visibility)
    return np.stack(uv_by_step), np.stack(states)


def domains_for(targets, states, cfg):
    middle = states[1:-1]
    supported = (middle == 0).all(axis=0)
    nearer = (middle == 1).any(axis=0)
    outside = (middle == 2).any(axis=0)
    missing = ~supported & ~nearer & ~outside
    moved = np.linalg.norm(targets[-1] - targets[0], axis=1) >= cfg["large_motion_px"]
    return {"all_endpoints": np.ones(len(supported), dtype=bool), "continuous_support": supported,
            "intermediate_nearer": nearer, "intermediate_outside": outside, "uncertain_middle": missing,
            "large_motion": moved, "large_motion_continuous_support": moved & supported}


def summarize_domain(meta, area, error, alive, passed, cycle, tol, minimum):
    alive = alive & area
    good = alive & (error <= tol)
    passed = passed & area
    cycle = cycle & area
    total = int(area.sum())
    return dict(**meta, points=total, in_frame_paths=int(alive.sum()), correct=int(good.sum()),
                step_gate_passed=int(passed.sum()), step_gate_correct=int((passed & good).sum()),
                step_gate_wrong=int((passed & ~good).sum()), full_cycle_passed=int(cycle.sum()),
                full_cycle_correct=int((cycle & good).sum()), full_cycle_wrong=int((cycle & ~good).sum()),
                reached_rate=alive.sum() / total, correct_rate=good.sum() / total,
                step_gate_rate=passed.sum() / total, step_gate_correct_rate=(passed & good).sum() / total,
                step_gate_wrong_rate=(passed & ~good).sum() / total, full_cycle_rate=cycle.sum() / total,
                full_cycle_correct_rate=(cycle & good).sum() / total, full_cycle_wrong_rate=(cycle & ~good).sum() / total,
                endpoint_mean_px=float(error[alive].mean()) if alive.sum() >= minimum else None,
                step_gate_endpoint_mean_px=float(error[passed].mean()) if passed.sum() >= minimum else None)


def domain_progress(ident, offsets, trace, gates, targets, dense, supported, cfg, tol):
    last_offset = offsets[-1]
    last_source = offsets[-2]
    # The restart only measures the last hop with its starting error removed.
    starting = targets[last_source].copy()
    starting[~supported] = np.nan
    if supported.any():
        restart, _, _ = walk(starting, offsets[-2:], dense, cfg)
        restart_error = np.linalg.norm(restart[-1] - targets[last_offset], axis=1)
    else:
        restart_error = np.full(len(supported), np.nan)
    terminal_error = np.linalg.norm(trace[-1] - targets[last_offset], axis=1)
    common = supported & np.isfinite(terminal_error) & np.isfinite(restart_error)
    trial = dict(**ident, supported_points=int(supported.sum()), points=int(common.sum()),
                 propagated_mean_px=float(terminal_error[common].mean()) if common.any() else None,
                 restarted_mean_px=float(restart_error[common].mean()) if common.any() else None,
                 propagated_correct=int((common & (terminal_error <= tol)).sum()), restarted_correct=int((common & (restart_error <= tol)).sum()))
    rows = []
    for index, step in enumerate(offsets):
        difference = np.linalg.norm(trace[index] - targets[step], axis=1)
        alive = np.isfinite(difference) & supported
        accepted_so_far = (gates[:index] == 0).all(axis=0) & supported
        rows.append(dict(**ident, offset=step, points=int(supported.sum()), reached=int(alive.sum()),
                         correct=int((alive & (difference <= tol)).sum()), passed=int(accepted_so_far.sum()),
                         endpoint_mean_px=float(difference[alive].mean()) if alive.any() else None))
    return trial, rows, restart_error


def run_pair(rgb, points, names, reference, visibility, cfg, normalization, tol):
    gray = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) for image in rgb]
    normalized = [normalize_contrast(image, normalization) for image in gray]
    final = len(gray) - 1
    routes = ((0, final), (0, cfg["midpoint_offset"], final), tuple(range(final + 1)), tuple(range(final + 1)))
    raw_pairs = {(a, b) for route in routes[:3] for a, b in zip(route[:-1], route[1:], strict=True)}
    original, enhanced = {}, {}
    for a, b in sorted(raw_pairs):
        original[a, b], original[b, a] = dense_edge(gray[a], gray[b], gray[a], gray[b])
    for a in range(final):
        b = a + 1
        enhanced[a, b], enhanced[b, a] = dense_edge(gray[a], gray[b], normalized[a], normalized[b])
    cohorts = domains_for(reference, visibility, cfg)
    scores, progressing, restarted, failure, outputs = [], [], [], [], {}
    baseline = None
    for method, route, fields in zip(ARMS, routes, (original, original, original, enhanced), strict=True):
        forward, gates, raw = walk(points, route, fields, cfg)
        _, _, raw_reverse = walk(forward[-1], route[::-1], fields, cfg)
        reverse_end = raw_reverse[-1, :, :2]
        fb_error = np.linalg.norm(reverse_end - points, axis=1)
        alive = np.isfinite(forward[-1]).all(axis=1)
        reverse_reaches = in_flow_bounds(reverse_end, gray[0].shape)
        error = np.linalg.norm(forward[-1] - reference[-1], axis=1)
        passed = (gates == 0).all(axis=0)
        cycle = alive & reverse_reaches & (fb_error < cfg["long_roundtrip_px"])
        ident = dict(**names, method=method)
        for name, area in cohorts.items():
            if int(area.sum()) == 0:
                continue
            scores.append(summarize_domain(dict(**ident, domain=name), area, error, alive, passed, cycle, tol,
                                           cfg["minimum_points_for_group_mean"]))
        failed = (gates != 0).any(axis=0)
        at = np.argmax(gates != 0, axis=0)
        reason = np.where(failed, gates[at, np.arange(len(at))], 0)
        for n, caption in enumerate(GATES[:4]):
            use = reason == n
            failure.append(dict(**ident, first_gate_outcome=caption, points=int(use.sum()), total=len(use),
                                afterward_correct=int((use & alive & (error <= tol)).sum()),
                                mean_offset=float(np.asarray(route[1:])[at[use]].mean()) if n and use.any() else None))
        trial, steps, restart_error = domain_progress(ident, route, forward, gates, reference, fields,
                                                     cohorts["continuous_support"], cfg, tol)
        progressing.extend(steps)
        restarted.append(trial)
        outputs.update({f"{method}/positions": forward, f"{method}/step_gate": gates,
                        f"{method}/full_cycle": np.column_stack((fb_error, reverse_reaches)),
                        f"{method}/restart_error": restart_error})
        if method == "direct":
            baseline = raw[0]
    return scores, progressing, restarted, failure, outputs, baseline


def synthetic_check(cfg):
    y, x = np.indices((34, 60), dtype=float)
    grid = np.dstack((x, y))
    neutral = np.zeros((*x.shape, 2))
    offset = np.array([1.25, -.5])
    field = np.concatenate((grid + offset, neutral), axis=-1)
    affine = np.concatenate((grid @ np.array([[1.2, .1], [-.15, 1.05]]) - 1., neutral), axis=-1)
    points = np.array([[13.25, 11.5], [22., 15.], [34.5, 19.]])
    path, gates, _ = walk(points, (0, 1, 2), {(0, 1): field, (1, 2): affine}, cfg)
    np.testing.assert_allclose(path[-1], (points + offset) @ np.array([[1.2, .1], [-.15, 1.05]]) - 1., rtol=0., atol=1e-13)
    assert not gates.any()
    return len(points)


def plot(path, scored, progress):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    colors = ("#666b77", "#6686a2", "#ad643b", "#258477")
    labels = ("Direct", "Two steps", "Adjacent", "Adjacent + contrast")
    subset = {(r["domain"], r["method"]): r for r in scored if r["kind"] == "all"}
    for ax, domain, title in zip(axes[:2], ("all_endpoints", "continuous_support"), ("All verified endpoints", "Supported in all frames"), strict=True):
        x = np.arange(len(ARMS))
        after, wrong = ([100 * subset[domain, a]["metrics"][key]["mean"] for a in ARMS]
                        for key in ("step_gate_correct_rate", "step_gate_wrong_rate"))
        before = [100 * subset[domain, a]["metrics"]["correct_rate"]["mean"] for a in ARMS]
        ax.bar(x, after, .55, color="#317d73", label="Correct and passed all leg checks")
        ax.bar(x, wrong, .55, bottom=after, color="#c78355", label="Wrong and passed all leg checks")
        ax.scatter(x, before, marker="D", color="#272930", s=29, label="Correct before checks", zorder=5)
        ax.set(title=title, ylabel="Fixed reference points (%)", xticks=x, xticklabels=labels, ylim=(0, 100))
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=.19)
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    for method, label, color in zip(ARMS[2:], labels[2:], colors[2:], strict=True):
        series = sorted((r for r in progress if r["method"] == method and r["kind"] == "all"), key=lambda r: r["offset"])
        axes[2].plot([p["offset"] for p in series], [p["metrics"]["endpoint_mean_px"]["mean"] for p in series],
                     "o-", ms=3, label=label, color=color)
    axes[2].set(title="Drift along supported paths", xlabel="Frames from start", ylabel="Endpoint error among reachable points (px)")
    axes[2].grid(alpha=.2)
    axes[2].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    cfg = document(SPEC)[STAGE]
    rematch = OUT / f"{REMATCH}-{cfg['rematch_attempt']:03d}"
    normalize_file = rematch / "source_snapshot/tum_flow_rematch_spec.json"
    normalize = document(normalize_file)[REMATCH]
    filtered = OUT / f"{FILTER}-{normalize['filter_attempt']:03d}"
    filter_spec = filtered / "source_snapshot/tum_flow_filter_spec.json"
    filter_cfg = document(filter_spec)[FILTER]
    replay = OUT / f"{REPLAY}-{filter_cfg['replay_attempt']:03d}"
    replay_spec = replay / "source_snapshot/tum_photometry_spec.json"
    original_cfg = document(replay_spec)[REPLAY]
    truth, frames, _, reference_cfg = sources_for(original_cfg)
    truth_spec = truth / "source_snapshot/tum_video_spec.json"
    plan = [r for r in document(replay / "plan.json") if r["lag"] == cfg["lag"]]
    assert len(plan) == len({r["clip"] for r in plan})
    dependencies = {replay: ("plan.json", "flow-samples.npz"), truth: ("tracks.npz",),
                    rematch: ("result.json",), frames: tuple(f"{r['clip']}.npz" for r in plan)}
    files = [normalize_file, filter_spec, replay_spec, truth_spec,
             *(folder / name for folder, names in dependencies.items() for name in (*names, "run.json"))]
    code = [Path(sys.modules[n].__file__) for n in ("tum_flow_rematch", "tum_photometry_replay", "tum_photometry_scores", "tum_video_geometry", "camera_math")]
    tol = original_cfg["reference_pixel_tolerance"]
    cv2.setNumThreads(2)
    with run(STAGE, Path(__file__), files, code, SPEC) as (out, cfg):
        bound = document(out / "run.json")["input_sha256"]
        for base, artifacts in dependencies.items():
            former = document(base / "run.json")
            assert former["status"] == "completed"
            for item in artifacts:
                k = (base / item).relative_to(ROOT).as_posix()
                assert bound[k] == former["output_sha256"][k]
        scored, step_scores, restarts, failed, saved_data = [], [], [], [], {}
        n_verified = 0
        with (np.load(truth / "tracks.npz", allow_pickle=False) as truths,
              np.load(replay / "flow-samples.npz", allow_pickle=False) as history):
            for case in plan:
                tag = pair_key(case)
                first, last = case["first"], case["last"]
                ident = {key: case[key] for key in ("clip", "sequence", "kind", "lag", "first", "last")}
                track = truths[tag]
                with np.load(frames / f"{case['clip']}.npz", allow_pickle=False) as packet:
                    ref, status = reference_trace(track, first, last, packet["sensor"].astype(np.float32) / 5000., packet["sensor_times"],
                                                  packet["camera"], packet["camera_to_world"], packet["position"], reference_cfg)
                    images = packet["rgb"][first:last + 1]
                subset, steps, restart, gates, arrays, direct = run_pair(images, track[:, :2], ident, ref, status, cfg, normalize, tol)
                old = history[tag + "/original"]
                np.testing.assert_array_equal(direct, old[:, :4])
                np.testing.assert_array_equal(in_flow_bounds(direct[:, :2], images.shape[1:3]), old[:, 4] > 0)
                n_verified += len(old)
                scored.extend(subset)
                step_scores.extend(steps)
                restarts.extend(restart)
                failed.extend(gates)
                saved_data.update({f"{tag}/{key}": array for key, array in arrays.items()})
                saved_data[f"{tag}/reference_uv"] = ref
                saved_data[f"{tag}/visibility"] = status
                print(f"{case['clip']}: direct, two-step, and adjacent paths on {len(track)} endpoints", flush=True)
        for name, entries in (("pair-scores", scored), ("path-progress", step_scores), ("restart-control", restarts), ("first-gate-failure", failed)):
            dev_core.csvout(out / f"{name}.csv", entries)
        np.savez_compressed(out / "paths.npz", **saved_data)
        metrics = ("reached_rate", "correct_rate", "step_gate_rate", "step_gate_correct_rate", "step_gate_wrong_rate",
                   "full_cycle_rate", "full_cycle_correct_rate", "full_cycle_wrong_rate", "endpoint_mean_px", "step_gate_endpoint_mean_px")
        summary = summarize(scored, ("method", "domain"), metrics)
        qualified_steps = [r for r in step_scores if r["points"] >= cfg["minimum_points_for_group_mean"]]
        progress = summarize(qualified_steps, ("method", "offset"), ("endpoint_mean_px",))
        plot(out / "temporal-chaining.png", summary, progress)
        dev_core.dump(out / "result.json", dict(protocol=cfg["protocol"], pairs=len(plan), verified_old_endpoints=n_verified,
                      methods=ARMS, reference_status_codes=VISIBILITY, step_gate_codes=GATES, synthetic_checks=synthetic_check(cfg),
                      candidate_rows=len(scored), path_rows=len(step_scores), summary=summary, progress=progress))


if __name__ == "__main__":
    main()
