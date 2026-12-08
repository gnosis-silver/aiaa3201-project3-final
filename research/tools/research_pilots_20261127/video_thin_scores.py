"""Rebuild signed strip-edge and continuity scores from saved inverse-depth profiles."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


METHODS = ("ordered", "repeat", "dav2")
KINDS = ("rod", "paint")


def longest(mask):
    padded = np.r_[False, mask, False].astype(int)
    changes = np.diff(padded)
    begin, end = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
    return int(np.max(end - begin, initial=0))


def section_values(depth, scale, offset, width, radius):
    middle = np.abs(offset) <= max(.65, width * .22)
    left = (offset >= -width / 2 - 7) & (offset <= -width / 2 - 3)
    right = (offset >= width / 2 + 3) & (offset <= width / 2 + 7)
    assert all(mask.any(axis=-1).all() for mask in (middle, left, right)) and scale > 0
    medians = [np.nanmedian(np.where(mask, depth, np.nan), axis=-1).astype(np.float64) for mask in (middle, left, right)]
    strength = (medians[0] - np.maximum(medians[1], medians[2])) / scale
    mid = (offset[:, 1:] + offset[:, :-1]) / 2
    diff = np.diff(depth.astype(np.float64), axis=-1) / scale
    rising = np.max(np.where(np.abs(mid + width / 2) <= radius, diff, -np.inf), axis=-1)
    falling = np.max(np.where(np.abs(mid - width / 2) <= radius, -diff, -np.inf), axis=-1)
    assert np.isfinite(strength).all() and np.isfinite(rising).all() and np.isfinite(falling).all()
    return strength, rising, falling


def read_profile(depth, scale, offset, width, cfg):
    center, left, right = section_values(depth, scale, offset, width, cfg["edge_radius_px"])
    both = (left >= cfg["edge_minimum"]) & (right >= cfg["edge_minimum"])
    required = int(np.ceil(len(center) * cfg["section_fraction"]))
    result = dict(sections=len(center), ordered_center_sections=int(np.count_nonzero(center > 0)),
                  median_center_pct=100 * float(np.median(center)), median_left_pct=100 * float(np.median(left)),
                  median_right_pct=100 * float(np.median(right)), both_edge_sections=int(np.count_nonzero(both)),
                  both_edge_contiguous=longest(both), both_edge_detected=int(longest(both) >= required),
                  center_order_detected=int(longest(center > 0) >= required))
    for threshold in cfg["center_thresholds"]:
        valid = both & (center >= threshold)
        suffix = f"{int(round(100 * threshold)):02d}"
        result[f"joint_run_{suffix}"] = longest(valid)
        result[f"joint_{suffix}"] = int(result[f"joint_run_{suffix}"] >= required)
    return result


def frame_rows(profiles, layouts, cfg):
    rows, matched = [], []
    for item in layouts:
        key = item["layout"]
        switch = item["switch"]
        for size in cfg["target_slots"]:
            tag = f"{key}__{size}__"
            depth, spread, offsets, times = [profiles[tag + name] for name in ("depth", "scales", "offset", "slots")]
            assert times.tolist() == cfg["target_slots"][size]
            widths = item["strip_width_px"]
            for m, method in enumerate(METHODS):
                for j, t in enumerate(times.tolist()):
                    for i, (kind, width) in enumerate(zip(item["labels"], widths, strict=True)):
                        scores = read_profile(depth[m, j, i], spread[m, j], offsets[j, i], width, cfg)
                        rows.append(dict(layout=key, size=int(size), method=method, frame=t, strip=i, kind=kind, width_px=width, **scores))
            slot = cfg["anchor_slot"]
            j = times.tolist().index(slot)
            painted, paint_scale = [profiles[tag + k] for k in ("matched_paint", "matched_scale")]
            common = dict(layout=key, size=int(size), frame=slot, strip=switch, width_px=widths[switch])
            for label, data, scale in (("rod", depth[0, j], spread[0, j]), ("paint", painted, paint_scale.item())):
                scores = read_profile(data[switch], scale, offsets[j, switch], widths[switch], cfg)
                matched.append(dict(**common, kind=label, **scores))
    return rows, matched


def by_site(rows, joint):
    bank = {}
    for row in rows:
        tag = tuple(row[key] for key in ("layout", "size", "method", "strip", "kind", "width_px"))
        bank.setdefault(tag, []).append(row)
    results = []
    for (layout, size, method, strip, kind, width), frames in bank.items():
        times = [r["frame"] for r in frames]
        det = np.array([r[joint] for r in frames], dtype=bool)
        continuous = len(times) > 1 and np.all(np.diff(times) == 1)
        results.append(dict(layout=layout, size=size, method=method, strip=strip, kind=kind, width_px=width,
                            target_count=len(times), detections=int(det.sum()), never_seen=int(not det.any()),
                            always_seen=int(det.all()), flips=int(np.count_nonzero(np.diff(det))) if continuous else None,
                            longest_detected=longest(det) if continuous else None, longest_missing=longest(~det) if continuous else None))
    return results


def report(rows, sites, matched, cfg, joint):
    summaries, widths, transitions, shared_sizes, context = [], [], [], [], []
    for size in map(int, cfg["target_slots"]):
        for method in METHODS:
            for kind in KINDS:
                subset = [r for r in rows if (r["size"], r["method"], r["kind"]) == (size, method, kind)]
                records = [r for r in sites if (r["size"], r["method"], r["kind"]) == (size, method, kind)]
                flips = [r["flips"] for r in records if r["flips"] is not None]
                misses = [r["longest_missing"] for r in records if r["longest_missing"] is not None]
                prefix = dict(size=size, method=method, kind=kind)
                summaries.append(dict(**prefix, strips=len(records), targets=len(subset), detections=sum(r[joint] for r in subset),
                                   edges_only=sum(r["both_edge_detected"] for r in subset),
                                   correct_center_sign=sum(r["center_order_detected"] for r in subset),
                                   **{key: sum(r[key] for r in records) for key in ("never_seen", "always_seen")},
                                   total_flips=sum(flips) if flips else None,
                                   average_longest_missing=float(np.mean(misses)) if misses else None,
                                   thresholds={str(v): sum(r[f"joint_{int(round(v*100)):02d}"] for r in subset) for v in cfg["center_thresholds"]}))
                for w in cfg["rod_widths_px"]:
                    part = [r for r in subset if r["width_px"] == w]
                    widths.append(dict(**prefix, width_px=w, targets=len(part), detections=sum(r[joint] for r in part)))
                if size == 280:
                    common = set(cfg["target_slots"]["518"])
                    arms = [r for r in subset if r["frame"] in common]
                    high = [r for r in rows if (r["size"], r["method"], r["kind"]) == (518, method, kind)]
                    assert [(r["layout"], r["frame"], r["strip"]) for r in arms] == [(r["layout"], r["frame"], r["strip"]) for r in high]
                    shared_sizes.append(dict(method=method, kind=kind, targets=len(arms), regular=sum(r[joint] for r in arms), higher=sum(r[joint] for r in high)))
        for kind in KINDS:
            anchor = {(r["layout"], r["frame"], r["strip"]): r[joint] for r in rows
                      if (r["size"], r["method"], r["kind"]) == (size, "ordered", kind)}
            for method in METHODS[1:]:
                counter = {(r["layout"], r["frame"], r["strip"]): r[joint] for r in rows
                           if (r["size"], r["method"], r["kind"]) == (size, method, kind)}
                assert anchor.keys() == counter.keys()
                change = Counter(anchor[key] - counter[key] for key in anchor)
                transition = Counter()
                for key, current in anchor.items():
                    transition[key[0]] += current - counter[key]
                transitions.append(dict(size=size, kind=kind, compared_to=method, target_count=len(anchor),
                                        detected_only_ordered=change[1], detected_only_other=change[-1],
                                        more_in_ordered=sum(v > 0 for v in transition.values()), less_in_ordered=sum(v < 0 for v in transition.values()),
                                        layout_differences=dict(transition)))
        paired = {r["layout"]: r for r in matched if r["size"] == size and r["kind"] == "rod"}
        printed = {r["layout"]: r for r in matched if r["size"] == size and r["kind"] == "paint"}
        context.append(dict(size=size, anchors=len(paired), rod_detected=sum(r[joint] for r in paired.values()),
                            paint_detected=sum(r[joint] for r in printed.values()),
                            rod_only=sum(r[joint] and not printed[n][joint] for n, r in paired.items()),
                            paint_only=sum(r[joint] and not paired[n][joint] for n, r in printed.items()),
                            rod_larger_center=sum(r["median_center_pct"] > printed[n]["median_center_pct"] for n, r in paired.items()),
                            center_difference_by_layout={name: item["median_center_pct"] - printed[name]["median_center_pct"] for name, item in paired.items()}))
    return dict(summaries=summaries, widths=widths, paired=transitions, common_high_resolution_frames=shared_sizes, matched_context=context)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(path, summary, example, rows, primary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    fig, axes = plt.subplots(2, 3, figsize=(12.8, 6.4), layout="constrained")
    for ax, image, t in zip(axes[0, :2], example["rgb"], example["slots"], strict=True):
        ax.imshow(image)
        ax.set_title(f"Same rendered layout · frame {t}")
        ax.axis("off")
    names = ("VDA · full sequence", "VDA · repeated frame", "DAv2 · single frame")
    colors = ("#087d71", "#607487", "#bd7746")
    for ax, arm in zip(axes[1, :2], KINDS, strict=True):
        for i, method in enumerate(METHODS):
            positions = np.arange(2) + (i - 1) * .23
            values = [summary[size, method, arm]["detections"] / summary[size, method, arm]["targets"] * 100 for size in (280, 518)]
            ax.bar(positions, values, width=.22, color=colors[i], label=names[i])
        ax.set(title={"rod": "Foreground detected", "paint": "Paint called foreground"}[arm], ylabel="Scored targets (%)",
               xticks=(0, 1), xticklabels=("280 px", "518 px"))
    subset = [r for r in rows if r["layout"] == str(example["layout"]) and r["size"] == 280 and r["kind"] == "rod"]
    strips = sorted({r["strip"] for r in subset})
    frames = sorted({r["frame"] for r in subset})
    for ax, i in zip(axes[:, 2], strips, strict=True):
        bank = {(r["method"], r["frame"]): r[primary] for r in subset if r["strip"] == i}
        array = np.array([[bank[method, t] for t in frames] for method in METHODS])
        ax.imshow(array, aspect="auto", cmap=ListedColormap(["#e7e9ed", "#149285"]), vmin=0, vmax=1,
                  extent=(frames[0]-.5, frames[-1]+.5, 2.5, -.5), interpolation="nearest")
        target = next(r for r in subset if r["strip"] == i)
        ax.set(title=f"Example rod · {target['width_px']:g} px wide", yticks=range(3), yticklabels=names,
               xlabel="Target frame · green means both edges and center pass")
    axes[1, 0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_scores(profiles, layouts, cfg, example, out):
    primary = f"joint_{int(round(cfg['primary_threshold'] * 100)):02d}"
    rows, matched = frame_rows(profiles, layouts, cfg)
    sites = by_site(rows, primary)
    results = report(rows, sites, matched, cfg, primary)
    write_csv(out / "per-frame.csv", rows)
    write_csv(out / "per-strip.csv", sites)
    write_csv(out / "matched-context.csv", matched)
    (out / "result.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = {(r["size"], r["method"], r["kind"]): r for r in results["summaries"]}
    plot(out / "thin-structure-continuity.png", summary, example, rows, primary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--spec", type=Path, default=Path(__file__).with_name("video_thin_spec.json"))
    args = parser.parse_args()
    cfg = json.loads(args.spec.read_text(encoding="utf-8-sig"))["video-thin"]
    prior = json.loads((args.run / "inputs.json").read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=False)
    with np.load(args.run / "profiles.npz", allow_pickle=False) as profiles, np.load(args.run / "example.npz", allow_pickle=False) as example:
        write_scores(profiles, prior["layouts"], cfg, dict(example), args.output)


if __name__ == "__main__":
    main()
