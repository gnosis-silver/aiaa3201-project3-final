"""Fit and score a small correction-strength selector by recording."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


SPEC = Path(__file__).with_name("tum_strength_spec.json")
MODES = ("raw", "half_strength", "strict003", "train_fixed", "by_distance",
         "same_strength_mix", "hindsight_fixed", "hindsight_frame")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_ledger(path, inputs, strengths):
    groups = {name: [] for name in (*inputs["primary_sequences"], inputs["extra_sequence"])}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[row["sequence"]].append(row)
    records = {}
    for sequence, rows in groups.items():
        n = inputs["frames_per_sequence"]
        assert [int(row["frame"]) for row in rows] == list(range(n)), sequence
        assert len({row["rgb_file"] for row in rows}) == n
        total = np.array([int(row["feature_pixels"]) for row in rows])
        counts = np.array([[int(row[k]) for k in ("near_pixels", "far_pixels")] for row in rows])
        assert np.all(total > 0) and np.all(counts >= 0) and np.all(counts.sum(axis=1) <= total)
        losses = np.array([[float(r[f"{m}_absrel"]) for m in strengths] for r in rows])
        assert np.isfinite(losses).all() and (losses >= 0).all()
        records[sequence] = (counts / total[:, None], losses)
    return records


def fit(records, training, cfg):
    features = np.concatenate([records[s][0] for s in training])
    losses = np.concatenate([records[s][1] for s in training])
    w = np.concatenate([np.full(len(records[s][1]), 1 / (len(records[s][1]) * len(training))) for s in training])
    center = np.average(features, axis=0, weights=w)
    span = np.maximum(np.sqrt(np.average((features - center)**2, axis=0, weights=w)), cfg["feature_scale_floor"])
    matrix = np.column_stack((np.ones(len(features)), (features - center) / span))
    penalty = np.diag([0., cfg["ridge_penalty"], cfg["ridge_penalty"]])
    weighted = matrix.T * w
    relative = losses[:, 1:] - losses[:, :1]
    coefficients = np.linalg.solve(weighted @ matrix + penalty, weighted @ relative)
    constant = int(np.argmin(w @ losses))
    return center, span, features.min(axis=0), features.max(axis=0), coefficients, constant


def metrics(losses, assignments, major):
    change = losses - losses[:, :1]
    return dict(absrel=float(np.sum(losses * assignments, axis=1).mean()),
                improved_frames=float(np.sum((change < 0) * assignments)),
                major_regressions=float(np.sum((change > major) * assignments)),
                action_counts=assignments.sum(axis=0).tolist())


def evaluate(records, names, cfg):
    strength = cfg["strengths"]
    groups = names["primary_sequences"]
    plans = [("common", target, [s for s in groups if s != target]) for target in groups]
    plans.append(("office", names["extra_sequence"], groups))
    folds, decisions, score_rows = [], [], []
    for cohort, held, training in plans:
        x, actual = records[held]
        center, scale, lower, upper, coeff, fixed = fit(records, training, cfg)
        clipped = np.clip(x, lower, upper)
        outside = np.any(x != clipped, axis=1)
        matrix = np.column_stack((np.ones(len(x)), (clipped - center) / scale))
        prediction = np.column_stack((np.zeros(len(x)), matrix @ coeff))
        chosen = np.argmin(prediction, axis=1)
        onehot = np.eye(len(strength))
        selected = onehot[chosen]
        fixed_actions = [*range(len(strength)), fixed]
        fixed_choices = [np.tile(onehot[arm], (len(x), 1)) for arm in fixed_actions]
        assignments = (*fixed_choices, selected, np.tile(selected.mean(axis=0), (len(x), 1)),
                       np.tile(onehot[np.argmin(actual.mean(axis=0))], (len(x), 1)),
                       onehot[np.argmin(actual, axis=1)])
        meta = dict(cohort=cohort, recording=held, frames=len(x))
        folds.append(dict(**meta, training=training, train_frames=sum(len(records[s][0]) for s in training),
                          center=center.tolist(), scale=scale.tolist(), feature_min=lower.tolist(),
                          feature_max=upper.tolist(), coefficients=coeff.tolist(),
                          train_fixed=strength[fixed], outside_frames=int(outside.sum())))
        for i, (a, b) in enumerate(x):
            decisions.append(dict(cohort=cohort, recording=held, frame=i, near_fraction=a, far_fraction=b,
                                  outside_training=int(outside[i]), chosen=strength[chosen[i]],
                                  predicted_half_change=prediction[i, 1], predicted_full_change=prediction[i, 2],
                                  actual_selected_absrel=actual[i, chosen[i]]))
        for method, distribution in zip(MODES, assignments, strict=True):
            stats = metrics(actual, distribution, cfg["major_regression_absrel"])
            stats["change_from_raw"] = stats["absrel"] - float(actual[:, 0].mean())
            score_rows.append(dict(**meta, method=method, **stats))
    summary = {}
    for cohort in ("common", "office"):
        summary[cohort] = {}
        for method in MODES:
            rows = [r for r in score_rows if r["cohort"] == cohort and r["method"] == method]
            summary[cohort][method] = dict(recordings=len(rows), frames=sum(r["frames"] for r in rows),
                absrel=float(np.mean([r["absrel"] for r in rows])),
                change_from_raw=float(np.mean([r["change_from_raw"] for r in rows])),
                improved_frames=sum(r["improved_frames"] for r in rows),
                major_regressions=sum(r["major_regressions"] for r in rows),
                action_counts=np.sum([r["action_counts"] for r in rows], axis=0).tolist())
    return folds, decisions, score_rows, summary


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def figure(path, rows, folds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bank = {(r["recording"], r["method"]): r for r in rows}
    ids = [f["recording"] for f in folds]
    names = ("xyz", "desk", "structure\nnear", "office\nholdout")
    positions = np.arange(len(ids))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for i, (arm, label, color) in enumerate((
        ("half_strength", "Half", "#61768c"), ("strict003", "Full", "#ba704d"),
        ("by_distance", "Choose by distance", "#087d73"),
    )):
        x = positions + (i - 1) * .25
        change = [bank[s, arm]["change_from_raw"] * 100 for s in ids]
        harmed = [bank[s, arm]["major_regressions"] for s in ids]
        axes[0].bar(x, change, width=.24, color=color, label=label)
        axes[1].bar(x, harmed, width=.24, color=color)
    axes[0].axhline(0, linewidth=.8, color="#374151")
    axes[0].set(ylabel="AbsRel change from raw (pp)", title="Mean frame error by recording")
    axes[1].set(ylabel="Frames with >2 pp more error", title="Large regressions by recording")
    axes[0].legend(frameon=False, fontsize=9)
    for ax in axes:
        ax.set(xticks=positions, xticklabels=names)
        ax.axvline(2.5, ls=":", color="#9ca3af", lw=.9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--spec", default=SPEC, type=Path)
    args = parser.parse_args()
    spec = read(args.spec)
    cfg, names = spec["selection"], spec["tum-strength-inputs"]
    ledger = args.inputs / "frame-inputs.csv"
    receipt = args.inputs / "run.json"
    prior = read(receipt)
    assert prior["status"] == "completed" and prior["stage"] == "tum-strength-inputs"
    key = next(k for k in prior["output_sha256"] if k.endswith("/frame-inputs.csv"))
    assert sha(ledger) == prior["output_sha256"][key]
    records = load_ledger(ledger, names, cfg["strengths"])
    folds, decisions, rows, summary = evaluate(records, names, cfg)
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "decisions.csv", decisions)
    write_csv(args.output / "by-recording.csv", rows)
    figure(args.output / "correction-strength.png", rows, folds)
    inputs = [ledger, receipt, args.spec, Path(__file__)]
    result = dict(in_sha256={p.name: sha(p) for p in inputs}, folds=folds, totals=summary)
    (args.output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for cohort, table in summary.items():
        print(cohort, ", ".join(f"{arm}={line['absrel']*100:.3f}%" for arm, line in table.items()))


if __name__ == "__main__":
    main()
