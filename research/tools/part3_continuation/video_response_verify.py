"""Fixed synthetic response diagnostics, independent of any course dataset.

These deliberately include exact changing signals: lower temporal variation
alone cannot establish more accurate depth. They do not choose a new recipe.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from core import start, finish, fail, dump, csvout
from video_runtime import fuse, RECOMMENDED


def scenarios():
    rng = np.random.default_rng(320111125)
    frames, h, w = 48, 72, 112
    yy, xx = np.indices((h, w), dtype=np.float32)
    plane = .4 + .03 * xx / w + .02 * yy / h
    static = np.repeat(plane[None], frames, axis=0)
    noisy = np.stack([plane + cv2.GaussianBlur(
        rng.normal(0, .06, (h, w)).astype(np.float32), (5, 5), .8)
        for _ in range(frames)])
    ramp = np.stack([plane + .008 * t for t in range(frames)])
    jump = static.copy()
    jump[16:] += .3
    moving = np.empty_like(static)
    for t in range(frames):
        moving[t] = .25
        left = 8 + t
        moving[t, 20:54, left:left + 24] = .75
    return [
        dict(name='static_noisy', truth=static, observed=noisy, reset=False,
             meaning='stationary surface with independent synthetic noise'),
        dict(name='exact_ramp', truth=ramp, observed=ramp, reset=False,
             meaning='true gradual change, noiseless current estimate'),
        dict(name='exact_jump_unflagged', truth=jump, observed=jump, reset=False,
             meaning='true abrupt change not flagged by visibility'),
        dict(name='exact_jump_reset', truth=jump, observed=jump, reset=True,
             meaning='same true change, visibility reset at transition'),
        dict(name='moving_edge_bad_warp', truth=moving, observed=moving, reset=False,
             meaning='moving edge with deliberately incorrect identity warp'),
    ]


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--name', default='video-response-001')
    args = ap.parse_args()
    recipes = dict(raw=None, weak_fixed=dict(weight=.1),
                   strong_fixed=dict(weight=.75), bounded=dict(RECOMMENDED))
    folder, meta = start(args.name, 'video', dict(
        source='entirely synthetic; no image, prediction or GT dataset opened',
        recipes=recipes, frames=48, shape=[72, 112],
        purpose='noise versus real-change response; no recipe selection',
        synthetic_truth_used_only_to_score=True))
    try:
        rows = []
        summaries = {}
        for item in scenarios():
            truth, observed = item['truth'], item['observed']
            summaries[item['name']] = {}
            for method, config in recipes.items():
                outputs = [observed[0].copy()]
                for t in range(1, len(observed)):
                    allowed = np.ones(observed[t].shape, bool)
                    if item['reset'] and t == 16:
                        allowed[:] = False
                    if config is None:
                        output = observed[t].copy()
                    else:
                        output = fuse(observed[t], outputs[-1], allowed,
                                      np.ones_like(observed[t]), config)
                    outputs.append(output)
                outputs = np.stack(outputs)
                error = outputs - truth
                temporal = np.abs(np.diff(outputs, axis=0))
                per_frame = np.abs(error).mean(axis=(1, 2))
                for t in range(len(observed)):
                    rows.append(dict(scenario=item['name'], method=method, frame=t,
                        MAE=float(per_frame[t]), signed_error=float(error[t].mean()),
                        max_abs_error=float(np.abs(error[t]).max()),
                        temporal_change=None if t == 0 else float(temporal[t-1].mean())))
                summary = dict(MAE=float(np.abs(error).mean()),
                    max_abs_error=float(np.abs(error).max()),
                    mean_temporal_change=float(temporal.mean()),
                    max_change_from_current=float(np.abs(outputs-observed).max()),
                    final_signed_bias=float(error[-1].mean()))
                if 'jump' in item['name']:
                    after = per_frame[16:]
                    okay = np.flatnonzero(after <= .001)
                    summary['recovery_frames_after_transition'] = int(okay[0]) if len(okay) else None
                    summary['transition_MAE'] = float(after[0])
                summaries[item['name']][method] = summary
        csvout(folder/'per_frame.csv', rows)
        dump(folder/'summary.json', summaries)
        checks = dict(
            bounded_changes_within_frozen_cap=all(
                values['bounded']['max_change_from_current'] <= .020001
                for values in summaries.values()),
            reset_transition_exact=summaries['exact_jump_reset']['bounded']['transition_MAE'] == 0.,
            raw_exact_signals_exact=all(summaries[name]['raw']['MAE'] == 0.
                for name in ['exact_ramp','exact_jump_unflagged','exact_jump_reset','moving_edge_bad_warp']),
            stationary_synthetic_noise_reduced=(summaries['static_noisy']['bounded']['MAE'] <
                                                summaries['static_noisy']['raw']['MAE']),
            bounded_can_lag_true_change=summaries['exact_ramp']['bounded']['MAE'] > 0.,
            no_course_dataset_access=True, no_recipe_retuned=True)
        assert all(checks.values())
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
        selected = ['static_noisy', 'exact_ramp', 'exact_jump_unflagged', 'moving_edge_bad_warp']
        for ax, name in zip(axes.flat, selected):
            for method in recipes:
                rr = [r for r in rows if r['scenario'] == name and r['method'] == method]
                ax.plot([r['frame'] for r in rr], [r['MAE'] for r in rr], label=method)
            ax.set_title(name.replace('_', ' '))
            ax.set_xlabel('Frame')
            ax.set_ylabel('MAE to known synthetic signal')
            ax.grid(alpha=.2)
        axes.flat[0].legend(fontsize=8)
        fig.suptitle('Frozen temporal recipes: noise reduction and true-change lag\n'
                     'Synthetic stress diagnostics; no course-data accuracy claim')
        fig.savefig(folder/'response.png', dpi=150)
        fig.savefig(folder/'response.svg')
        plt.close(fig)
        finish(folder, meta, dict(checks=checks, summary=summaries,
            limits='Synthetic examples do not prove accuracy on the real clip. '
                   'Incorrect warp/visibility is intentional in stress scenarios. '
                   'Frozen settings; no selection or course dataset access.'))
        print(json.dumps(dict(run=args.name, checks=checks, summary=summaries)), flush=True)
    except Exception:
        fail(folder, meta)
        raise


if __name__ == '__main__':
    run()
