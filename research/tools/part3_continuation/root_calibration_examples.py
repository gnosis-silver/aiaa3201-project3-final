"""Labeled visual evidence from fixed outer-fold models, never deployment fits.

Prior discussed IDs and automatically selected gain/loss extremes are shown.
This is retrospective illustration, with no new tuning or sample exclusion.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from core import ROOT, OUT, start, finish, fail, manifest, nyu_rows, metrics, csvout, sha, valid_gt
from calibration_models import apply, coefficient, features, curve_raw


def read_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return {int(row['id']): row for row in csv.DictReader(stream)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--outer-models', type=Path, required=True)
    ap.add_argument('--metrics', type=Path, required=True)
    ap.add_argument('--reference-metrics', type=Path, required=True)
    ap.add_argument('--method-key', default='')
    ap.add_argument('--name', default='calibration-visuals-001')
    args = ap.parse_args()
    models = json.loads(args.outer_models.read_text(encoding='utf-8'))
    models = models.get('outer', models)
    rows, reference = read_csv(args.metrics), read_csv(args.reference_metrics)
    assert set(rows) == set(reference) == set(manifest()['development_ids'])
    paired = sorted(((float(rows[i]['AbsRel'])-float(reference[i]['AbsRel']), i) for i in rows))
    anchors = [457, 495, 402, 451]
    best = [i for _, i in paired[:3]]
    worst = [i for _, i in paired[-3:]]
    ids = list(dict.fromkeys(anchors+best+worst))
    roles = {i: [label for label, group in [('prior_discussed', anchors),
             ('largest_gain_vs004', best), ('largest_loss_vs004', worst)] if i in group] for i in ids}
    folder, meta = start(args.name, 'root', dict(
        outer_models=str(args.outer_models), outer_models_sha256=sha(args.outer_models),
        source_metrics=str(args.metrics), source_metrics_sha256=sha(args.metrics),
        reference_metrics=str(args.reference_metrics), reference_sha256=sha(args.reference_metrics),
        method_key=args.method_key, ids=ids, selection_roles=roles,
        depth_color_range_m=[0,10], AbsRel_color_range=[0,.5],
        selection='prior IDs plus three largest paired gains/losses versus004; retrospective illustration',
        outer_models_only=True, no_retuning=True, ID451_unchanged=True))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.colors import Normalize
        cmap_depth = plt.colormaps['viridis'].copy()
        cmap_error = plt.colormaps['magma'].copy()
        cmap_depth.set_bad('black')
        cmap_error.set_bad('black')
        output_rows, paths = [], []
        max_metric_difference = 0.
        fold_map = manifest()['fold_by_id']
        for idx, rgb, gt, original in nyu_rows(ids, True):
            fold = str(fold_map[str(idx)])
            model = models[fold]
            if args.method_key:
                model = model[args.method_key]
            model = model.get('model', model)
            x = features(original, rgb)
            corrected = apply(original, model, rgb, x)
            old004 = np.clip(curve_raw(original, model['base']), .001, 10)
            original_metrics, new_metrics = metrics(original, gt), metrics(corrected, gt)
            common_metrics = metrics(old004, gt)
            difference = abs(new_metrics['AbsRel']-float(rows[idx]['AbsRel']))
            max_metric_difference = max(max_metric_difference, difference)
            assert difference < 1e-8
            assert abs(common_metrics['AbsRel']-float(reference[idx]['AbsRel'])) < 1e-8
            coefficients = coefficient(model, x).tolist()
            output_rows.append(dict(id=idx, fold=int(fold), roles=';'.join(roles[idx]),
                raw_AbsRel=original_metrics['AbsRel'], common004_AbsRel=common_metrics['AbsRel'],
                selected_AbsRel=new_metrics['AbsRel'], change_vs004=new_metrics['AbsRel']-common_metrics['AbsRel'],
                raw_RMSE=original_metrics['RMSE'], selected_RMSE=new_metrics['RMSE'],
                family=model['family'], coefficients=json.dumps(coefficients)))
            # Black means invalid supplied GT; errors use the same fixed range
            # in every example. The numerical metrics still use the course crop.
            valid = valid_gt(gt)
            raw = np.clip(original, .001, 10)
            error_raw = np.abs(raw-gt)/np.maximum(gt,.001)
            error_new = np.abs(corrected-gt)/np.maximum(gt,.001)
            panels = [('RGB', rgb, None),
                ('Supplied GT (m)', np.ma.masked_where(~valid, gt), 'depth'),
                ('Raw prediction (m)', raw, 'depth'),
                ('Fixed outer-fold correction (m)', corrected, 'depth'),
                ('Raw pixel AbsRel', np.ma.masked_where(~valid, error_raw), 'error'),
                ('Corrected pixel AbsRel', np.ma.masked_where(~valid, error_new), 'error')]
            fig, axes = plt.subplots(2,3,figsize=(12,8.4))
            fig.subplots_adjust(left=.025,right=.975,bottom=.16,top=.86,wspace=.08,hspace=.14)
            depth_image = error_image = None
            for ax,(title,value,kind) in zip(axes.flat, panels):
                if kind is None:
                    ax.imshow(value)
                elif kind == 'depth':
                    depth_image = ax.imshow(value,cmap=cmap_depth,norm=Normalize(0,10))
                else:
                    error_image = ax.imshow(value,cmap=cmap_error,norm=Normalize(0,.5))
                ax.set_title(title,fontsize=10)
                ax.set_xticks([])
                ax.set_yticks([])
            depth_axis=fig.add_axes([.075,.085,.37,.022])
            error_axis=fig.add_axes([.555,.085,.37,.022])
            depth_bar=fig.colorbar(depth_image,cax=depth_axis,orientation='horizontal')
            error_bar=fig.colorbar(error_image,cax=error_axis,orientation='horizontal')
            depth_bar.set_label('Depth in metres, fixed 0–10 m',fontsize=9)
            error_bar.set_label('Pixel AbsRel, fixed 0–0.5; higher values clipped',fontsize=9)
            depth_bar.ax.tick_params(labelsize=8)
            error_bar.ax.tick_params(labelsize=8)
            warning = ' | suspected source pairing anomaly; GT and scoring retained' if idx == 451 else ''
            fig.suptitle(f'ID {idx}, outer fold {fold} | {model["family"]}{warning}\n'
                f'Crop AbsRel: raw {original_metrics["AbsRel"]:.5f}, '
                f'004 {common_metrics["AbsRel"]:.5f}, new {new_metrics["AbsRel"]:.5f}\n'
                'Repeated development evidence; fixed colour scales; black GT/error = invalid supplied GT',fontsize=10)
            path = folder/f'ID{idx:04d}.png'
            fig.savefig(path,dpi=130)
            plt.close(fig)
            paths.append(str(path.relative_to(ROOT)))
        csvout(folder/'case_metrics.csv', output_rows)
        finish(folder,meta,dict(images=len(paths), paths=paths, ids=ids, roles=roles,
            max_metric_difference_from_registered_outer_csv=max_metric_difference,
            fixed_scales=True, deployment_models_not_used=True, no_test_access=True,
            limits='Post-hoc illustration, not fresh evaluation or proof of mechanism. '
                   'An image-level monotone map cannot reconstruct missing glass/overexposed geometry. '
                   'ID451 included with its original supplied GT.'))
        print(json.dumps(dict(images=len(paths), ids=ids,
                             max_metric_difference=max_metric_difference)),flush=True)
    except Exception:
        fail(folder,meta)
        raise


if __name__ == '__main__':
    main()
