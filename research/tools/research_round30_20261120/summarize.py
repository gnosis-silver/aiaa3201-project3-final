"""Pool paired surface errors with explicit layout and recording weights."""

from collections import defaultdict

import numpy as np


METHODS = ('raw', 'all_scale', 'compact_scale', 'spread_scale', 'compact_curve', 'spread_curve')
METRICS = tuple(f'{method}_absrel{frame}' for method in METHODS for frame in (0, 1))
BANDS = ('all', 'near', 'far', 'worst')
COMPARISONS = {'place_anchors': ('spread_scale', 'compact_scale'),
               'change_fit': ('spread_curve', 'spread_scale'),
               'versus_all': ('spread_curve', 'all_scale')}


def group(rows, *fields):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[name] for name in fields)].append(row)
    return grouped


def median(values):
    values = list(values)
    return float(np.median(values)) if values else None


def paired_difference(rows, first, second):
    differences = [row[first] - row[second] for row in rows]
    return dict(n=len(rows), improved=sum(value < -1.e-9 for value in differences),
                worsened=sum(value > 1.e-9 for value in differences), delta=median(differences))


def surface_blocks(rows):
    fields = ('case', 'endpoint', 'surface')
    surfaces = []
    for key, repetitions in group(rows, *fields).items():
        latest = repetitions[0]
        surfaces.append(dict(zip(fields, key), reference_m=latest['reference_m'], sequence=latest['sequence'],
                             **{metric: median(row[metric] for row in repetitions) for metric in METRICS}))
    blocks = []
    for key, scene in group(surfaces, 'case', 'endpoint').items():
        order = sorted(scene, key=lambda row: row['reference_m'])
        values = {'all': {metric: float(np.mean([row[metric] for row in scene])) for metric in METRICS}}
        if len(order) >= 2:
            values['near'] = {metric: order[0][metric] for metric in METRICS}
            values['far'] = {metric: order[-1][metric] for metric in METRICS}
            values['worst'] = {metric: max(row[metric] for row in scene) for metric in METRICS}
        blocks.append(dict(case=key[0], endpoint=key[1], sequence=order[0]['sequence'], surfaces=len(scene),
                           values=values))
    return surfaces, blocks


def combine(blocks):
    combined = {}
    for band in BANDS:
        measures = [block['values'][band] for block in blocks if band in block['values']]
        if measures:
            combined[band] = {metric: median(row[metric] for row in measures) for metric in METRICS}
    return combined


def record_pool(blocks):
    clips = [dict(sequence=sequence, case=case, values=combine(members))
             for (sequence, case), members in group(blocks, 'sequence', 'case').items()]
    records = {seq: rows for (seq,), rows in group(clips, 'sequence').items()}
    return clips, records


def details(rows, cover):
    return dict(attempted=len(cover), reference_ok=sum(row['reference_ok'] for row in cover),
                budget_ok=sum(row['anchor_budget_ok'] for row in cover), scored=len(rows),
                fit_region={name: dict(depth_ratio=median(row[f'{name}_far_m'] / row[f'{name}_near_m'] for row in rows),
                                       curves0=sum(row[f'{name}_curve_used0'] for row in rows),
                                       curves1=sum(row[f'{name}_curve_used1'] for row in rows),
                                       interpolation=sum(row[f'{name}_in_range'] for row in rows),
                                       anchor_absrel0=median(row[f'{name}_anchor_absrel0'] for row in rows
                                                             if row[f'{name}_anchor_absrel0'] is not None))
                            for name in ('compact', 'spread')},
                geometry_region={key: paired_difference([row for row in rows if row['spread_in_range'] == inside],
                                                        'spread_curve_absrel0', 'spread_scale_absrel0')
                                 for key, inside in (('inside', True), ('outside', False))})


def comparisons(rows):
    return {name: {f'frame{frame}': paired_difference(rows, f'{new}_absrel{frame}', f'{old}_absrel{frame}')
                    for frame in (0, 1)} for name, (new, old) in COMPARISONS.items()}


def grouped_evidence(rows, cover, is_capture):
    surfaces, blocks = surface_blocks(rows)
    result = dict(**details(rows, cover), unique_surfaces=len(surfaces), view_blocks=len(blocks),
                  coverage_near_far=sum('near' in block['values'] for block in blocks),
                  attached_scoring_points=sum(row['test_points'] for row in rows), compared_surfaces=comparisons(surfaces))
    if not is_capture:
        return dict(**result, errors=combine(blocks))

    clips, records = record_pool(blocks)
    cohorts = [dict(sequence=name, values=combine(clips_for_record)) for name, clips_for_record in records.items()]
    by_recording = {name: dict(errors=combine(clips_for_record), clips=len(clips_for_record),
                               view_blocks=sum(block['sequence'] == name for block in blocks),
                               surfaces=sum(row['sequence'] == name for row in surfaces))
                    for name, clips_for_record in records.items()}
    return dict(**result, errors=combine(cohorts), recordings=by_recording, clips=len(clips),
                withheld_recording={name: combine([cohort for cohort in cohorts if cohort['sequence'] != name])
                                    for name in records})


def summarize(synthetic_coverage, synthetic, capture_coverage, capture):
    result = {}
    for name, cover, rows, fields in (('synthetic', synthetic_coverage, synthetic,
                                         ('motion', 'baseline_m', 'noise_px', 'anchor_count')),
                                        ('capture', capture_coverage, capture, ('anchor_count',))):
        tables = group(rows, *fields)
        result[name] = [dict(zip(fields, key), **grouped_evidence(tables.get(key, []), members, name == 'capture'))
                        for key, members in sorted(group(cover, *fields).items())]
    return result
