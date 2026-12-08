"""Surface- and scene-level paired comparisons for the one-reading budget."""

import math

import numpy as np

from reference import CROSS, OTHER, PARALLEL, PLANAR, SAME, UNKNOWN, UNRESOLVED


GROUPS = ('all', 'planar', 'small_axial', 'large_axial', 'cross')
PAIRS = (('same', 'raw'), ('same', 'global'), ('same', 'parallel'), ('matched_same', 'matched_parallel'),
         ('same', 'equal_depth'), ('rgb', 'near'), ('gated', 'raw'), ('gated', 'near'))


def slices(data):
    ok = data['eligible']
    planar = data['geometry'] == PLANAR
    axial = data['axial_fraction']
    return dict(all=ok, planar=ok & planar, small_axial=ok & planar & (axial <= .20),
                large_axial=ok & planar & (axial >= .40), cross=ok & (data['geometry'] == CROSS))


def mean_or_none(values):
    return float(np.mean(values)) if len(values) else None


def pair(blocks, m, prior, indices):
    a, b = indices[m], indices[prior]
    by_scene = []
    for name, (case, mask) in blocks.items():
        output = case['output_m']
        shared = mask & np.isfinite(output[a, 0]) & np.isfinite(output[b, 0])
        if not shared.any():
            continue
        ref = case['length'][shared]
        test_a, test_b = np.abs(output[a][:, shared]-ref) * 100., np.abs(output[b][:, shared]-ref) * 100.
        change = test_a[0] - test_b[0]
        by_scene.append(dict(scene=name, count=len(ref), tested_cm=test_a.mean(axis=1).tolist(),
                             baseline_cm=test_b.mean(axis=1).tolist(),
                             delta_cm=float(change.mean()), improved=int((change < -1.e-9).sum()),
                             worse_2cm=int((change >= 2.).sum()), high_cm=(int((test_a[0] > 5.).sum()),
                                                                           int((test_b[0] > 5.).sum()))))
    if not by_scene:
        return dict(count=0, by_scene=[])
    deltas = np.array([row['delta_cm'] for row in by_scene])
    rng = np.random.default_rng(320131)
    draw = deltas[rng.integers(len(deltas), size=(4000, len(deltas)))].mean(axis=1)
    return dict(count=sum(row['count'] for row in by_scene), scenes=len(by_scene),
                improved=sum(r['improved'] for r in by_scene), worse_2cm=sum(r['worse_2cm'] for r in by_scene),
                high_cm=np.sum([r['high_cm'] for r in by_scene], axis=0).tolist(),
                tested_cm=np.mean([r['tested_cm'] for r in by_scene], axis=0).tolist(),
                baseline_cm=np.mean([r['baseline_cm'] for r in by_scene], axis=0).tolist(),
                delta_cm=float(deltas.mean()), interval95_cm=np.quantile(draw, [.025, .975]).tolist(), by_scene=by_scene)


def known_wrong(case, method):
    kind = case['kind'][method]
    return (case['geometry'] == CROSS) | (kind == OTHER) | (kind == PARALLEL)


def policies(blocks, indices):
    methods = ('near', 'rgb', 'gated', 'global')
    diagnostics = {}
    for method in methods:
        index = indices[method]
        counts = []
        for case, mask in blocks.values():
            admit = case['rgb_admit'] if method == 'gated' else np.ones(len(mask), bool)
            passed = mask & admit
            available = np.isfinite(case['output_m'][index, 0])
            read = passed & available
            cm = 100.*np.abs(case['output_m'][index, 0] - case['length'])
            counts.append(dict(offered=int(mask.sum()), accepted=int(passed.sum()), declined=int((mask & ~admit).sum()),
                               scored=int(read.sum()), no_reference=int((passed & ~available).sum()),
                               demonstrably_wrong_surface=int((read & known_wrong(case, index)).sum()),
                               same_surface=int((read & (case['kind'][index] == SAME)).sum()),
                               large_error=int((read & (cm > 5.)).sum())))
        diagnostics[method] = {key: sum(row[key] for row in counts) for key in counts[0]}
    return diagnostics


def retained(blocks, indices):
    result = []
    for fraction in (.25, .50, .75, 1.):
        stats = []
        for name, (case, mask) in blocks.items():
            outputs = case['output_m'][:, 0]
            is_shared = mask & np.isfinite(outputs[indices['near']]) & np.isfinite(outputs[indices['rgb']])
            present = np.flatnonzero(is_shared)
            budget = math.ceil(fraction * len(present))
            if not budget:
                continue
            for method, evidence in (('near', 'nearest_trust'), ('rgb', 'trust')):
                accepted = present[np.argsort(case[evidence][present], kind='stable')[:budget]]
                index = indices[method]
                absolute = 100.*np.abs(outputs[index, accepted] - case['length'][accepted])
                stats.append(dict(scene=name, budget=budget, method=method, mean_cm=float(absolute.mean()),
                                  big=sum(value > 5. for value in absolute),
                                  wrong=int(known_wrong(case, index)[accepted].sum())))
        levels = {}
        for method in ('near', 'rgb'):
            subset = [row for row in stats if row['method'] == method]
            levels[method] = dict(count=sum(row['budget'] for row in subset),
                                  scene_mean_cm=mean_or_none([row['mean_cm'] for row in subset]),
                                  big_error=int(sum(row['big'] for row in subset)),
                                  wrong_anchor=sum(row['wrong'] for row in subset))
        result.append(dict(fraction=fraction, methods=levels))
    return result


def summarize(cases, methods, noise_m):
    indices = {method: i for i, method in enumerate(methods)}
    result = dict(reading_shift_m=noise_m, domains={})
    for domain in ('synthetic', 'stereo'):
        by_domain = {name: (case, slices(case)) for name, case in cases.items() if case['domain'] == domain}
        domain_record = dict(scenes=len(by_domain), offered=sum(len(case['length']) for case, _ in by_domain.values()),
                             geometry_unknown=sum(int((case['eligible'] & (case['geometry'] == UNKNOWN)).sum())
                                                  for case, _ in by_domain.values()), groups={})
        for key in GROUPS:
            blocks = {name: (case, cohort[key]) for name, (case, cohort) in by_domain.items()}
            groups = dict(reference_count=sum(int(mask.sum()) for _, mask in blocks.values()),
                          policies=policies(blocks, indices), contrasts={})
            for new, old in PAIRS:
                groups['contrasts'][f'{new}_vs_{old}'] = pair(blocks, new, old, indices)
            if key in ('all', 'planar', 'cross'):
                groups['coverage'] = retained(blocks, indices)
            domain_record['groups'][key] = groups
        result['domains'][domain] = domain_record
    return result


def records(domain, scene, result, methods):
    for j, key in enumerate(result['ids']):
        uv = result['endpoint'][j]
        row = dict(domain=domain, scene=scene, id=int(key), u0=int(uv[0, 0]), v0=int(uv[0, 1]),
                   u1=int(uv[1, 0]), v1=int(uv[1, 1]), ref_m=float(result['length'][j]),
                   eligible=bool(result['eligible'][j]), geometry=int(result['geometry'][j]),
                   axial_fraction=float(result['axial_fraction'][j]), rgb_chosen=bool(result['rgb_admit'][j]),
                   rgb_evidence=float(result['trust'][j]))
        for i, method in enumerate(methods):
            shown = result['output_m'][i, 0, j]
            row[f'{method}_m'] = float(shown) if np.isfinite(shown) else None
            if method == 'raw':
                continue
            x, y = result['anchor'][i, j]
            reading = result['range_m'][i, j]
            row.update({f'{method}_u': int(x) if x >= 0 else None, f'{method}_v': int(y) if y >= 0 else None,
                        f'{method}_anchor_kind': int(result['kind'][i, j]),
                        f'{method}_range_m': float(reading) if np.isfinite(reading) else None})
        yield row
