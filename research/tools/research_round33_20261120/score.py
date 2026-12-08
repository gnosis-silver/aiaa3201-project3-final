"""Score continuity of both depth edges and compare translation controls."""

import argparse
from pathlib import Path

import numpy as np

from phase_paths import bound_run, dump, experiment, load, stage, write_csv
from predict import CYCLES, PADS, PHASES, pad_image
from summaries import summarize


ELEVATIONS = (.02, .03, .05)
EDGE = np.log1p(.01)
FRACTION = .70
SECTION_FOOT = 8


def profiles(depth, locus):
    lo, hi, line = [np.asarray(locus[x]) for x in ('lo', 'hi', 'line')]
    plane = depth if locus['axis'] == 'x' else np.swapaxes(depth, -1, -2)
    usable = SECTION_FOOT + int(np.max(hi-lo)) + 1 + SECTION_FOOT
    spans = lo[:, None] + np.arange(-SECTION_FOOT, usable-SECTION_FOOT)
    assert np.all(spans >= 0) and np.all(spans < plane.shape[-1])
    return -np.log(plane[..., line[:, None], spans].astype(np.float64))


def binoc_edges(profile, locus):
    width = np.asarray(locus['hi'])-np.asarray(locus['lo'])+1
    rows = np.arange(len(width))
    column = np.arange(profile.shape[-1])
    middle = SECTION_FOOT + (width-1)/2.
    delta = np.abs(column-middle[:, None])
    signal = np.where(delta <= np.maximum(.5, (width-1)*.24)[:, None], profile, np.nan)
    center = np.nanmedian(signal, axis=-1)
    before = np.median(profile[..., 1:6], axis=-1)
    after = np.median(profile[..., rows[:, None], SECTION_FOOT-1+width[:, None]+np.arange(3, 8)], axis=-1)
    strength = center-np.maximum(before, after)

    changes = np.diff(profile, axis=-1)
    leading = np.max(changes[..., SECTION_FOOT-3:SECTION_FOOT+2], axis=-1)
    trailing = np.max(-changes[..., rows[:, None], SECTION_FOOT-1+width[:, None]+np.arange(-2, 3)], axis=-1)
    loc = column - SECTION_FOOT
    inside = (loc >= -2) & (loc < width[:, None]+2)
    false_area = ((profile-np.maximum(before, after)[..., None] >= np.log1p(.03)) & inside).sum(axis=-1)/inside.sum(axis=-1)

    metrics = {'strength': 100.*np.median(strength, axis=-1), 'left_edge': 100.*np.median(leading, axis=-1),
               'right_edge': 100.*np.median(trailing, axis=-1), 'positive_area': 100.*np.mean(false_area, axis=-1)}
    edges = (leading >= EDGE) & (trailing >= EDGE)
    for threshold in ELEVATIONS:
        valid = (strength >= np.log1p(threshold)) & edges
        run = np.zeros(valid.shape[:-1], int)
        longest = run.copy()
        for good in np.moveaxis(valid, -1, 0):
            run = np.where(good, run+1, 0)
            longest = np.maximum(longest, run)
        suffix = f'{int(threshold*100):02}'
        metrics[f'continuity{suffix}'] = longest/len(width)
        metrics[f'detected{suffix}'] = longest >= np.ceil(FRACTION*len(width))
    return metrics


def grid_stats(data, locus):
    values = binoc_edges(profiles(data['depth'], locus), locus)
    hi = binoc_edges(profiles(data['high'], locus), locus)
    if 'auto' in data:
        auto = binoc_edges(profiles(data['auto'], locus), locus)
    else:
        auto = None
    return values, hi, auto


def model_profile_rows(data, normal, loco, info):
    for axis, pad, cycle, phase in np.ndindex(normal['strength'].shape):
        yield dict(**info, method='known', axis=str(data['axes'][axis]), fill=PADS[pad],
                   cycle=CYCLES[cycle], phase=PHASES[phase],
                   **{k: v[axis, pad, cycle, phase].item() for k, v in normal.items()})
    high, auto = loco
    yield dict(**info, method='high', axis='-', fill=PADS[0], cycle=0, phase=0,
               **{k: v.item() for k, v in high.items()})
    if auto is not None:
        for axis, cycle, phase in np.ndindex(auto['strength'].shape):
            yield dict(**info, method='auto', axis=str(data['axes'][axis]), fill=PADS[0],
                       cycle=(0,14)[cycle], phase=PHASES[phase],
                       **{k: v[axis, cycle, phase].item() for k, v in auto.items()})


def matched_pairs(samples):
    i = PHASES.index(-1)
    j = PHASES.index(0)
    earlier, later = samples[..., :-1, :], samples[..., 1:, :]
    same = np.stack((np.abs(earlier[..., i]-later[..., i]), np.abs(earlier[..., j]-later[..., j])), axis=-1)
    different = np.stack((np.abs(earlier[..., i]-later[..., j]), np.abs(earlier[..., j]-later[..., i])), axis=-1)
    return float(same.mean()), float(different.mean())


def cycle_correlation(array):
    phases = np.asarray(PHASES, dtype=float)
    phases -= phases.mean()
    centered = array-array.mean(axis=-1, keepdims=True)
    gradients = centered @ phases / (phases @ phases)
    detrended = centered-gradients[..., None]*phases
    a, b = detrended[:, :-1], detrended[:, 1:]
    norm = np.linalg.norm(a, axis=-1)*np.linalg.norm(b, axis=-1)
    vote = np.abs(norm) > 1.e-12
    return float(np.mean((a*b).sum(axis=-1)[vote]/norm[vote])) if vote.any() else None


def comparisons(depths, hi, auto, info, perpendicular):
    fixed = PHASES.index(0)
    proposed = PHASES.index(7)
    response, along = depths['strength'][perpendicular], depths['strength'][1-perpendicular]
    same, different = matched_pairs(response)
    same_along, different_along = matched_pairs(along)
    central = response[:, 1]
    dt = np.abs(response[0]-response[1]).mean()
    row = dict(**info, same_phase_log_points=same, adjacent_phase_log_points=different,
               along_same_log_points=same_along, along_adjacent_log_points=different_along,
               fill_log_points=float(dt), phase_span_log_points=float(np.ptp(central.mean(axis=0))),
               phase_residual_corr=cycle_correlation(response), along_residual_corr=cycle_correlation(along))
    for threshold in (2, 3, 5):
        name = f'detected{threshold:02}'
        det = depths[name][perpendicular]
        before = det[..., fixed]
        votes = det.sum(axis=(0, 1))
        alternatives = votes[np.arange(len(votes)) != fixed]
        row[f'base{threshold}'] = bool(det[0, 1, fixed])
        row[f'plus7{threshold}'] = bool(det[0, 1, proposed])
        row[f'high{threshold}'] = bool(hi[name])
        row[f'all_base_missing{threshold}'] = not bool(before.any())
        row[f'best_nonzero_votes{threshold}'] = int(alternatives.max())
        row[f'stable_alt{threshold}'] = not bool(before.any()) and bool((alternatives == 6).any())
        row[f'repeated5of6_alt{threshold}'] = not bool(before.any()) and bool((alternatives >= 5).any())
        row[f'single_alt{threshold}'] = not bool(det[0, 1, fixed]) and bool(np.delete(det[0,1], fixed).any())
        row[f'vary{threshold}'] = bool(det.any() and not det.all())
    area = depths['positive_area'][perpendicular]
    row.update(base_area=float(area[0,1,fixed]), plus7_area=float(area[0,1,proposed]), high_area=float(hi['positive_area']))
    if auto is not None:
        values = auto['detected03'][perpendicular]
        row.update(auto_base=bool(values[0, fixed]), auto_vary=bool(values.any() and not values.all()),
                   auto_both_alternative=bool(np.delete(values.all(axis=0), fixed).any()) and not bool(values[:, fixed].any()),
                   known_reflect_both_alternative=(not bool(depths['detected03'][perpendicular, 0, 1:, fixed].any()) and
                       bool(np.delete(depths['detected03'][perpendicular, 0, 1:].all(axis=0), fixed).any())))
    else:
        row.update(auto_base=None, auto_vary=None, auto_both_alternative=None, known_reflect_both_alternative=None)
    return row


def verify_integer_alignment(data, rgb):
    depth = data['depth'][0, 0, 1, PHASES.index(0)]
    for dx, dy in ((-17, 0), (0, 21), (14, 0), (0, -1)):
        _, (x, y, w, h) = pad_image(rgb, dx, dy, 'reflect')
        canvas = np.zeros((h+2*max(y, 32), w+2*max(x, 32)), dtype=np.float32)
        canvas[y:y+h, x:x+w] = depth
        assert np.array_equal(canvas[y:y+h, x:x+w], depth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--freeze-attempt', type=int, default=2)
    parser.add_argument('--inference-attempt', type=int, default=1)
    args = parser.parse_args()
    frozen = stage('freeze', args.freeze_attempt)
    inferred = stage('inference', args.inference_attempt)
    output = stage('score', args.attempt)
    sources = [Path(__file__), Path(__file__).with_name('predict.py'), Path(__file__).with_name('summaries.py')]
    assert load(inferred/'configuration.json')['freeze'] == frozen.name
    with experiment(output, sources, [*bound_run(frozen), *bound_run(inferred)], dict(
        elevations=ELEVATIONS, side_minimum=.01, continuity=FRACTION, freeze=frozen.name, inference=inferred.name)):
        complete, evidence, runtimes = [], [], []
        for scene in load(frozen/'sites.json'):
            name = scene['scene']
            if not scene['sites']:
                continue
            with (np.load(frozen/f'{name}.npz', allow_pickle=False) as source,
                  np.load(inferred/f'{name}.npz', allow_pickle=False) as saved):
                data = {key: saved[key] for key in saved.files}
                verify_integer_alignment(data, source['rgb'])
            times = data['timing']
            runtimes.append(dict(scene=name, typical_seconds=float(np.median(times)),
                                 pair_seconds=float(times[0, 0, 1, 2]+times[0, 0, 1, PHASES.index(7)]),
                                 high_seconds=float(data['high_seconds'])))
            for j, locus in enumerate(scene['sites']):
                m = ('x', 'y').index(locus['axis'])
                stats, high, auto = grid_stats(data, locus)
                info = dict(domain=scene['domain'], scene=name, site=j, kind=locus['kind'],
                            normal_axis=locus['axis'], vertical_slices=len(locus['line']), width_px=locus['width_px'])
                complete.extend(model_profile_rows(data, stats, (high, auto), info))
                evidence.append(comparisons(stats, high, auto, info, m))
        write_csv(output/'profiles.csv', complete)
        write_csv(output/'per_site.csv', evidence)
        write_csv(output/'runtime.csv', runtimes)
        dump(output/'summary.json', summarize(evidence, runtimes))


if __name__ == '__main__':
    main()
