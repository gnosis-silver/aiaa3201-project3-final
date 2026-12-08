"""Recompute the RGB choices, one-reading measurements, and geometry witness."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np
from PIL import Image

from paths31 import FORMAL, FROZEN, GEOMETRY, GEOMETRY_DEPTH, INFERRED, OUT, STEREO_QA
from paths31 import calibration, checked, csv_rows, decode_pfm, digest, dump, hashes, load, read_rgb, scene_files, stage
from measure import METHODS, NOISE_M
from reference import PARALLEL, PLANAR, SAME
from research_round28_20261120.synthetic import surfaces, trace
from select_points import GATE, SHELLS, select


STAGES = ('selection', 'measure', 'ambiguity')


def direct_rays(uv, k):
    pair = (uv - k[:2, 2]) / (k[0, 0], k[1, 1])
    return np.concatenate((pair, np.ones((*pair.shape[:-1], 1))), axis=-1)


def norm_length(uv, z, k):
    points = direct_rays(uv, k) * z[..., None]
    return np.linalg.norm(points[..., 1, :] - points[..., 0, :], axis=-1)


def check_reading(menu, support, left, right, fB):
    y, x = menu[support][:, ::-1].T
    disparity = left[y, x].astype(float)
    corresponding = x - disparity
    i = np.floor(corresponding).astype(int)
    neighbor = right[y, i+1] - right[y, i]
    right_disparity = right[y, i] + neighbor*(corresponding - i)
    difference = np.abs(disparity-right_disparity)
    assert np.isfinite(right_disparity).all() and np.all(disparity > 0.)
    assert (np.abs(neighbor) <= 1.).all() and (difference <= 1. + 1.e-7).all()
    assert (difference <= .01 * right_disparity + 1.e-7).all()
    return fB / disparity


def check_geometry(scene, domain, freeze, data, ref_stereo):
    k, ends = data['intrinsic'], data['endpoint']
    read = data['menu_reference_z']
    supported = np.isfinite(read)
    if domain == 'stereo':
        paths = scene_files(scene)
        camera = calibration(paths['calib.txt'])
        fB = camera['left'].fx * camera['baseline_m']
        left, right = [decode_pfm(paths[f'disp{j}.pfm'].read_bytes())[0] for j in (0, 1)]
        np.testing.assert_allclose(check_reading(freeze['menu'], supported, left, right, fB), read[supported])
        left_z = fB / left[ends[..., 1], ends[..., 0]].astype(float)
        np.testing.assert_allclose(norm_length(ends, left_z, k), [ref_stereo[i][0] for i in data['ids']], atol=1.e-6)
        np.testing.assert_allclose(data['length'], [fmean(ref_stereo[i]) for i in data['ids']], atol=1.e-9)
        np.testing.assert_array_equal(data['eligible'], [abs(a-b) <= .01 for a, b in
                                                        (ref_stereo[i] for i in data['ids'])])
        global_i = METHODS.index('global')
        global_z = data['range_m'][global_i]
        active = np.isfinite(global_z)
        np.testing.assert_allclose(check_reading(freeze['global_anchor'], active, left, right, fB), global_z[active])
    else:
        layout = surfaces(int(scene[-2:])-1)
        truth, label = trace(direct_rays(ends, k), layout)
        ref = norm_length(ends, truth, k)
        np.testing.assert_allclose(ref, data['length'], atol=1.e-9)
        np.testing.assert_array_equal(data['eligible'], (ref >= .08) & (ref <= 2.))
        anchor_truth, anchor_labels = trace(direct_rays(freeze['menu'], k), layout)
        np.testing.assert_allclose(anchor_truth[supported], read[supported], atol=1.e-9)
        np.testing.assert_array_equal(data['menu_kind'] == SAME,
                                      supported & (data['geometry'] == PLANAR)[:, None] &
                                      (anchor_labels == label[:, :1]))
    return int(supported.sum())


def verify_scene(scene, domain, selection, measure, entries, ref_stereo):
    if domain == 'synthetic':
        with np.load(GEOMETRY / f'{scene}.npz', allow_pickle=False) as geometry:
            rgb = geometry['rgb'][0]
        pred = np.load(GEOMETRY_DEPTH / f'{scene}.npy', mmap_mode='r', allow_pickle=False)[0]
    else:
        rgb = read_rgb(scene_files(scene)['im0.png'])
        pred = np.load(INFERRED / 'depth' / f'{scene}-0.npy', mmap_mode='r', allow_pickle=False)
    with (np.load(selection / f'{scene}.npz', allow_pickle=False) as frozen,
          np.load(measure / f'{scene}.npz', allow_pickle=False) as saved):
        ends = frozen['ends']
        replay = select(rgb, ends)
        for key, values in replay.items():
            np.testing.assert_array_equal(values, frozen[key])
        reads = check_geometry(scene, domain, frozen, saved, ref_stereo)
        ids, kind, anchors = saved['index'], saved['kind'], saved['anchor']
        at = {name: METHODS.index(name) for name in METHODS}
        np.testing.assert_array_equal(saved['rgb_admit'], frozen['trust'] <= GATE)
        np.testing.assert_array_equal(ids[at['rgb']], frozen['rgb_pick'])
        np.testing.assert_array_equal(ids[at['near']], frozen['nearest'])
        np.testing.assert_array_equal(ids[at['gated']], np.where(saved['rgb_admit'], frozen['rgb_pick'], -1))
        np.testing.assert_array_equal(anchors[at['global']], frozen['global_anchor'])
        independent = (anchors[..., None, :] != ends[None, :, :, :]).any(axis=-1).all(axis=-1)
        assert independent.all()
        for name, membership in (('matched_same', SAME), ('same', SAME), ('equal_depth', SAME),
                                 ('matched_parallel', PARALLEL), ('parallel', PARALLEL)):
            m = at[name]
            on = ids[m] >= 0
            assert (kind[m, on] == membership).all()
            assert (saved['geometry'][on] == PLANAR).all()
        matched = ids[at['matched_same']] >= 0
        np.testing.assert_array_equal(matched, ids[at['matched_parallel']] >= 0)
        rings = np.abs(np.asarray(SHELLS))
        np.testing.assert_array_equal(rings[ids[at['matched_same'], matched]], rings[ids[at['matched_parallel'], matched]])
        endpoints = pred[ends[..., 1], ends[..., 0]].astype(float)
        np.testing.assert_array_equal(endpoints, saved['endpoint_prediction'])
        output = saved['output_m']
        k = saved['intrinsic']
        for method, i in at.items():
            available = np.isfinite(saved['range_m'][i])
            if method not in ('global', 'raw'):
                r, sel = np.flatnonzero(available), ids[i, available]
                assert (sel >= 0).all()
                np.testing.assert_array_equal(anchors[i, available], frozen['menu'][r, sel])
                np.testing.assert_array_equal(saved['range_m'][i, available], saved['menu_reference_z'][r, sel])
            for j, perturb in enumerate(NOISE_M):
                if method == 'raw':
                    np.testing.assert_allclose(norm_length(ends, endpoints, k), output[i, j], atol=1.e-9)
                    continue
                actual = saved['range_m'][i, available] + perturb
                a = anchors[i, available]
                pred_at = pred[a[:, 1], a[:, 0]].astype(float)
                np.testing.assert_array_equal(pred_at, saved['anchor_prediction'][i, available])
                predicted_z = (np.repeat(actual[:, None], 2, axis=1) if method == 'equal_depth'
                               else endpoints[available] * (actual / pred_at)[:, None])
                np.testing.assert_allclose(norm_length(ends[available], predicted_z, k), output[i, j, available], atol=1.e-9)
                assert np.isnan(output[i, j, ~available]).all()
        count = len(entries)
        assert count == len(ends) and np.array_equal([int(r['id']) for r in entries], saved['ids'])
        for method, i in at.items():
            saved_as_text = [float(row[f'{method}_m']) if row[f'{method}_m'] else np.nan for row in entries]
            np.testing.assert_allclose(saved_as_text, output[i, 0], equal_nan=True)
        return count, reads, int(np.isfinite(output).sum()), int(matched.sum())


def audit_summary(scores, by_scene):
    summary = load(scores / 'summary.json')
    comparisons = (('matched_same', 'matched_parallel', 'all'), ('same', 'equal_depth', 'small_axial'),
                   ('same', 'equal_depth', 'large_axial'), ('rgb', 'near', 'all'))
    checked = 0
    for domain, main in summary['domains'].items():
        for a, b, group in comparisons:
            evidence = []
            for table in by_scene.values():
                rows = [r for r in table if r['domain'] == domain and r['eligible'] == 'True' and r[f'{a}_m'] and r[f'{b}_m']]
                if group != 'all':
                    rows = [r for r in rows if int(r['geometry']) == PLANAR and
                            (float(r['axial_fraction']) <= .2 if group == 'small_axial' else float(r['axial_fraction']) >= .4)]
                if rows:
                    errors = [fmean(100.*abs(float(row[f'{key}_m']) - float(row['ref_m'])) for row in rows) for key in (a, b)]
                    evidence.append((len(rows), *errors))
            outcome = main['groups'][group]['contrasts'][f'{a}_vs_{b}']
            assert outcome['count'] == sum(n for n, *_ in evidence)
            np.testing.assert_allclose([outcome['tested_cm'][0], outcome['baseline_cm'][0]],
                                       [fmean(row[j] for row in evidence) for j in (1, 2)], atol=1.e-10)
            checked += 1
    return checked


def audit_witness(folder):
    summary = load(folder / 'summary.json')
    uv = np.asarray(summary['endpoint_and_anchor_uv'])
    image = np.array(Image.open(folder / 'shared-rgb.png').convert('RGB'))
    lengths = []
    with np.load(folder / 'geometry.npz', allow_pickle=False) as scene:
        for case, reference in summary['length_m'].items():
            np.testing.assert_array_equal(image, scene[f'{case}_rgb'])
            depth = scene[f'{case}_z'][uv[:, 1], uv[:, 0]]
            assert depth[2] == summary['anchor_z_m']
            computed = norm_length(uv[None, :2], depth[None, :2], scene['intrinsic'])[0]
            np.testing.assert_allclose(computed, reference)
            lengths.append(computed)
    np.testing.assert_allclose(50.*np.ptp(lengths), summary['single_output_error_floor_cm'])
    return len(lengths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    for name in STAGES:
        parser.add_argument(f'--{name}-attempt', type=int, default=1)
    args = parser.parse_args()
    folders = {name: stage(name, getattr(args, name+'_attempt')) for name in STAGES}
    records = {name: checked(folder) for name, folder in folders.items()}
    assert records['selection']['end'] <= records['measure']['start']
    assert 'disp0.pfm' not in str(records['selection']['input_sha256'])
    cv2.setNumThreads(1)
    official = load(FORMAL/'QA.json')
    assert official['status'] == 'passed' and official['sample_count'] == 654
    for file, key in (('FROZEN_PLAN.json', 'plan_sha256'), ('RESULTS.json', 'result_sha256')):
        assert digest(FORMAL/file) == official[key]
    scores, selection = folders['measure'], folders['selection']
    tables = defaultdict(list)
    for row in csv_rows(scores / 'per_line.csv'):
        tables[row['scene']].append(row)
    old = defaultdict(dict)
    for row in csv_rows(FROZEN / 'pairs.csv'):
        if row['role'] == 'evaluation':
            old[row['scene']][int(row['pair_id'])] = [float(row[f'reference_{view}_m']) for view in ('left', 'right')]
    counts = [verify_scene(row['scene'], row['domain'], selection, scores, tables[row['scene']], old.get(row['scene']))
              for row in load(selection / 'roster.json')]
    offerings, reads, scores_checked, matching = map(sum, zip(*counts, strict=True))
    assert offerings == 19391
    qa = dict(status='passed', lines_replayed=offerings, scenes_replayed=len(counts), supported_candidate_ranges=reads,
              three_range_perturbation_lengths=scores_checked, parallel_shell_pairs=matching,
              independent_summary_contrasts=audit_summary(scores, tables),
              identical_image_controls=audit_witness(folders['ambiguity']), official_test_receipts_checked=True,
              sha256=hashes([Path(__file__), FORMAL/'QA.json', STEREO_QA, *(p/'run.json' for p in folders.values())]))
    path = OUT / f'DELIVERY_QA-{args.attempt:03}.json'
    assert not path.exists()
    dump(path, qa)
    print({key: value for key, value in qa.items() if key != 'sha256'}, flush=True)


if __name__ == '__main__':
    main()
