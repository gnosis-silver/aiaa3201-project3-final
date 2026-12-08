"""Replay geometry, coverage, and card comparisons from bound round inputs."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import math
from pathlib import Path

import cv2
import numpy as np

from card import check_card
from junction import detect, half_rgb
from near_control import resample
from records import ASSETS, OUT, PROJECT, R17, SCENES, check_completed, csv_rows, digest, dump, load, stage_folder
from research_round17_20261119.correspondences import decode_pfm
from research_round27_20261120.synthetic import LAYOUTS, detect_center, raster
from surface import probe


def compare(expected, stored):
    for key, value in expected.items():
        actual = stored[key]
        if value is None:
            assert actual == '', (key, actual)
        elif isinstance(value, (float, np.floating)):
            np.testing.assert_allclose(float(actual), value, rtol=0, atol=1.e-10, err_msg=key)
        else:
            assert actual == str(value), (key, actual, value)


def unique(rows, fields):
    result = {tuple(row[field] for field in fields): row for row in rows}
    assert len(rows) == len(result)
    return result


def check_rgb(folder, review):
    queries = csv_rows(folder / 'queries.csv')
    reviewed = csv_rows(review / 'appearance.csv')
    assert [row['id'] for row in reviewed] == [row['id'] for row in csv_rows(folder / 'review_roster.csv')]
    by_pair = unique(queries, ('pair', 'kind'))
    for scene in SCENES:
        tee, edges = detect(half_rgb(ASSETS / scene / 'im0.png'))
        for i, (candidate, control) in enumerate(zip(tee, edges, strict=True), 1):
            key = f'{scene}-T{i:02}'
            compare(vars(candidate), by_pair[key, 'tee'])
            if control is not None:
                compare(vars(control), by_pair[key, 'edge'])
    for row in queries:
        angle = np.array([float(row[key]) for key in ('tx', 'ty', 'nx', 'ny')]).reshape(2, 2)
        np.testing.assert_allclose(angle @ angle.T, np.eye(2), atol=1.e-12)
        if row['kind'] == 'tee':
            other = by_pair[row['pair'], 'edge']
            assert row['scene'] == other['scene']
            assert abs(math.log(float(row['contrast']) / float(other['contrast']))) <= math.log(1.8)
            assert abs(angle[0] @ np.array([float(other['tx']), float(other['ty'])])) >= math.cos(math.radians(25))
    return len(queries), len(reviewed)


def check_synthetic(folder):
    rows = csv_rows(folder / 'rendered.csv')
    lookup = unique(rows, ('layout', 'variant'))
    assert len(lookup) == len(LAYOUTS) * 5
    matched = 0
    for index, settings in enumerate(LAYOUTS, 1):
        frames, z, direction = raster(*settings, 'tee')
        assert np.array_equal(frames[0], frames[1]) and np.array_equal(frames[0], frames[2])
        result = [lookup[str(index), variant] for variant in ('occluding', 'printed', 'reversed')]
        distance, order = detect_center(frames[0], direction)
        for frame, depths, row in zip(frames, z, result, strict=True):
            compare(dict(rgb_sha256=sha256(frame.tobytes()).hexdigest(), direction=order, distance=distance,
                         truth=int(np.sign(depths[1] - depths[0]))), row)
        matched += 1
        for control in ('straight', 'cross'):
            images, _, direction = raster(*settings, control)
            distance, order = detect_center(images[0], direction)
            compare(dict(rgb_sha256=sha256(images[0].tobytes()).hexdigest(), distance=distance,
                         direction=order, fired=distance is not None), lookup[str(index), control])
    return dict(exact_rgb_triplets=matched, evaluated_variants=len(rows))


def check_geometric_scores(folder, near, rgb):
    queries = csv_rows(rgb / 'queries.csv')
    rows = csv_rows(folder / 'per_query.csv')
    assert [r['id'] for r in rows] == [r['id'] for r in queries]
    stored = unique(rows, ('id',))
    secondary = unique(csv_rows(near / 'near_queries.csv'), ('id',))
    diag = unique(csv_rows(folder / 'reference_probes.csv'), ('id', 'offsets', 'subset'))
    assert len(diag) == 4 * len(rows) and len(secondary) == len(rows)
    for scene in SCENES:
        left, right = (decode_pfm((ASSETS / scene / f'disp{i}.pfm').read_bytes())[0] for i in (0, 1))
        depth = np.load(R17 / 'infer-001/depth' / f'{scene}-0.npy', allow_pickle=False)
        for query in (q for q in queries if q['scene'] == scene):
            key = query['id'],
            row = stored[key]
            compare(query, row)
            details, measures = probe(query, left, right, depth)
            compare(measures, row)
            for (offsets, subset), record in details.items():
                compare(record, diag[query['id'], offsets, subset])
            compare(resample(row, left, right, depth), secondary[key])
    return len(diag)


def check_rankings(folder):
    scores = csv_rows(folder / 'per_query.csv')
    chosen = csv_rows(folder / 'selection.csv')
    coverage = csv_rows(folder / 'coverage.csv')
    by_scene = defaultdict(list)
    by_group = defaultdict(list)
    for row in scores:
        by_scene[row['scene']].append(row)
    for row in chosen:
        by_group[row['scene'], row['coverage'], row['method']].append(row)
    metrics = {'depth': ('base', 'base_score'), 'depth_plane': ('plane', 'plane_score'),
               'depth_with_t': ('fused', 'fused_score'), 'depth_on_fused_selection': ('base', 'fused_score')}
    for (scene, coverage_value, method), picked in by_group.items():
        pred, prob = metrics[method]
        target = math.ceil(len(by_scene[scene]) * float(coverage_value))
        expected = sorted(by_scene[scene], key=lambda item: (-float(item[prob]), item['id']))[:target]
        assert len(picked) == target
        for rank, (observed, candidate) in enumerate(zip(picked, expected, strict=True), 1):
            compare(dict(rank=rank, id=candidate['id'], prediction=candidate[pred],
                         confidence=float(candidate[prob])), observed)
    per_id = unique(scores, ('id',))
    for count in coverage:
        picked = by_group[count['scene'], count['coverage'], count['method']]
        outcome = Counter()
        for row in picked:
            reference = per_id[row['id'],][count['reference']]
            if reference == '':
                outcome['unknown'] += 1
            elif row['prediction'] == '0':
                outcome['abstained'] += 1
            elif reference == '0':
                outcome['flat'] += 1
            elif reference == row['prediction']:
                outcome['correct'] += 1
            else:
                outcome['wrong_order'] += 1
        assert len(picked) == int(count['selected'])
        assert all(int(count[metric]) == outcome[metric] for metric in ('unknown', 'flat', 'correct', 'wrong_order', 'abstained'))
    return dict(individual_rankings=len(chosen), scene_coverage_rows=len(coverage))


def check_cards(folder, score, near):
    rows = csv_rows(folder / 'cards.csv')
    ledger = unique(rows, ('id', 'band'))
    source = unique(csv_rows(score / 'per_query.csv'), ('id',))
    closer = csv_rows(near / 'near_queries.csv')
    selected = [row for row in closer if row['kind'] == 'tee' and row['both_truth'] in ('-1', '1')
                and abs(float(row['pred_gap'])) <= math.log1p(.03)]
    assert len(ledger) == 2 * len(selected)
    for row in selected:
        query_id = row['id']
        entries, arrays = check_card(source[query_id,], row)
        placements = set()
        for entry in entries:
            stored = ledger[query_id, str(entry['band'])]
            compare(entry, stored)
            placements.add(stored['card_z_m'])
        assert len(placements) == 1
        with np.load(folder / f'{query_id}.npz', allow_pickle=False) as saved:
            assert set(saved.files) == set(arrays)
            for key, value in arrays.items():
                np.testing.assert_array_equal(saved[key], value)
    return dict(card_queries=len(selected), placement_rows=len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('rgb', 'review', 'synthetic', 'score', 'near', 'card'):
        parser.add_argument(f'--{name}-attempt', type=int, default=1)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    destination = OUT / f'DELIVERY_QA-{args.attempt:03}.json'
    assert not destination.exists(), destination
    rgb, review, synthetic, score, near, card = stages = [
        stage_folder(name, getattr(args, f'{name}_attempt'))
        for name in ('rgb', 'review', 'synthetic', 'score', 'near', 'card')
    ]
    rgb_receipt, reviewed, _, scored, narrow, card_receipt = [check_completed(folder) for folder in stages]
    assert all(name.endswith('/im0.png') for name in rgb_receipt['input_sha256'])
    assert rgb_receipt['ended'] <= reviewed['started'] and reviewed['ended'] <= scored['started']
    assert scored['ended'] <= narrow['started'] and narrow['ended'] <= card_receipt['started']

    n_queries, n_reviewed = check_rgb(rgb, review)
    synthesis = check_synthetic(synthetic)
    probes = check_geometric_scores(score, near, rgb)
    choices = check_rankings(score)
    cards = check_cards(card, score, near)

    previous = PROJECT / 'outputs/part2/part2a_nyu/test-frozen-20261114-001'
    qa = load(previous / 'QA.json')
    assert qa['sample_count'] == 654 and qa['status'] == 'passed'
    for name, key in (('FROZEN_PLAN.json', 'plan_sha256'), ('RESULTS.json', 'result_sha256')):
        assert digest(previous / name) == qa[key]
    bindings = [Path(__file__), previous / 'QA.json', *(folder / 'run.json' for folder in stages)]
    dump(destination, dict(status='passed', photographed_queries=n_queries, blind_rgb_review=n_reviewed,
                           probe_rows=probes, close_queries=n_queries, **synthesis, **choices, **cards,
                           prior_654_receipt_checked=True,
                           sha256={p.relative_to(PROJECT).as_posix(): digest(p) for p in bindings}))
    print(f'Verified {n_queries} queries, {probes} reference probes and {cards["card_queries"]} card cases.')


if __name__ == '__main__':
    main()
