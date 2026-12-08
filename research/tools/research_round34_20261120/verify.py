"""Independently check the aperture roster and recompute all card pixel counts."""
import argparse
from collections import Counter
from itertools import chain
from pathlib import Path
import zlib

import cv2
import h5py
import numpy as np

from optical_paths import HERE, OLD_ROSTER, RUNTIME, bound, csv_rows, digest, dump, experiment, load, stage
from qualify import band, blurred_bank, check_window, linear, load_rgb
from card_inputs import CALIBRATION, DATA, FORMAL, PRIOR, cv_tables, dev_core, prediction_file, source_files
from metric_card import fields_for_scene


def qualify_again(far, focus, check):
    far_sigma, focus_sigma, check_sigma = (row['sigma'] for row in (far, focus, check))
    return (
        min(row['correlation'] for row in (far, focus, check)) >= .85
        and 1. <= far_sigma <= 5.5 and far['correlation'] - far['sharp_correlation'] >= .01
        and focus_sigma <= max(.9, .35*far_sigma)
        and check_sigma >= .8 and abs(check_sigma - far_sigma) <= max(.8, .35*far_sigma)
    )


def check_aperture(sharp, frozen, optical, qualification):
    old = {int(Path(item['path']).stem) for item in load(OLD_ROSTER)['files']}
    captured = {}
    for folder, role in [(sharp, 'original'), (optical, 'bokeh')]:
        members = load(folder / 'members.json')
        assert members['version'] == load(OLD_ROSTER)['version']
        captured[role] = set()
        for item in members['files']:
            cid = item['id']
            path = folder / item['file']
            data = path.read_bytes()
            assert f'{zlib.crc32(data):08x}' == item['crc32'] and len(data) == item['size']
            assert digest(path) == item['sha256']
            assert cid % 4 == 2 and cid not in old and cid not in captured[role]
            assert item['path'] == f'validation/{role}/{cid}.jpg'
            captured[role].add(cid)
    locked = load(frozen / 'annotations.json')
    assert set(map(int, locked['omitted'])) | captured['bokeh'] == captured['original']
    assert {row['id'] for row in locked['marked']} == captured['bokeh']
    assert load(frozen / 'run.json')['end'] < load(optical / 'run.json')['start']
    assert load(qualification / 'run.json')['start'] > load(optical / 'run.json')['end']
    cases = load(qualification / 'parameters.json')
    qualification_by_id = {row['id']: row for row in cases}
    assert len(cases) == len(locked['marked']) == len(qualification_by_id)
    failures = Counter()
    relaxed = []
    jointly_aligned = []
    accepted = []
    offsets = sorted(((x, y) for y in range(-3, 4) for x in range(-3, 4)),
                     key=lambda point: abs(point[0]) + abs(point[1]))
    for row in locked['marked']:
        result = qualification_by_id[row['id']]
        for key in ('id', 'subject', 'thin', 'shape', 'points', 'regions', 'sharp_sha256'):
            assert row[key] == result[key], key
        assert result['qualified'] == (not result['reasons'])
        assert result['qualified'] == qualify_again(result['far'], result['click'], result['check']), row['id']
        failures.update(result['reasons'])
        if result['qualified']:
            accepted.append(row)
        filename = f'{row["id"]}.jpg'
        input_photo = linear(load_rgb(sharp / filename, row['shape']))
        target_detail = band(linear(load_rgb(optical / filename, row['shape'])))
        bank = blurred_bank(input_photo)
        fits_at_offset = [[check_window(bank, target_detail, row['regions'][key], [offset])
                           for key in ('far', 'click', 'check')] for offset in offsets]
        shared = max(fits_at_offset, key=lambda patches: sum(fit['correlation'] for fit in patches))
        if qualify_again(*shared):
            jointly_aligned.append(row)
        independent = [max(patches, key=lambda fit: fit['correlation']) for patches in zip(*fits_at_offset)]
        if qualify_again(*independent):
            relaxed.append(row)
    return dict(sharp=len(captured['original']), optical=len(cases),
                thin=sum(row['thin'] for row in cases), qualified=[row['id'] for row in accepted],
                qualified_thin=[row['id'] for row in accepted if row['thin']],
                fails=dict(failures), common_3px_diagnostic=[row['id'] for row in jointly_aligned],
                common_3px_thin=[row['id'] for row in jointly_aligned if row['thin']],
                local_shift_only_diagnostic=[row['id'] for row in relaxed],
                local_shift_thin=[row['id'] for row in relaxed if row['thin']])


def camera_project(depth, point, op, config, xx, yy):
    u, v = point
    z = config['fixed_depths_m'][op] if op in config['fixed_depths_m'] else float(depth[v, u])
    if op == 'screen_at_click':
        area = (abs(xx-u) <= 40) & (abs(yy-v) <= 27)
        width = 81.
    else:
        camera = config['intrinsics']
        width_m, height_m = config['physical_size_m']
        center_x = (u-camera['cx']) * z / camera['fx']
        center_y = (v-camera['cy']) * z / camera['fy']
        plane_x = ((xx-camera['cx']) * z / camera['fx']) - center_x
        plane_y = ((yy-camera['cy']) * z / camera['fy']) - center_y
        area = (plane_x >= -width_m*.5) & (plane_x < width_m*.5) & (
                plane_y >= -height_m*.5) & (plane_y < height_m*.5)
        width = width_m / (z / camera['fx'])
    left, top, right, bottom = config['official_crop']
    area &= (xx >= left) & (xx < right) & (yy >= top) & (yy < bottom)
    closer = depth < z
    return z, width, area, closer, area & ~closer


def independent_card(depths, point, op, config, xx, yy):
    regions = [camera_project(d, point, op, config, xx, yy) for d in depths]
    ref_z, ref_width, area, front, visible = regions[-1]
    union = np.logical_or.reduce([part[2] for part in regions])
    valid_depth = dev_core.valid_gt(depths[-1])
    pixels = union & valid_depth & (abs(depths[-1].astype(np.float64)-ref_z) > config['reference_tie_m'])
    tie = union & valid_depth & ~pixels
    ref_pixels = pixels & area
    errors = [pixels & np.logical_xor(visible, part[-1]) for part in regions[:2]]
    correct = np.count_nonzero(errors[0] & ~errors[1])
    created = np.count_nonzero(errors[1] & ~errors[0])
    result = dict(reference_z_m=ref_z, reference_width_px=ref_width, candidate_pixels=union.sum(),
                  valid_pixels=pixels.sum(), tie_pixels=tie.sum(), missing_pixels=(union & ~valid_depth).sum(),
                  reference_area_pixels=ref_pixels.sum(), reference_visible=(ref_pixels & ~front).sum(),
                  reference_hidden=(ref_pixels & front).sum(),
                  ordinal_changed=(ref_pixels & np.logical_xor(regions[0][3], regions[1][3])).sum(),
                  corrected_visible_pixels=correct, newly_wrong_visible_pixels=created)
    for label, (z, width, placed, hidden, display), err in zip(
        ('raw', 'strict'), regions[:2], errors, strict=True
    ):
        result.update({
            f'{label}_z_m': z, f'{label}_width_px': width,
            f'{label}_width_error_percent': 100.*abs(width/ref_width - 1.),
            f'{label}_visible': (pixels & display).sum(),
            f'{label}_extent_wrong': (err & ~(area & placed)).sum(),
            f'{label}_overlap_wrong': (err & area & placed).sum(),
            f'{label}_silhouette_wrong': err.sum(),
            f'{label}_occ_wrong': (ref_pixels & np.logical_xor(hidden, front)).sum(),
            f'{label}_miss': (ref_pixels & front & ~hidden).sum(),
            f'{label}_over': (ref_pixels & ~front & hidden).sum(),
        })
    return result


def check_cards(frozen, card):
    roster = load(frozen / 'card_roster.json')
    config = load(frozen / 'configuration.json')
    rows = csv_rows(card / 'scores.csv')
    excluded = load(card / 'excluded.json')
    ids, groups, folds, models, _ = cv_tables()
    former = load(PRIOR)
    former_groups = {groups[cid] for cid in former['card_initial'] + former['card_expansion']}
    assert {row['scene'] for row in roster} == set(groups.values()) - former_groups
    active = {(int(row['id']), row['click'], row['operation']): row for row in rows}
    missing = {(row['id'], row['click'], row['operation']) for row in excluded}
    assert not active.keys() & missing and len(active) == len(rows) and len(missing) == len(excluded)
    known = load(dev_core.OUT / 'input_manifest.json')['prediction_sha256']
    yy, xx = np.ogrid[:480, :640]
    with h5py.File(DATA, 'r') as archive:
        for row in roster:
            cid = row['id']
            assert cid in ids and row['scene'] == groups[cid] and row['fold'] == folds[cid]
            assert digest(prediction_file(cid)) == known[str(cid)]
            _, raw, corrected, truth = fields_for_scene(archive, cid, models[str(row['fold'])]['risk_strict'])
            for click, point in row['clicks'].items():
                for op in config['operations']:
                    key = (cid, click, op)
                    marked = op in config['fixed_depths_m'] or dev_core.valid_gt(truth[point[1], point[0]])
                    if not marked:
                        assert key in missing
                        continue
                    expected = independent_card((raw, corrected, truth), point, op, config, xx, yy)
                    recorded = active[key]
                    for field, value in expected.items():
                        assert abs(float(recorded[field]) - value) < 1.e-9, (key, field, value, recorded[field])
    assert len(rows) + len(excluded) == len(roster) * 3 * len(config['operations'])
    summary = load(card / 'summary.json')
    for op, record in summary['results'].items():
        selected = [row for row in rows if row['operation'] == op]
        assert record['kept'] == len(selected)
        assert record['changed_order'] == sum(int(row['ordinal_changed']) for row in selected)
        assert record['reference_occlusion_pixels'] == sum(int(row['reference_area_pixels']) for row in selected)
        for measure, denominator, numerator in [
            ('silhouette', 'valid_pixels', 'silhouette_wrong'),
            ('same_footprint_occlusion', 'reference_area_pixels', 'occ_wrong'),
        ]:
            for label in ('raw', 'strict'):
                means = {}
                for row in selected:
                    den = int(row[denominator])
                    if den:
                        means.setdefault(row['scene'], []).append(100.*int(row[f'{label}_{numerator}'])/den)
                avg = np.mean([np.mean(v) for v in means.values()])
                assert abs(avg-record[measure][label]) < 1.e-12, (op, measure, label)
    assert summary['results']['screen_at_click']['changed_order'] == 0
    assert summary['results']['physical_at_click']['changed_order'] == 0
    return dict(rows=len(rows), excluded=len(excluded), new_scene_labels=len(roster))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    for name, default in [('sharp', 1), ('lock', 1), ('reference', 1), ('qualify', 1), ('cards-lock', 2), ('card', 1)]:
        parser.add_argument(f'--{name}-attempt', type=int, default=default)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    stages = [stage(name, getattr(args, f'{name.replace("-", "_")}_attempt'))
              for name in ('sharp', 'lock', 'reference', 'qualify', 'cards-lock', 'card')]
    sharp, frozen, optical, qualification, card_frozen, card = stages
    assert load(card_frozen / 'run.json')['end'] < load(card / 'run.json')['start']
    formal = load(FORMAL / 'QA.json')
    assert formal['status'] == 'passed' and formal['sample_count'] == 654
    assert formal['plan_sha256'] == digest(FORMAL / 'FROZEN_PLAN.json')
    assert formal['result_sha256'] == digest(FORMAL / 'RESULTS.json')
    inputs = [*chain.from_iterable(bound(folder) for folder in stages), DATA, FORMAL / 'QA.json',
              FORMAL / 'FROZEN_PLAN.json', FORMAL / 'RESULTS.json', CALIBRATION/'source.json',
              RUNTIME/'application_continued_002.json']
    folder = stage('audit', args.attempt)
    config = dict(official_receipt_checked=654, registration_diagnostic=dict(
        max_integer_shift_px=3, shared_shift='maximize sum of patch correlations',
        independent_shift='maximize each patch correlation separately', same_qualification_criteria=True))
    with experiment(folder, [Path(__file__), HERE/'CARD_PROTOCOL.md', HERE/'metric_card.py',
                             HERE/'qualify.py', *source_files()], inputs, config):
        result = dict(aperture=check_aperture(sharp, frozen, optical, qualification),
                      cards=check_cards(card_frozen, card), official_receipt_images=formal['sample_count'])
        dump(folder / 'verification.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
