"""Fix new scenes and RGB-only click points for the card comparison."""
import argparse
from pathlib import Path

import cv2
import h5py
import numpy as np

from optical_paths import HERE, bound, digest, dump, experiment, load, stage
from card_inputs import (
    CROP, DATA, FIXED_DISTANCES, OPERATIONS, PHYSICAL_SIZE, PRIOR, REFERENCE_TIE, clicks_from_rgb,
    cv_tables, development_paths, dev_core, intrinsics, scene_sample, source_files,
)

MAT_SHA256 = '2d724b0c0ab358aa1ce5df855e5bd14a2279ab7202efe22f32a30d612dcb86aa'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--qualify-attempt', type=int, default=1)
    args = parser.parse_args()
    optical = stage('qualify', args.qualify_attempt)
    qualified = [item for item in load(optical / 'parameters.json') if item['qualified']]
    assert digest(DATA) == MAT_SHA256
    ids, groups, folds, _, _ = cv_tables()
    prior = load(PRIOR)
    excluded = prior['card_initial'] + prior['card_expansion']
    available = set(groups.values()) - {groups[cid] for cid in excluded}
    roster = scene_sample(ids, groups, folds, len(available), excluded)
    dev_core.legacy.assert_development(roster)
    assert set(groups[cid] for cid in roster) == available
    cfg = dict(intrinsics=intrinsics(), physical_size_m=PHYSICAL_SIZE, operations=OPERATIONS,
               fixed_depths_m=FIXED_DISTANCES, official_crop=CROP, reference_tie_m=REFERENCE_TIE,
               eligible_aperture_cases=len(qualified), eligible_thin_cases=sum(item['thin'] for item in qualified),
               prior_card_images=len(excluded), dataset_sha256=MAT_SHA256)
    dest = stage('cards-lock', args.attempt)
    inputs = [DATA, *bound(optical), *development_paths()]
    with experiment(dest, [Path(__file__), HERE / 'CARD_PROTOCOL.md', *source_files()], inputs, cfg):
        rows = []
        with h5py.File(DATA, 'r') as handle:
            for cid in sorted(roster):
                rgb = np.ascontiguousarray(handle['images'][cid].transpose(2, 1, 0))
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                rows.append(dict(id=cid, scene=groups[cid], fold=folds[cid], clicks=clicks_from_rgb(bgr)))
        dump(dest / 'card_roster.json', rows)
    print(f'{len(rows)} new development scene labels, {sum(len(r["clicks"]) for r in rows)} fixed clicks.', flush=True)


if __name__ == '__main__':
    main()
