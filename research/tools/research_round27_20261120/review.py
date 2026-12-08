"""Bind the single-reviewer RGB appearance labels before opening any references."""
import argparse
from collections import Counter
from pathlib import Path

from records import HERE, check_completed, csv_rows, dump, running, stage_folder, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rgb-attempt', type=int, default=1)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    rgb = stage_folder('rgb', args.rgb_attempt)
    check_completed(rgb)
    notes = HERE / 'rgb_review.csv'
    files = (rgb / 'run.json', rgb / 'review_roster.csv', *sorted(rgb.glob('review-*.png')), notes)
    roster = csv_rows(rgb / 'review_roster.csv')
    annotations = {row['id']: row for row in csv_rows(notes)}
    assert len(roster) == len(annotations) and {item['id'] for item in roster} == annotations.keys()
    shapes = {'clear', 'uncertain', 'no'}
    appearance = {'possible_occlusion', 'possible_texture', 'ambiguous', 'image_border'}
    for row in annotations.values():
        assert row['shape'] in shapes and row['appearance'] in appearance and row['note']
    folder = stage_folder('review', args.attempt)
    with running(folder, (Path(__file__),), files, dict(rgb=rgb.name, reviewer='single assistant RGB review')):
        write_csv(folder / 'appearance.csv', [annotations[item['id']] for item in roster])
        dump(folder / 'summary.json', dict(n=len(annotations),
             shape=dict(Counter(row['shape'] for row in annotations.values())),
             appearance=dict(Counter(row['appearance'] for row in annotations.values()))))


if __name__ == '__main__':
    main()
