"""Bind the sharp-photo-only review and coordinates before fetching targets."""
import argparse
from pathlib import Path

from optical_paths import HERE, bound, csv_rows, dump, experiment, load, stage

HEIGHT = 384
RADII = dict(click=10, edge=26, far=14, check=14)
OMITTED = {
    6: 'Smooth post with little in-focus texture for the check',
    34: 'Interleaved leaves without two clear background windows',
    78: 'Distant surface and focal subject not jointly clear',
    90: 'Dominant sign and doorway lack clear stand-off geometry',
    98: 'Dark mostly smooth background',
    110: 'Most of the background is flat sky',
    154: 'Interleaved leaves without two clear background windows',
}


def rectangle(point, radius):
    x, y = point
    return [x-radius, y-radius, x+radius+1, y+radius+1]


def disjoint(first, second):
    a, b, c, d = first
    e, f, g, h = second
    return c <= e or g <= a or d <= f or h <= b


def build(row, image_meta):
    width = round(HEIGHT * image_meta['width'] / image_meta['height'])
    zones = {}
    points = {}
    for name, rad in RADII.items():
        x = round(float(row[f'{name}_x']) * (width-1) / 100)
        y = round(float(row[f'{name}_y']) * (HEIGHT-1) / 100)
        zone = rectangle((x, y), rad)
        assert zone[0] >= 4 and zone[1] >= 4 and zone[2] <= width-4 and zone[3] <= HEIGHT-4, (row['id'], name)
        zones[name] = zone
        points[name] = [x, y]
    for first, second in [('far', 'check'), ('far', 'edge'), ('far', 'click'), ('check', 'edge'), ('check', 'click')]:
        assert disjoint(zones[first], zones[second]), (row['id'], first, second)
    return dict(id=int(row['id']), subject=row['subject'], thin=bool(int(row['thin'])),
                shape=[HEIGHT, width], points=points, regions=zones, sharp_sha256=image_meta['sha256'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--sharp-attempt', type=int, default=1)
    args = parser.parse_args()
    sharp = stage('sharp', args.sharp_attempt)
    inputs = bound(sharp)
    images = {row['id']: row for row in load(sharp / 'members.json')['files']}
    annotations = HERE / 'sharp_annotations.csv'
    marked = [build(row, images[int(row['id'])]) for row in csv_rows(annotations)]
    ids = [row['id'] for row in marked]
    assert len(ids) == len(set(ids)) and not set(ids) & OMITTED.keys()
    assert set(ids) | OMITTED.keys() == images.keys()
    assert not list(sharp.parent.glob('reference-*/members.json')), 'Freeze the review before collecting references'
    folder = stage('lock', args.attempt)
    with experiment(folder, [Path(__file__)], [annotations, *inputs],
                    dict(sharp_attempt=args.sharp_attempt, candidate_ids=sorted(images), patch_radii=RADII)):
        dump(folder / 'annotations.json', dict(marked=marked, omitted=OMITTED))
    print(f'{len(marked)} marked, including {sum(row["thin"] for row in marked)} with thin structures')


if __name__ == '__main__':
    main()
