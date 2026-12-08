"""Paths, frozen input receipts and array scores for round 26."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
PROJECT = TOOLS.parent
OUT = PROJECT / 'outputs/part3/round26-20261120'
R24 = OUT.with_name('round24-20261120')
R25 = OUT.with_name('round25-20261120')
DATA = PROJECT / 'sources/datasets/real-defocus-20261120'
for directory in (TOOLS, TOOLS / 'research_round24_20261120', TOOLS / 'research_round25_20261120'):
    if str(directory) not in sys.path:
        sys.path.append(str(directory))


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def csv_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def hashes(paths):
    return {p.relative_to(PROJECT).as_posix(): digest(p) for p in paths}


def verify_hashes(receipts):
    for name, expected in receipts.items():
        assert digest(PROJECT / name) == expected, name


def freeze(folder, sources, inputs, configuration):
    folder.mkdir(parents=True, exist_ok=False)
    dump(folder / 'roster.json', configuration)
    source_paths = [HERE / 'PROTOCOL.md', Path(__file__), *sources]
    for path in source_paths:
        destination = folder / 'source_snapshot' / path.relative_to(PROJECT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    record = dict(status='frozen', source_sha256=hashes(source_paths),
                  input_sha256=hashes([*inputs, folder / 'roster.json']))
    dump(folder / 'run.json', record)


def start(folder):
    path = folder / 'run.json'
    record = load(path)
    assert record['status'] == 'frozen', path
    verify_hashes(record['source_sha256'])
    verify_hashes(record['input_sha256'])
    record.update(status='running', command=sys.argv)
    dump(path, record)
    return record


def finish(folder, record):
    record.update(status='completed', output_sha256=hashes(sorted(p for p in folder.iterdir()
                                            if p.is_file() and p.name != 'run.json')))
    dump(folder / 'run.json', record)


def mae(i, ref):
    return np.abs(i - ref).mean(axis=2)


def average(x, selection):
    return float(x[selection].mean(dtype=np.float64)) if selection.any() else None


def largest(values, pool, count):
    indices = np.flatnonzero(pool)
    assert 0 <= count <= len(indices)
    order = indices[np.argsort(-values.ravel()[indices], kind='stable')[:count]]
    mask = np.zeros(values.shape, dtype=bool)
    mask.ravel()[order] = True
    return mask
