"""Stage receipts and the cached Round 17 scene roster."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import traceback

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.insert(0, str(TOOLS))

from research_round26_20261120.common import PROJECT, csv_rows, digest, dump, hashes, load, verify_hashes, write_csv

OUT = PROJECT / 'outputs/part3/round27-20261120'
R17 = OUT.with_name('round17-20261119')
ASSETS = PROJECT / 'sources/datasets/middlebury-mobile-2021'
SCENES = ('artroom1', 'bandsaw1', 'chess1', 'curule1', 'ladder1', 'octogons1',
          'pendulum1', 'podium1', 'skates1', 'skiboots1', 'traproom1')


def stage_folder(stage, attempt):
    if attempt <= 0:
        raise ValueError('Attempt must be positive')
    return OUT / f'{stage}-{attempt:03}'


def check_completed(folder):
    record = load(folder / 'run.json')
    assert record['status'] == 'completed', folder
    verify_hashes(record['input_sha256'])
    verify_hashes(record['output_sha256'])
    for name, expected in record['source_sha256'].items():
        assert digest(folder / 'source_snapshot' / name) == expected, name
    return record


@contextmanager
def running(folder, sources, inputs, config):
    folder.mkdir(parents=True, exist_ok=False)
    source_paths = sorted({HERE / 'PROTOCOL.md', Path(__file__), TOOLS / 'research_round26_20261120/common.py',
                           *sources})
    for path in source_paths:
        target = folder / 'source_snapshot' / path.relative_to(PROJECT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    dump(folder / 'configuration.json', config)
    path = folder / 'run.json'
    record = dict(status='running', started=datetime.now(timezone.utc).isoformat(), command=sys.argv,
                  source_sha256=hashes(source_paths), input_sha256=hashes(sorted(set(inputs))))
    dump(path, record)
    try:
        yield
        verify_hashes(record['input_sha256'])
        verify_hashes(record['source_sha256'])
        outputs = [p for p in folder.iterdir() if p.is_file() and p != path]
        record.update(status='completed', output_sha256=hashes(sorted(outputs)))
    except BaseException:
        record.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        record.update(ended=datetime.now(timezone.utc).isoformat())
        dump(path, record)
