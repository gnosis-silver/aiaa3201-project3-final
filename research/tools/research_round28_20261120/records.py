"""Round paths and source-bound experiment receipts."""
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


OUT = PROJECT / 'outputs/part3/round28-20261120'
FORMAL = PROJECT / 'outputs/part2/part2a_nyu/test-frozen-20261114-001'
R20 = OUT.with_name('round20-20261120')


def stage_folder(name, attempt):
    if attempt <= 0:
        raise ValueError('Attempt must be positive')
    return OUT / f'{name}-{attempt:03}'


@contextmanager
def running(folder, sources, inputs, config):
    folder.mkdir(parents=True, exist_ok=False)
    sources = sorted({HERE / 'PROTOCOL.md', Path(__file__), TOOLS / 'research_round26_20261120/common.py', *sources})
    receipt = folder / 'run.json'
    record = dict(status='running', start=datetime.now(timezone.utc).isoformat(), command=sys.argv)
    dump(receipt, record)
    try:
        for path in sources:
            target = folder / 'source_snapshot' / path.relative_to(PROJECT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
        dump(folder / 'configuration.json', config)
        record.update(source_sha256=hashes(sources), input_sha256=hashes(sorted(set(inputs))))
        dump(receipt, record)
        yield
        verify_hashes(record['source_sha256'])
        verify_hashes(record['input_sha256'])
        outputs = [file for file in folder.iterdir() if file.is_file() and file != receipt]
        record.update(output_sha256=hashes(sorted(outputs)), status='completed')
    except BaseException:
        record.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        record['end'] = datetime.now(timezone.utc).isoformat()
        dump(receipt, record)


def checked(folder):
    record = load(folder / 'run.json')
    assert record['status'] == 'completed', folder
    for field in ('input_sha256', 'output_sha256'):
        verify_hashes(record[field])
    for file, sha in record['source_sha256'].items():
        assert digest(folder / 'source_snapshot' / file) == sha
    return record


def bound(folder):
    return [folder / 'run.json', *(PROJECT / path for path in checked(folder)['output_sha256'])]
