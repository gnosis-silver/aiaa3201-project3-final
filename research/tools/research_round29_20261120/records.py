"""Stage receipts, using the project geometry experiment's conventions."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import shutil
import sys
import traceback

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.insert(0, str(TOOLS))
sys.path.append(str(TOOLS / 'research_round28_20261120'))

from research_round26_20261120.common import PROJECT, csv_rows, digest, dump, hashes, load, verify_hashes, write_csv
from research_round28_20261120.records import bound, checked

OUT = PROJECT / 'outputs/part3/round29-20261120'
R20, R28 = (OUT.with_name(f'round{round_number}-20261120') for round_number in (20, 28))
FORMAL = PROJECT / 'outputs/part2/part2a_nyu/test-frozen-20261114-001'
CAMERA_MATH = TOOLS / 'research_round28_20261120/camera_math.py'


def stage_folder(stage, attempt):
    if attempt <= 0:
        raise ValueError('Attempt must be positive')
    return OUT / f'{stage}-{attempt:03}'


@contextmanager
def running(folder, sources, inputs, config):
    folder.mkdir(parents=True, exist_ok=False)
    receipt = folder / 'run.json'
    record = dict(status='running', start=datetime.now(timezone.utc).isoformat(), command=sys.argv)
    dump(receipt, record)
    try:
        files = sorted({HERE / 'PROTOCOL.md', Path(__file__), TOOLS / 'research_round28_20261120/records.py',
                        TOOLS / 'research_round26_20261120/common.py', *sources})
        for file in files:
            destination = folder / 'source_snapshot' / file.relative_to(PROJECT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, destination)
        dump(folder / 'configuration.json', config)
        record.update(source_sha256=hashes(files), input_sha256=hashes(sorted(set(inputs))))
        dump(receipt, record)
        yield
        verify_hashes(record['source_sha256'])
        verify_hashes(record['input_sha256'])
        record.update(status='completed', output_sha256=hashes(sorted(p for p in folder.iterdir()
                                                                       if p.is_file() and p != receipt)))
    except BaseException:
        record.update(status='failed', traceback=traceback.format_exc())
        raise
    finally:
        record['end'] = datetime.now(timezone.utc).isoformat()
        dump(receipt, record)
