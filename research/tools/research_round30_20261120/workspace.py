"""Read the audited Round 29 artifacts and use the existing run receipts."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.insert(0, str(TOOLS))
sys.path.append(str(TOOLS / 'research_round29_20261120'))

from research_round29_20261120.records import FORMAL, OUT as PREVIOUS, PROJECT
from research_round29_20261120.records import checked, csv_rows, digest, dump, hashes, load, running, verify_hashes, write_csv

OUT = PREVIOUS.with_name('round30-20261120')
PREVIOUS_QA = PREVIOUS / 'DELIVERY_QA-001.json'
GEOMETRY = PREVIOUS / 'geometry-001'
CAPTURE = PREVIOUS / 'capture-001'
GEOMETRY_DEPTH = PREVIOUS / 'geometry-depth-001'
CAPTURE_DEPTH = PREVIOUS / 'capture-depth-001'
CAMERA = TOOLS / 'research_round28_20261120/camera_math.py'
TRIANGLE = TOOLS / 'research_round29_20261120/triangulate.py'
EVAL = TOOLS / 'research_round29_20261120/evaluate.py'
REFERENCE = TOOLS / 'research_round28_20261120/capture.py'


def stage_folder(name, attempt):
    if attempt <= 0:
        raise ValueError('Attempt must be positive')
    return OUT / f'{name}-{attempt:03}'


def parent_inputs(groups):
    qa = load(PREVIOUS_QA)
    assert qa['status'] == 'passed'
    files = [PREVIOUS_QA]
    for folder, patterns in groups:
        receipt = folder / 'run.json'
        assert digest(receipt) == qa['sha256'][receipt.relative_to(PROJECT).as_posix()]
        record = load(receipt)
        assert record['status'] == 'completed'
        selected = []
        for pattern in patterns:
            matches = sorted(folder.glob(pattern))
            assert matches, (folder, pattern)
            selected.extend(matches)
        verify_hashes({p.relative_to(PROJECT).as_posix(): record['output_sha256'][p.relative_to(PROJECT).as_posix()]
                       for p in selected})
        files.extend([receipt, *selected])
    return files


def experiment(folder, sources, inputs, config):
    return running(folder, [HERE / 'PROTOCOL.md', Path(__file__), *sources], inputs, config)
