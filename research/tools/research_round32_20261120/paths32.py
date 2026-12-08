"""Read the preceding round's hash-bound research data."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
PRIOR_TOOLS = TOOLS / 'research_round31_20261120'
sys.path.append(str(PRIOR_TOOLS))

from paths31 import CAMERA, FORMAL, GEOMETRY_DEPTH, OUT as PREVIOUS, PROJECT
from paths31 import calibration, checked, csv_rows, decode_pfm, digest, dump, hashes, load
from paths31 import relative, running, scene_files, stereo_inputs, verify_hashes, write_csv

OUT = PREVIOUS.with_name('round32-20261120')
PREVIOUS_QA = PREVIOUS / 'DELIVERY_QA-001.json'
SELECTION = PREVIOUS / 'selection-001'
MEASURE = PREVIOUS / 'measure-001'
AMBIGUITY = PREVIOUS / 'ambiguity-001'


def stage(name, attempt):
    if attempt <= 0:
        raise ValueError('Attempt must be positive')
    return OUT / f'{name}-{attempt:03}'


def bound(folder, patterns=None, previous=False):
    stamp = folder / 'run.json'
    if previous:
        qa = load(PREVIOUS_QA)
        assert qa['status'] == 'passed' and qa['sha256'][relative(stamp)] == digest(stamp)
    record = checked(folder)
    keys = record['output_sha256']
    if patterns is None:
        selected = [PROJECT / key for key in keys]
    else:
        selected = [path for pattern in patterns for path in sorted(folder.glob(pattern))]
        assert selected and all(relative(file) in keys for file in selected)
    return [stamp, *selected, *([PREVIOUS_QA] if previous else [])]


def experiment(folder, sources, inputs, config):
    return running(folder, [HERE / 'PROTOCOL.md', Path(__file__), *sources], inputs, config)
