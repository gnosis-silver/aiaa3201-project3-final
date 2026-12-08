"""Project paths and existing frozen-run receipts for the click-focus evaluation."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
PROJECT = TOOLS.parent
sys.path.insert(0, str(TOOLS))
sys.path.append(str(TOOLS / 'research_round24_20261120'))

from research_round28_20261120.records import bound, checked, running
from research_round26_20261120.common import csv_rows, digest, dump, load, verify_hashes, write_csv
from assets import DATA, EBB, RemoteZip

OUT = PROJECT / 'outputs/part3/round34-20261120'
INDEX = DATA / 'ebb_index.json'
OLD_ROSTER = DATA / 'ebb_subset.json'
RUNTIME = PROJECT / 'outputs/part3/continuation-20261112/application-delivery-001/runtime'


def stage(name, attempt):
    if attempt < 1:
        raise ValueError('Attempt must be a positive integer')
    return OUT / f'{name}-{attempt:03}'


def experiment(folder, sources, inputs, config):
    return running(folder, [HERE / 'PROTOCOL.md', Path(__file__), *sources], inputs, config)


def relative(path):
    return path.relative_to(PROJECT).as_posix()
