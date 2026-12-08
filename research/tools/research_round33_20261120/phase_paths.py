"""Project-local paths and the same numbered evidence records as earlier rounds."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.append(str(TOOLS / 'research_round31_20261120'))

from paths31 import FORMAL, PROJECT, SCENES, calibration, decode_pfm, read_rgb, scene_files, stereo_inputs
from paths31 import bound_run, csv_rows, digest, dump, hashes, load, relative, running, write_csv

OUT = PROJECT / 'outputs/part3/round33-20261120'
REPOSITORY = PROJECT / 'sources/repositories/unidepth'
CHECKPOINT = PROJECT / 'sources/checkpoints/unidepth-v2-vits14'
MANIFEST = PROJECT / 'outputs/part2/manifests/part2a_run_manifest.json'


def stage(name, attempt):
    if attempt < 1:
        raise ValueError('Attempt must be positive')
    return OUT / f'{name}-{attempt:03}'


def experiment(folder, sources, inputs, config):
    return running(folder, [HERE/'PROTOCOL.md', Path(__file__), *sources], inputs, config)
