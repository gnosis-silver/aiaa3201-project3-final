"""Bind this experiment to the audited synthetic and Middlebury inputs."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path.insert(0, str(TOOLS))
sys.path.append(str(TOOLS / 'research_round17_20261119'))

from research_round30_20261120.workspace import CAMERA, FORMAL, GEOMETRY, GEOMETRY_DEPTH, PROJECT
from research_round30_20261120.workspace import checked, csv_rows, digest, dump, hashes, load, parent_inputs
from research_round30_20261120.workspace import running, verify_hashes, write_csv
from research_round17_20261119.correspondences import ASSETS, SCENES, calibration, decode_pfm, read_rgb, scene_files

OUT = PROJECT / 'outputs/part3/round31-20261120'
STEREO = OUT.with_name('round17-20261119')
FROZEN = STEREO / 'freeze-001'
INFERRED = STEREO / 'infer-001'
STEREO_QA = STEREO / 'DELIVERY_QA.json'


def relative(file):
    return file.relative_to(PROJECT).as_posix()


def stage(name, attempt):
    if attempt <= 0:
        raise ValueError('Attempt must be positive')
    return OUT / f'{name}-{attempt:03}'


def stereo_inputs(*, references=False, predictions=False):
    qa = load(STEREO_QA)
    assert qa['status'] == 'passed' and qa['scenes'] == list(SCENES)
    evidence = qa['receipt_and_output_sha256']
    freeze_run = FROZEN / 'run.json'
    files = [FROZEN / 'points.csv', FROZEN / 'pairs.csv', freeze_run]
    if predictions:
        files += [INFERRED / 'run.json', *(INFERRED / 'depth' / f'{scene}-0.npy' for scene in SCENES)]
    verify_hashes({relative(p): evidence[relative(p)] for p in files})
    names = ('im0.png', 'calib.txt', 'disp0.pfm', 'disp1.pfm') if references else ('im0.png',)
    assets = [scene_files(scene)[name] for scene in SCENES for name in names]
    assets_ledger = load(freeze_run)['input_sha256']
    verify_hashes({relative(p): assets_ledger[relative(p)] for p in assets})
    return [*files, *assets, STEREO_QA]


def bound_run(folder):
    return [folder / 'run.json', *(PROJECT / name for name in checked(folder)['output_sha256'])]


def experiment(folder, sources, inputs, config):
    return running(folder, [HERE / 'PROTOCOL.md', Path(__file__), *sources], inputs, config)
