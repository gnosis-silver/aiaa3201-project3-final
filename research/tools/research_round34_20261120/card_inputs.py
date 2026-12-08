"""Reuse the frozen development split, click policy and RGB camera calibration."""
from pathlib import Path
import re
import sys

from optical_paths import PROJECT, TOOLS, digest, load

PRIOR = PROJECT / 'outputs/part3/research-20261118/prepare-002/samples.json'
CALIBRATION = PROJECT / 'sources/web-evidence/2026-11-20-nyuv2-rgb-camera'
CAMERA = CALIBRATION / 'camera_params.m'
FORMAL = PROJECT / 'outputs/part2/part2a_nyu/test-frozen-20261114-001'
RESEARCH = TOOLS / 'research_20261118'
sys.path.insert(0, str(RESEARCH))

from nyu_experiments import card_box, clicks_from_rgb
from protocol import DATA, DEVELOPMENT, OLD, OLD_INPUTS, calibration, cv_tables, dev_core, scene_sample

PHYSICAL_SIZE = (.24, .16)
FIXED_DISTANCES = {'fixed_2m': 2., 'fixed_1p5m': 1.5, 'fixed_3m': 3.}
OPERATIONS = ('physical_at_click', 'fixed_2m', 'screen_at_click', 'fixed_1p5m', 'fixed_3m')
CROP = (41, 45, 601, 471)
REFERENCE_TIE = .03


def intrinsics():
    assert digest(CAMERA) == load(CALIBRATION / 'source.json')['member_sha256']
    settings = CAMERA.read_text(encoding='utf-8')
    fields = {}
    for name in ('fx', 'fy', 'cx', 'cy'):
        match = re.search(rf'^{name}_rgb\s*=\s*([.\deE+-]+)\s*;', settings, flags=re.M)
        assert match is not None, name
        fields[name] = float(match[1])
    assert fields['fx'] > 0 and fields['fy'] > 0
    return fields


def development_paths():
    return [PRIOR, OLD_INPUTS, dev_core.legacy.SPLITS, OLD / 'calibration-risk-003/outer_models.json',
            OLD / 'calibration-risk-003/risk_strict.csv', DEVELOPMENT / 'per_image_metrics.csv',
            CAMERA, CALIBRATION / 'source.json']


def prediction_file(cid):
    return DEVELOPMENT / 'raw_predictions' / f'{cid:04}.npy'


def source_files():
    return [Path(__file__), RESEARCH / 'nyu_experiments.py', RESEARCH / 'protocol.py',
            Path(calibration.__file__), Path(dev_core.__file__), Path(dev_core.legacy.__file__),
            TOOLS / 'part3_development/depth_curve.py']
