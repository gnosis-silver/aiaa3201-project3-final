"""Frozen, resumable NYUv2 evaluation; existing research implementations stay unchanged."""
from __future__ import annotations

import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_key, '2')
import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'tools/part2'), str(ROOT / 'tools/part3_continuation'), str(ROOT / 'tools/part3_development')]
from evaluate_nyu import evaluate_image, resize_prediction, summarize
from calibration_models import apply, features
from depth_curve import apply_map

DEFAULT_OUT = ROOT / 'outputs/part2/part2a_nyu/test-frozen-20261114-001'
DATA = ROOT / 'sources/datasets/nyuv2/nyu_depth_v2_labeled.mat'
SPLITS = ROOT / 'sources/datasets/nyuv2/splits.mat'
REPO = ROOT / 'sources/repositories/unidepth'
CHECKPOINT = ROOT / 'sources/checkpoints/unidepth-v2-vits14'
BASE_MODEL_DIR = ROOT / 'outputs/part3/continuation-20261112/models'
SPECS = [
    ('curve004', 'base_curve_control', ROOT / 'outputs/part3/development-20261111/models/depth_recommended.json', 'curve'),
    ('joint_common', 'matched_common_control', BASE_MODEL_DIR / 'calibration-final-003_joint_common.json', 'conditioned'),
    ('joint_adaptive', 'without_shrink_ablation', BASE_MODEL_DIR / 'calibration-final-003_joint_adaptive.json', 'conditioned'),
    ('strict003', 'prespecified_primary', BASE_MODEL_DIR / 'calibration-risk-003_risk_strict.json', 'conditioned'),
]
CODE = [Path(__file__), ROOT / 'tools/part2/evaluate_nyu.py', ROOT / 'tools/part3_continuation/calibration_models.py', ROOT / 'tools/part3_development/depth_curve.py']
PROVENANCE = [ROOT / 'outputs/part3/continuation-20261112/CURRENT_METHODS.json',
              ROOT / 'outputs/part3/continuation-20261112/calibration-deployment-003/DEPLOYMENT_BINDING.json',
              ROOT / 'notes/closure-audit-20261114/EVALUATION_DECISION.md',
              ROOT / 'notes/closure-audit-20261114/PREFLIGHT.json']
PROTOCOL = dict(shape=[480, 640], resize='OpenCV INTER_LINEAR', crop_rows=[45, 471], crop_cols=[41, 601],
                gt_inclusive_m=[.001, 10.], prediction_clip_m=[.001, 10.], aggregation='equal mean of all 654 per-image metrics',
                metrics=['AbsRel', 'RMSE', 'delta1'], scale_alignment=False, exclude_bad_samples=False)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def save_array(path, array):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as stream:
        np.save(stream, array, allow_pickle=False)
    os.replace(tmp, path)


@contextmanager
def process_lock(out):
    import msvcrt
    out.parent.mkdir(parents=True, exist_ok=True)
    with (out.parent / ('.' + out.name + '.process.lock')).open('a+b') as stream:
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def receipt(path):
    Path(str(path) + '.sha256').write_text(sha(path) + '\n', encoding='ascii')


def verify_receipt(path):
    if sha(path) != Path(str(path) + '.sha256').read_text(encoding='ascii').strip():
        raise ValueError('checkpoint receipt mismatch: ' + str(path))


def get_ids():
    split = loadmat(SPLITS)
    train = np.asarray(split['trainNdxs']).ravel().astype(int) - 1
    test = np.asarray(split['testNdxs']).ravel().astype(int) - 1
    if len(train) != 795 or len(set(train)) != 795 or len(test) != 654 or len(set(test)) != 654 or set(train) & set(test) or sorted(np.r_[train, test].tolist()) != list(range(1449)):
        raise ValueError('official split membership invalid')
    return train.tolist(), test.tolist()


def runtime():
    import torch
    import scipy
    import cv2
    return dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0), numpy=np.__version__, scipy=scipy.__version__, h5py=h5py.__version__, opencv=cv2.__version__)


def verify_binding(out):
    plan_path = out / 'FROZEN_PLAN.json'
    expected = (out / 'FROZEN_PLAN.sha256').read_text(encoding='ascii').strip()
    if sha(plan_path) != expected:
        raise ValueError('frozen plan checksum mismatch')
    plan = read(plan_path)
    for rel, expected_hash in plan['code_sha256'].items():
        if sha(ROOT / rel) != expected_hash:
            raise ValueError('code changed after freeze: ' + rel)
    for entry in plan['methods']:
        if entry.get('artifact') and sha(out / entry['artifact']) != entry['sha256']:
            raise ValueError('model artifact changed after freeze')
    for rel, expected_hash in plan['provenance_sha256'].items():
        if sha(ROOT / rel) != expected_hash:
            raise ValueError('deployment provenance drift: ' + rel)
    for key in plan['inputs']:
        entry = plan['inputs'][key]
        if sha(ROOT / entry['path']) != entry['sha256']:
            raise ValueError('input drift: ' + key)
    if get_ids()[1] != plan['sample_ids'] or plan['protocol'] != PROTOCOL:
        raise ValueError('split/protocol drift')
    if subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip() != plan['repository_commit'] or subprocess.check_output(['git', '-C', str(REPO), 'status', '--porcelain'], text=True).strip():
        raise ValueError('frozen UniDepth repository changed')
    if runtime() != plan['runtime']:
        raise ValueError('frozen runtime changed')
    return plan, expected


def freeze(out):
    import torch
    if out.exists():
        raise FileExistsError('a frozen evaluation directory must be new')
    train, test = get_ids()
    manifest = read(ROOT / 'outputs/part2/manifests/part2a_run_manifest.json')
    if sha(DATA) != manifest['dataset_sha256'] or sha(SPLITS) != read(ROOT / 'outputs/part2/part2a_nyu/indices/preparation.json')['splits_sha256']:
        raise ValueError('dataset provenance mismatch')
    repo_commit = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
    if repo_commit != manifest['repository_commit'] or subprocess.check_output(['git', '-C', str(REPO), 'status', '--porcelain'], text=True).strip():
        raise ValueError('pinned UniDepth repository changed')
    weights = list(CHECKPOINT.rglob('*.safetensors'))
    if len(weights) != 1 or sha(weights[0]) != manifest['checkpoint_sha256']:
        raise ValueError('checkpoint provenance mismatch')
    methods = [dict(id='baseline', role='fixed_zero_shot_reference', kind='identity', artifact=None)]
    for name, role, path, kind in SPECS:
        cfg = read(path)
        fit_ids = cfg.get('fit_ids')
        if fit_ids is not None and set(fit_ids) != set(train):
            raise ValueError('deployment artifact has wrong training IDs')
        methods.append(dict(id=name, role=role, kind=kind, source=path.relative_to(ROOT).as_posix(), artifact='artifacts/' + name + '.json', sha256=sha(path)))
    plan = dict(schema=2, frozen_at_utc=now(), authorization='User 2026-11-14 requests substantive closure including mandatory test; no teammate approval is invented.',
                scope='Part2A formal baseline plus prespecified current Part3 comparison; other research directions remain open',
                primary_method='strict003', select_primary_using_test=False, sample_ids=test, methods=methods,
                protocol=PROTOCOL, diagnostic_bands_gt_m={'near': [0., 2.], 'middle': [2., 4.], 'far': [4., 10.0001]},
                diagnostic_harm_margin_absrel=.02, input='RGB only; official infer(rgb); no GT inputs to calibration',
                inference=dict(resolution_level=None, input_shape=[480, 640, 3], encoder_input_hw=read(ROOT / 'notes/closure-audit-20261114/PREFLIGHT.json')['live']['encoder_shapes'][0][-2:],
                               precision='official CUDA FP16 autocast', seed=13),
                efficiency=dict(base='CUDA synchronized official infer wall time, excluding load/disk/metrics', warmup_count=5,
                                warmup_source='first official development RGB repeated five times on every process entry; never test warmup',
                                calibration='CPU feature extraction plus selected transform; excludes disk and GT metrics'),
                repository_commit=repo_commit,
                runtime=runtime(),
                provenance_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in PROVENANCE},
                code_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in CODE},
                inputs={key: dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(path)) for key, path in [('data', DATA), ('splits', SPLITS), ('checkpoint', weights[0]), ('checkpoint_config', CHECKPOINT / 'config.json'),
                                                                                                                        ('source_pdf', ROOT / manifest['source_pdf'])]},
                continuation='Exact frozen-version resume is permitted. Any changed model/protocol needs a separate declared study; this test cannot select later designs.')
    out.mkdir(parents=True)
    for spec in methods[1:]:
        target = out / spec['artifact']
        target.parent.mkdir(exist_ok=True)
        target.write_bytes((ROOT / spec['source']).read_bytes())
    write(out / 'FROZEN_PLAN.json', plan)
    (out / 'FROZEN_PLAN.sha256').write_text(sha(out / 'FROZEN_PLAN.json') + '\n', encoding='ascii')
    write(out / 'STATE.json', dict(status='frozen_not_read', first_test_rgb_at=None, first_test_depth_at=None, updated_at=now()))
    print(json.dumps(dict(status='frozen_before_test', methods=[m['id'] for m in methods], primary=plan['primary_method'], count=len(test)), ensure_ascii=False), flush=True)


def infer(out):
    import torch
    plan, lock_hash = verify_binding(out)
    torch.set_num_threads(2)
    torch.manual_seed(13)
    np.random.seed(13)
    sys.path.insert(0, str(REPO))
    from unidepth.models import UniDepthV2
    model = UniDepthV2.from_pretrained(str(CHECKPOINT)).cuda().eval()
    with h5py.File(DATA, 'r') as data:
        warm_rgb = data['images'][get_ids()[0][0]].transpose(2, 1, 0)
    warm_tensor = torch.from_numpy(warm_rgb.copy()).permute(2, 0, 1)
    for _ in range(plan['efficiency']['warmup_count']):
        with torch.inference_mode():
            warm_result = model.infer(warm_tensor)
        torch.cuda.synchronize()
        del warm_result
    write(out / ('inference_sessions/' + str(time.time_ns()) + '.json'), dict(pid=os.getpid(), at=now(), warmup_count=5, warmup_development_id=get_ids()[0][0]))
    state = read(out / 'STATE.json')
    state.update(status='inference_running', updated_at=now(), first_test_rgb_at=state.get('first_test_rgb_at') or now(), plan_sha256=lock_hash)
    write(out / 'STATE.json', state)
    started = time.perf_counter()
    with h5py.File(DATA, 'r') as data:
        for n, idx in enumerate(plan['sample_ids']):
            raw_path, row_path = out / f'raw_predictions/{idx:04d}.npy', out / f'inference_records/{idx:04d}.json'
            if row_path.exists() and Path(str(row_path) + '.sha256').exists():
                verify_receipt(row_path)
                row = read(row_path)
                if row['id'] != idx or sha(raw_path) != row['raw_sha256'] or row['plan_sha256'] != lock_hash:
                    raise ValueError('resume artifact mismatch')
                continue
            rgb = data['images'][idx].transpose(2, 1, 0)
            if rgb.shape != (480, 640, 3):
                raise ValueError('unexpected input image shape')
            tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.inference_mode():
                result = model.infer(tensor)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            raw = result['depth'].detach().float().cpu().numpy().squeeze()
            if raw.shape != (480, 640) or not np.isfinite(raw).all() or raw.min() <= 0:
                raise ValueError('invalid raw prediction')
            save_array(raw_path, raw)
            write(row_path, dict(id=idx, inference_seconds=elapsed, peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                                 raw_sha256=sha(raw_path), shape=list(raw.shape), dtype=str(raw.dtype), plan_sha256=lock_hash, recorded_at=now()))
            receipt(row_path)
            del result
            if (n + 1) % 50 == 0 or n == 0:
                state.update(completed_predictions=n + 1, updated_at=now())
                write(out / 'STATE.json', state)
                print(json.dumps(dict(stage='inference', done=n + 1, total=654, elapsed_seconds=time.perf_counter() - started)), flush=True)
    state.update(status='all_predictions_saved_before_scoring', completed_predictions=654, updated_at=now())
    write(out / 'STATE.json', state)
    print(json.dumps(dict(stage='inference_complete', total=654, elapsed_seconds=time.perf_counter() - started)), flush=True)


def metrics(prediction, gt):
    result = evaluate_image(prediction, gt)
    p = np.clip(resize_prediction(prediction)[45:471, 41:601], .001, 10.)
    g = np.asarray(gt, np.float32)[45:471, 41:601]
    valid = np.isfinite(g) & (g >= .001) & (g <= 10.)
    for name, lo, hi in [('near', 0., 2.), ('middle', 2., 4.), ('far', 4., 10.0001)]:
        mask = valid & (g >= lo) & (g < hi)
        result[name + '_valid_pixels'] = int(mask.sum())
        result[name + '_AbsRel'] = float(np.mean(np.abs(p[mask].astype(np.float64) - g[mask]) / g[mask])) if mask.any() else None
    return result


def score(out):
    plan, lock_hash = verify_binding(out)
    state = read(out / 'STATE.json')
    records = [read(out / f'inference_records/{idx:04d}.json') for idx in plan['sample_ids']]
    for idx, row in zip(plan['sample_ids'], records):
        verify_receipt(out / f'inference_records/{idx:04d}.json')
        if row['id'] != idx:
            raise ValueError('prediction ID mismatch')
    if any(r['plan_sha256'] != lock_hash or sha(out / f'raw_predictions/{r["id"]:04d}.npy') != r['raw_sha256'] for r in records):
        raise ValueError('all 654 original predictions must be complete and verified before scoring')
    configs = {m['id']: read(out / m['artifact'])['model'] for m in plan['methods'][1:]}
    state.update(status='scoring_running', first_test_depth_at=state.get('first_test_depth_at') or now(), updated_at=now())
    write(out / 'STATE.json', state)
    with h5py.File(DATA, 'r') as data:
        for n, idx in enumerate(plan['sample_ids']):
            row_path = out / f'metrics_records/{idx:04d}.json'
            if row_path.exists() and Path(str(row_path) + '.sha256').exists():
                verify_receipt(row_path)
                cached = read(row_path)
                if cached['id'] != idx or cached['plan_sha256'] != lock_hash or set(cached['methods']) != {m['id'] for m in plan['methods']}:
                    raise ValueError('score checkpoint mismatch')
                if sha(out / f'primary_predictions/{idx:04d}.npy') != cached['primary_sha256']:
                    raise ValueError('primary output checkpoint mismatch')
                continue
            raw = np.load(out / f'raw_predictions/{idx:04d}.npy', allow_pickle=False)
            t0 = time.perf_counter()
            feat = features(raw)
            feature_seconds = time.perf_counter() - t0
            predictions, times = {'baseline': raw}, {}
            for method in plan['methods'][1:]:
                name = method['id']
                t0 = time.perf_counter()
                predictions[name] = apply_map(raw, configs[name]) if method['kind'] == 'curve' else apply(raw, configs[name], x=feat)
                times[name] = time.perf_counter() - t0 + (feature_seconds if configs[name].get('kind') == 'conditioned' else 0.)
            primary_path = out / f'primary_predictions/{idx:04d}.npy'
            save_array(primary_path, predictions[plan['primary_method']])
            # Every fixed method's prediction is computed before this image's GT is read.
            gt = data['depths'][idx].T
            rows = {name: metrics(pred, gt) for name, pred in predictions.items()}
            write(row_path, dict(id=idx, plan_sha256=lock_hash, methods=rows, postprocessing_seconds=times,
                                 primary_sha256=sha(primary_path), timestamp=now()))
            receipt(row_path)
            if (n + 1) % 50 == 0 or n == 0:
                print(json.dumps(dict(stage='scoring', done=n + 1, total=654)), flush=True)
    rows = [read(out / f'metrics_records/{idx:04d}.json') for idx in plan['sample_ids']]
    summaries = {}
    for method in plan['methods']:
        name = method['id']
        rr = [r['methods'][name] for r in rows]
        s = summarize(rr)
        for band in ['near', 'middle', 'far']:
            vals = [r[band + '_AbsRel'] for r in rr if r[band + '_AbsRel'] is not None]
            s[band + '_AbsRel'] = float(np.mean(vals)) if vals else None
            s[band + '_image_count'] = len(vals)
        delta = np.array([r['methods'][name]['AbsRel'] - r['methods']['baseline']['AbsRel'] for r in rows])
        delta004 = np.array([r['methods'][name]['AbsRel'] - r['methods']['curve004']['AbsRel'] for r in rows])
        s.update(improved_images=int(np.sum(delta < 0)), worsened_images=int(np.sum(delta > 0)), unchanged_images=int(np.sum(delta == 0)),
                 p95_change=float(np.quantile(delta, .95)), worst_change=float(delta.max()), mean_excess_harm=float(np.maximum(delta - .02, 0).mean()))
        s['vs_curve004'] = dict(improved_images=int(np.sum(delta004 < 0)), worsened_images=int(np.sum(delta004 > 0)), mean_change=float(delta004.mean()),
                                p95_change=float(np.quantile(delta004, .95)), worst_change=float(delta004.max()), mean_excess_harm=float(np.maximum(delta004 - .02, 0).mean()))
        if name != 'baseline':
            s['cpu_postprocessing_mean_seconds'] = float(np.mean([r['postprocessing_seconds'][name] for r in rows]))
        summaries[name] = s
        with (out / (name + '_per_image.csv')).open('w', newline='', encoding='utf-8') as stream:
            flat = [dict(sample_id_python=r['id'], **r['methods'][name]) for r in rows]
            writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
    times = np.array([r['inference_seconds'] for r in records])
    result = dict(status='completed', completed_at=now(), sample_count=654, plan_sha256=lock_hash,
                  primary_method=plan['primary_method'], primary_chosen_before_test=True, summaries=summaries,
                  efficiency=dict(inference_mean_seconds=float(times.mean()), inference_median_seconds=float(np.median(times)),
                                  warmup_count=5, warmup_source=plan['efficiency']['warmup_source'],
                                  peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in records), peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in records),
                                  hardware=plan['runtime'], input_shape=plan['inference']['input_shape'], precision=plan['inference']['precision']),
                  interpretation='Descriptive held-out results for frozen versions. Do not reselect the primary method from these scores. Repeated development inspection preceded freeze.')
    write(out / 'RESULTS.json', result)
    state.update(status='completed', completed_metrics=654, updated_at=now(), results_sha256=sha(out / 'RESULTS.json'))
    write(out / 'STATE.json', state)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['freeze', 'infer', 'score', 'verify'])
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out = args.output.resolve()
    out.relative_to(ROOT.resolve())
    with process_lock(out):
        try:
            if args.stage == 'freeze':
                freeze(out)
            elif args.stage == 'infer':
                infer(out)
            elif args.stage == 'score':
                score(out)
            else:
                plan, digest = verify_binding(out)
                print(json.dumps(dict(valid=True, plan_sha256=digest, methods=[m['id'] for m in plan['methods']])))
        except Exception:
            if (out / 'STATE.json').exists():
                state = read(out / 'STATE.json')
                state.update(status='failed_recoverable_same_frozen_version', failed_stage=args.stage, failure=traceback.format_exc(), updated_at=now())
                write(out / 'STATE.json', state)
            raise


if __name__ == '__main__':
    main()
