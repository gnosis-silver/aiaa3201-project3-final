"""Independent full baseline/primary arithmetic audit; no selection or fitting."""
import csv
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ.setdefault(key, '2')
from pathlib import Path
import numpy as np
import h5py
import nyu_evaluation as e


def independent(pred, gt):
    g = np.asarray(gt, np.float32)[45:471, 41:601]
    p = np.asarray(pred, np.float32)[45:471, 41:601]
    mask = np.isfinite(g) & (g >= .001) & (g <= 10.)
    p = np.clip(p[mask], .001, 10.).astype(np.float64)
    g = g[mask].astype(np.float64)
    return dict(AbsRel=float((np.abs(p-g)/g).sum()/len(g)), RMSE=float(np.sqrt(np.dot(p-g, p-g)/len(g))),
                delta1=float(np.count_nonzero((p < g*1.25) & (g < p*1.25))/len(g)), valid_pixels=len(g))


def main():
    out = e.DEFAULT_OUT
    plan, digest = e.verify_binding(out)
    result = e.read(out / 'RESULTS.json')
    state = e.read(out / 'STATE.json')
    ids = plan['sample_ids']
    assert state['status'] == 'completed' and result['sample_count'] == len(ids) == 654
    assert e.sha(out / 'RESULTS.json') == state['results_sha256']
    expected = {f'{idx:04d}.npy' for idx in ids}
    assert {p.name for p in (out/'raw_predictions').glob('*.npy')} == expected
    assert {p.name for p in (out/'primary_predictions').glob('*.npy')} == expected
    full = {'baseline': [], 'strict003': []}
    max_delta = 0.
    with h5py.File(e.DATA, 'r') as data:
        for n, idx in enumerate(ids):
            ir_path, mr_path = out/f'inference_records/{idx:04d}.json', out/f'metrics_records/{idx:04d}.json'
            e.verify_receipt(ir_path)
            e.verify_receipt(mr_path)
            ir, mr = e.read(ir_path), e.read(mr_path)
            assert ir['id'] == mr['id'] == idx and ir['plan_sha256'] == mr['plan_sha256'] == digest
            assert e.sha(out/f'raw_predictions/{idx:04d}.npy') == ir['raw_sha256']
            assert e.sha(out/f'primary_predictions/{idx:04d}.npy') == mr['primary_sha256']
            gt = data['depths'][idx].T
            for method, folder in [('baseline', 'raw_predictions'), ('strict003', 'primary_predictions')]:
                pred = np.load(out/f'{folder}/{idx:04d}.npy', allow_pickle=False)
                assert pred.shape == (480, 640) and np.isfinite(pred).all() and pred.min() > 0
                rr = independent(pred, gt)
                for key, value in rr.items():
                    dd = abs(value-mr['methods'][method][key])
                    max_delta = max(max_delta, dd)
                    assert dd < 1e-12, (idx, method, key, dd)
                full[method].append(rr)
            if n in [0, 217, 436, 653]:
                raw = np.load(out/f'raw_predictions/{idx:04d}.npy', allow_pickle=False)
                for method in plan['methods'][1:]:
                    cfg = e.read(out / method['artifact'])['model']
                    pred = e.apply_map(raw, cfg) if method['kind'] == 'curve' else e.apply(raw, cfg)
                    rr = independent(pred, gt)
                    assert all(abs(rr[k]-mr['methods'][method['id']][k]) < 1e-12 for k in rr)
                    if method['id'] == 'strict003':
                        assert np.array_equal(pred, np.load(out/f'primary_predictions/{idx:04d}.npy'))
            if (n+1) % 100 == 0:
                print({'verified': n+1}, flush=True)
    for method in plan['methods']:
        name = method['id']
        rows = [e.read(out/f'metrics_records/{idx:04d}.json')['methods'][name] for idx in ids]
        saved = list(csv.DictReader((out/(name+'_per_image.csv')).open(encoding='utf-8')))
        assert [int(r['sample_id_python']) for r in saved] == ids
        for key in ['AbsRel', 'RMSE', 'delta1']:
            mean = float(np.mean([r[key] for r in rows]))
            assert mean == result['summaries'][name][key]
            assert np.allclose([float(r[key]) for r in saved], [r[key] for r in rows], rtol=0, atol=1e-15)
    original = e.read(e.ROOT/'notes/pre-content-register-20261113/PROTECTED_SOURCES_SHA256.json')
    changed = [p for p, digest0 in original.items() if e.sha(e.ROOT/p) != digest0]
    assert not changed, changed
    report = dict(status='passed', completed_at=e.now(), sample_count=len(ids), failures=0, primary='strict003',
                  plan_sha256=digest, result_sha256=e.sha(out/'RESULTS.json'), metrics_independently_recomputed=2*654,
                  all_five_csv_and_summary_agree=True, original_scientific_files_unchanged=len(original),
                  max_arithmetic_discrepancy=max_delta, raw_and_primary_shapes_finite_positive=True,
                  controls_runtime_parity_checked_at_test_positions=[0,217,436,653], all_sample_ids_exactly_once=True)
    e.write(out/'QA.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    main()
