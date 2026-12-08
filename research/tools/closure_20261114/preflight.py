"""Meaningful driver checks on synthetic/development data only, before test freeze."""
import sys
from pathlib import Path
import tempfile
import time
import csv
import numpy as np
import h5py
import torch
import nyu_evaluation as e


def main():
    output = e.ROOT / 'notes/closure-audit-20261114/PREFLIGHT.json'
    train, test = e.get_ids()
    assert len(train) == 795 and len(test) == 654 and not set(train) & set(test)
    checks = []
    p = np.full((480, 640), 2., np.float32)
    g = np.full_like(p, 1.)
    result = e.metrics(p, g)
    assert result['AbsRel'] == 1. and result['RMSE'] == 1. and result['delta1'] == 0.
    # GT boundaries are inclusive; crop, NaNs, prediction clipping must agree.
    g[45, 41:45] = [np.nan, .001, 10., 11.]
    p[45, 42:44] = [.0001, 20.]
    rr = e.metrics(p, g)
    assert rr['valid_pixels'] == 426 * 560 - 2
    assert {k: rr[k] for k in ('AbsRel', 'RMSE', 'delta1', 'valid_pixels')} == e.evaluate_image(p, g)
    checks.append('synthetic exact metrics, crop/mask/inclusive endpoints and output clipping')
    with tempfile.TemporaryDirectory(prefix='closure-preflight-', dir=e.ROOT / 'notes/closure-audit-20261114') as folder:
        path = Path(folder) / 'checkpoint.json'
        e.write(path, {'status': 'saved'})
        e.receipt(path)
        e.verify_receipt(path)
        path.write_text('{"changed":true}', encoding='utf-8')
        try:
            e.verify_receipt(path)
        except ValueError:
            pass
        else:
            raise AssertionError('changed checkpoint accepted')
        lock_out = Path(folder) / 'isolated-output'
        with e.process_lock(lock_out):
            try:
                with e.process_lock(lock_out):
                    raise AssertionError('concurrent process accepted')
            except OSError:
                pass
        with e.process_lock(lock_out):
            pass
    checks.append('checkpoint corruption rejected and process lock released/reusable')
    ids = train[:3]
    configs = {name: e.read(path)['model'] for name, _, path, _ in e.SPECS}
    parity = []
    with h5py.File(e.DATA, 'r') as data:
        for idx in ids:
            raw = np.load(e.ROOT / f'outputs/part2/part2a_nyu/development-full-001/raw_predictions/{idx:04d}.npy')
            feat = e.features(raw)
            for name, _, _, kind in e.SPECS:
                if kind == 'curve':
                    a = e.apply_map(raw, configs[name])
                    from calibration_models import curve_raw
                    b = np.clip(curve_raw(raw, configs[name]), .001, 10.).astype(np.float32)
                else:
                    a = e.apply(raw, configs[name], x=feat)
                    b = e.apply(raw, configs[name])
                assert np.array_equal(a, b), (idx, name)
                assert a.shape == raw.shape and np.isfinite(a).all()
            gt = data['depths'][idx].T
            parity.append({'id': idx, 'baseline_metrics': e.evaluate_image(raw, gt)})
    checks.append('full raw development arrays: 004 curve and every calibration identical to existing runtime; no early clip')
    # Live inference uses a development RGB, never a test sample.
    torch.set_num_threads(2)
    torch.manual_seed(13)
    sys.path.insert(0, str(e.REPO))
    from unidepth.models import UniDepthV2
    model = UniDepthV2.from_pretrained(str(e.CHECKPOINT)).cuda().eval()
    shapes = []
    hook = model.pixel_encoder.register_forward_pre_hook(lambda module, args: shapes.append(list(args[0].shape)))
    idx = ids[0]
    with h5py.File(e.DATA, 'r') as data:
        rgb = data['images'][idx].transpose(2, 1, 0)
    t = torch.from_numpy(rgb.copy()).permute(2, 0, 1)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode():
        live = model.infer(t)['depth'].detach().float().cpu().numpy().squeeze()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    hook.remove()
    old = np.load(e.ROOT / f'outputs/part2/part2a_nyu/development-full-001/raw_predictions/{idx:04d}.npy')
    assert live.shape == (480, 640) and np.isfinite(live).all()
    diff = float(np.max(np.abs(live - old)))
    assert np.allclose(live, old, rtol=1e-5, atol=1e-5), diff
    checks.append('official infer on existing development RGB reproduces saved raw within rtol/atol 1e-5')
    e.write(output, dict(status='passed', completed_at=e.now(), test_read=False, development_ids=ids, checks=checks, parity=parity,
                         live=dict(id=idx, max_raw_difference_m=diff, source_shape=list(rgb.shape), encoder_shapes=shapes,
                                   prediction_shape=list(live.shape), first_call_seconds=elapsed,
                                   peak_allocated_bytes=torch.cuda.max_memory_allocated(), gpu=torch.cuda.get_device_name(0),
                                   python=sys.version, torch=torch.__version__, cuda=torch.version.cuda)))
    print(output.read_text(encoding='utf-8'), flush=True)


if __name__ == '__main__':
    main()
