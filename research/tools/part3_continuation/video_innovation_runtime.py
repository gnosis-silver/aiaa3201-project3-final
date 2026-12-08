"""Protect coherent changes in raw predictions before bounded temporal fusion.

This uses the warped previous raw prediction in addition to the fused state.
It cannot distinguish coherent model drift from true scene change without GT.
"""
from __future__ import annotations
import cv2
import numpy as np
from video_runtime import fuse, RECOMMENDED


def fuse_innovation(current, warped_fused, warped_raw, allowed, confidence,
                    threshold=.006, sigma=7.):
    raw = np.asarray(warped_raw, dtype=np.float32)
    current = np.asarray(current, dtype=np.float32)
    allowed = np.asarray(allowed, dtype=bool)
    if raw.shape != current.shape or not np.isfinite(raw).all():
        raise ValueError('Finite matching previous raw frame required')
    if not np.isfinite(threshold) or threshold <= 0 or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('Finite positive innovation threshold/sigma required')
    bounded = fuse(current, warped_fused, allowed, confidence, RECOMMENDED)
    # Average signed changes with spatially available support. Random local
    # noise cancels more readily than a coherent shift; this is a heuristic.
    weights = np.asarray(allowed, np.float32) * np.clip(confidence,0,1)
    mass = cv2.GaussianBlur(weights,(0,0),sigma)
    change = cv2.GaussianBlur(weights*(current-raw),(0,0),sigma)
    coherent = change/np.maximum(mass,1e-6)
    protect = np.exp(-np.square(coherent/threshold)).astype(np.float32)
    protect = np.where(mass>.05,protect,0.)
    output = current+(bounded-current)*protect
    return output.astype(np.float32)


def main():
    import argparse
    import hashlib
    import json
    from pathlib import Path
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ['current','warped-fused','warped-raw','visible','confidence','model','output']:
        ap.add_argument('--'+key,type=Path,required=True)
    a=ap.parse_args()
    side=a.output.with_suffix(a.output.suffix+'.json')
    if a.output.suffix!='.npy':raise ValueError('Use .npy output')
    if a.output.exists() or side.exists():raise FileExistsError('Choose a new output path')
    load=lambda p:np.load(p,allow_pickle=False)
    model=json.loads(a.model.read_text(encoding='utf-8'))
    q=fuse_innovation(load(a.current),load(a.warped_fused),load(a.warped_raw),
        load(a.visible).astype(bool),load(a.confidence),**model['config'])
    a.output.parent.mkdir(parents=True,exist_ok=True);np.save(a.output,q)
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    inputs={k:v for k,v in vars(a).items() if k!='output'}
    record=dict(no_GT_or_dataset_access=True,shape=list(q.shape),config=model['config'],
        coordinate='fixed normalized relative inverse depth, not metres',
        input_sha256={k:sha(v) for k,v in inputs.items()},output_sha256=sha(a.output),
        runtime_sha256={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('video_runtime.py')]})
    side.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(record,ensure_ascii=False))


if __name__=='__main__':main()
