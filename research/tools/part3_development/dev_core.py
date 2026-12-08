"""Guarded read-only inputs, equal-image evaluation, append-only run registry."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(key, '2')
import csv, hashlib, importlib.util, json, shutil, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path
import cv2
import h5py
import numpy as np
cv2.setNumThreads(2)
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/part3/development-20261111'
PILOTS = ROOT / 'outputs/part3/pilots-20261110'
FOLLOWUPS = ROOT / 'outputs/part3/followups-20261111'
spec = importlib.util.spec_from_file_location('p3_readonly_common', ROOT/'tools/part3/common.py')
legacy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(legacy)
SEED = 32011111

def stamp(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
def safe(value):
    if isinstance(value, dict): return {str(k):safe(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [safe(v) for v in value]
    if isinstance(value, np.ndarray): return safe(value.tolist())
    if isinstance(value, np.generic): return safe(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value
def dump(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(safe(value),ensure_ascii=False,indent=2,allow_nan=False)+chr(10),encoding='utf-8')
def event(kind, **kwargs):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'events.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(safe(dict(utc=stamp(),event=kind,**kwargs)),ensure_ascii=False,allow_nan=False)+chr(10))
def csvout(path, rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(safe(rows))
def manifest(): return legacy.manifest()
def start(name, workstream, config):
    folder=OUT/name;folder.mkdir(parents=True,exist_ok=False)
    snapshots=folder/'source_snapshot';snapshots.mkdir()
    files=list(Path(__file__).parent.glob('*.py'))+[ROOT/'tools/part3/common.py',ROOT/'tools/part2/evaluate_nyu.py']
    hashes={}
    for src in files:
        target=snapshots/(src.parent.name+'_'+src.name);shutil.copy2(src,target)
        hashes[str(src.relative_to(ROOT))]=legacy.sha(src)
    meta=dict(name=name,workstream=workstream,status='running',started_utc=stamp(),pid=os.getpid(),python=sys.executable,
              command=sys.argv,config=config,source_sha256=hashes,input_manifest_sha256=legacy.sha(OUT/'input_manifest.json'),
              scope='FULL DEVELOPMENT AND OPTIMIZATION; repeatedly inspected development, NOT final test')
    dump(folder/'run.json',meta);event('run_started',name=name,workstream=workstream)
    return folder,meta
def finish(folder,meta,result):
    dump(folder/'result.json',result);meta.update(status='completed',completed_utc=stamp())
    dump(folder/'run.json',meta);event('run_completed',name=meta['name'])
def fail(folder,meta):
    meta.update(status='failed',completed_utc=stamp(),error=traceback.format_exc())
    dump(folder/'run.json',meta);event('run_failed',name=meta['name'],error=meta['error'])
def nyu_rows(ids,rgb=False):
    ids=[int(i) for i in ids];legacy.assert_development(ids)
    with h5py.File(legacy.DATA,'r') as f:
        for i in ids:
            yield i, f['images'][i].transpose(2,1,0) if rgb else None, f['depths'][i].T.astype(np.float32),legacy.pred(i)
crop=legacy.crop
valid_gt=legacy.valid_gt
metrics=legacy.diagnostics
aggregate=legacy.aggregate
def summarize_rows(records):
    result=aggregate(records)
    if 'fold' in records[0]:
        result['by_fold']={str(f):aggregate([r for r in records if r['fold']==f]) for f in sorted({r['fold'] for r in records})}
    return result
def initialize():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'input_manifest.json').exists():raise FileExistsError('registered; do not overwrite')
    m=manifest();assert set(m['development_ids'])==set(legacy.development_ids())
    for group in set(m['group_by_id'].values()):
        assert len({m['fold_by_id'][i] for i,g in m['group_by_id'].items() if g==group})==1
    dump(OUT/'input_manifest.json',dict(created_utc=stamp(),development_ids=m['development_ids'],group_by_id=m['group_by_id'],fold_by_id=m['fold_by_id'],
         local160_ids=sorted(set(m['explore_ids']+m['check_ids']+m['extension_ids'])),
         prediction_sha256=m['baseline_fingerprints'],data_sha256=legacy.sha(legacy.DATA),split_sha256=legacy.sha(legacy.SPLITS),
         pilot_manifest_sha256=legacy.sha(PILOTS/'manifest.json'),ID451_included=True,test_access=False))
    dump(OUT/'ledger.json',dict(created_utc=stamp(),authorization='行，那按这个做吧',
         plan='../../Project3_Part3成果开发与优化计划_2026-11-11.md',phase='full development and optimization',
         first_checkpoint_Beijing='2026-11-11 12:20',
         workstreams={k:dict(status='active',decision=None) for k in ['calibration','application','stereo']},
         boundary='Only 795 NYU development and 15 Middlebury trainQ. No test654. Original data immutable.'))
    event('authorized_development_started',first_checkpoint_Beijing='2026-11-11 12:20')
if __name__=='__main__':initialize()
