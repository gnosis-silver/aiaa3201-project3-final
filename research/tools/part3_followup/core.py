"""Development-only follow-ups. Old arrays and sources stay read-only."""
from __future__ import annotations
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
import json, sys, time, hashlib, shutil, csv, traceback
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import cv2
import h5py
cv2.setNumThreads(2)
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools/part3'))
import common as old
from evaluate_nyu import evaluate_image, summarize
from local_pilots import guided, local_metrics, label, color_depth
OUT=ROOT/'outputs/part3/followups-20261111'
OLD=ROOT/'outputs/part3/pilots-20261110'
SEED=32011111
def stamp(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
def safe(v):
    if isinstance(v,dict):return {str(k):safe(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [safe(x) for x in v]
    if isinstance(v,np.ndarray):return safe(v.tolist())
    if isinstance(v,np.generic):return safe(v.item())
    if isinstance(v,float) and not np.isfinite(v):return None
    return v
def dump(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(safe(v),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def event(kind,**kw):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(safe(dict(utc=stamp(),event=kind,**kw)),ensure_ascii=False,allow_nan=False)+'\n')
def sha(p):return old.sha(p)
def manifest():return old.manifest()
def csvout(p,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(safe(rows))
def start(name,question,config):
    folder=OUT/name;folder.mkdir(parents=True,exist_ok=False)
    snap=folder/'source_snapshot';snap.mkdir()
    sources=list(Path(__file__).parent.glob('*.py'))+[ROOT/'tools/part3/common.py',ROOT/'tools/part2/evaluate_nyu.py']
    hashes={}
    for s in sources:
        target=snap/(s.parent.name+'_'+s.name);shutil.copy2(s,target);hashes[str(s.relative_to(ROOT))]=sha(s)
    meta=dict(name=name,question=question,status='running',started_utc=stamp(),python=sys.executable,
              command=sys.argv,config=config,scope='EXPLORATORY DEVELOPMENT ONLY, not final test',source_sha256=hashes,
              original_manifest_sha256=sha(OLD/'manifest.json'))
    dump(folder/'run.json',meta);event('started',name=name,question=question)
    return folder,meta
def finish(folder,meta,result):
    dump(folder/'result.json',result);meta.update(status='completed',ended_utc=stamp());dump(folder/'run.json',meta)
    event('completed',name=meta['name'])
def fail(folder,meta):
    meta.update(status='failed',ended_utc=stamp(),error=traceback.format_exc());dump(folder/'run.json',meta);event('failed',name=meta['name'],error=meta['error'])
def nyu_rows(ids,rgb=True):
    old.assert_development(ids)
    with h5py.File(old.DATA,'r') as f:
        for idx in ids:
            image=f['images'][idx].transpose(2,1,0) if rgb else None
            yield idx,image,f['depths'][idx].T.astype(np.float32),old.pred(idx)
def crop(a):return old.crop(a)
def mask(g):return old.valid_gt(g)
def metrics(p,g):return old.diagnostics(p,g)
def aggregate(rows):return old.aggregate(rows)
def rank(a):
    # Average ranks for ties, unlike arbitrary scanline tie-breaking.
    from scipy.stats import rankdata
    return ((rankdata(a,method='average')-.5)/a.size).reshape(a.shape).astype(np.float32)
def group_summary(records):
    m=manifest();groups={}
    for r in records:groups.setdefault(m['group_by_id'][str(r['id'])],[]).append(r)
    return {g:float(np.mean([r['AbsRel'] for r in rows])) for g,rows in groups.items()}
def initialize():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'registry.json').exists():raise FileExistsError('do not overwrite an existing follow-up ledger')
    m=manifest();official=set(old.development_ids());assert set(m['development_ids'])==official
    for g in set(m['group_by_id'].values()):
        assert len({m['fold_by_id'][i] for i in m['group_by_id'] if m['group_by_id'][i]==g})==1
    dump(OUT/'registry.json',dict(created_utc=stamp(),authorization='User: 好，那按照这个试一下吧',
         plan='../../Project3_Part3第二轮独立小试执行登记_2026-11-11.md',scope='exploratory development only',
         questions={k:dict(status='registered',attempts=[]) for k in ['calibration','application','benefit_selection','hole_routing','boundary_diagnostic','anchor_diagnostic']}))
    dump(OUT/'input_manifest.json',dict(original_manifest_sha256=sha(OLD/'manifest.json'),development_ids=m['development_ids'],
         local_ids=sorted(set(m['explore_ids']+m['check_ids']+m['extension_ids'])),
         original_prediction_sha256=m['baseline_fingerprints'],test_access=False))
    event('initialized',development_count=len(official),native_cache_count=160,stereo_scenes=15)
if __name__=='__main__':initialize()
