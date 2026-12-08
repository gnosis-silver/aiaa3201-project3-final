"""Continuation-only run registry; guarded development inputs reused read-only."""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_key, '2')
import csv, hashlib, json, shutil, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools/part3_development'))
import dev_core as previous
OLD = previous.OUT
OUT = ROOT/'outputs/part3/continuation-20261112'
legacy = previous.legacy
nyu_rows = previous.nyu_rows
crop, valid_gt, metrics, aggregate = previous.crop, previous.valid_gt, previous.metrics, previous.aggregate
csvout, safe = previous.csvout, previous.safe
SEED = 32011112

def stamp(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
def sha(path): return legacy.sha(Path(path))
def dump(path, value): return previous.dump(path, value)
def manifest():
    value = json.loads((OLD/'input_manifest.json').read_text(encoding='utf-8'))
    legacy.assert_development(value['development_ids'])
    assert value['ID451_included'] and not value['test_access']
    return value
def event(line, kind, **values):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT/f'events-{line}.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(safe(dict(utc=stamp(), event=kind, **values)), ensure_ascii=False, allow_nan=False)+'\n')
def start(name, workstream, config):
    folder = OUT/name
    folder.mkdir(parents=True, exist_ok=False)
    snap = folder/'source_snapshot'; snap.mkdir()
    files = [*Path(__file__).parent.glob('*.py'),
             *Path(ROOT/'tools/part3_development').glob('*.py'), ROOT/'tools/part3/common.py',
             ROOT/'tools/part2/evaluate_nyu.py']
    hashes={}
    for src in files:
        key=str(src.relative_to(ROOT)); hashes[key]=sha(src)
        shutil.copy2(src, snap/(src.parent.name+'_'+src.name))
    meta=dict(name=name,workstream=workstream,status='running',started_utc=stamp(),pid=os.getpid(),
              python=sys.executable,command=sys.argv,config=config,source_sha256=hashes,
              input_manifest_sha256=sha(OLD/'input_manifest.json'),
              scope='CONTINUED DEVELOPMENT AND OPTIMIZATION; reused development; NOT final test',
              no_test_access=True,ID451_included=True)
    dump(folder/'run.json',meta); event(workstream,'started',name=name)
    return folder,meta
def finish(folder,meta,result):
    dump(folder/'result.json',result)
    meta.update(status='completed',completed_utc=stamp())
    dump(folder/'run.json',meta);event(meta['workstream'],'completed',name=meta['name'])
def fail(folder,meta):
    meta.update(status='failed',completed_utc=stamp(),error=traceback.format_exc())
    dump(folder/'run.json',meta);event(meta['workstream'],'failed',name=meta['name'],error=meta['error'])

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    target=OUT/'input_manifest.json'
    if target.exists(): raise FileExistsError('Do not replace a registered manifest')
    dump(target,dict(source=str((OLD/'input_manifest.json').relative_to(ROOT)),source_sha256=sha(OLD/'input_manifest.json'),
        registered_utc=stamp(),**manifest()))
    dump(OUT/'ledger.json',dict(started_utc=stamp(),authorization='各方向分别往前推进，可并行或分批，内部计划自行登记',
        plan='notes/part3-continuation-20261112/EXECUTION_PLAN.md',scope='development only; test654 deferred',
        first_checkpoint_Beijing='2026-11-12 21:30',
        lines={name:dict(status='active',runs=[]) for name in ['calibration','application','stereo','structure','video']}))
