"""Shared, development-only pilot infrastructure; original data remain read-only."""
from __future__ import annotations
import csv, hashlib, json, re, shutil, sys, time
from datetime import datetime, timezone
from pathlib import Path
import cv2
import h5py
import numpy as np
from scipy.io import loadmat
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/part3/pilots-20261110'
DATA = ROOT / 'sources/datasets/nyuv2/nyu_depth_v2_labeled.mat'
SPLITS = ROOT / 'sources/datasets/nyuv2/splits.mat'
BASELINE = ROOT / 'outputs/part2/part2a_nyu/development-full-001'
sys.path.insert(0, str(ROOT / 'tools/part2'))
from evaluate_nyu import evaluate_image, summarize, resize_prediction, ROW_START, ROW_STOP, COL_START, COL_STOP
SEED = 32011110
def stamp(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576), b''): h.update(block)
    return h.hexdigest()
def dump(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+chr(10),encoding='utf-8')
def event(kind, **details):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'events.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps({'utc':stamp(),'event':kind,**details},ensure_ascii=False,allow_nan=False)+chr(10))
def development_ids():
    ids=loadmat(SPLITS,variable_names=['trainNdxs'])['trainNdxs'].ravel().astype(int)-1
    assert len(ids)==795 and len(set(ids))==795
    return ids.tolist()
def assert_development(ids):
    official=set(development_ids())
    assert set(int(i) for i in ids)<=official, 'non-development ID rejected before HDF5 row read'
def crop(a): return a[ROW_START:ROW_STOP,COL_START:COL_STOP]
def valid_gt(g): return np.isfinite(g)&(g>=.001)&(g<=10.)
def pred(idx): return resize_prediction(np.load(BASELINE/'raw_predictions'/f'{int(idx):04d}.npy',allow_pickle=False))
def rows(ids):
    assert_development(ids)
    with h5py.File(DATA,'r') as f:
        for idx in ids:
            yield int(idx), f['images'][int(idx)].transpose(2,1,0), f['depths'][int(idx)].T.astype(np.float32), pred(idx)
def manifest(): return json.loads((OUT/'manifest.json').read_text(encoding='utf-8'))
def write_csv(path, records):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if not records: return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
def start_run(name, directions, config):
    folder=OUT/name
    folder.mkdir(parents=True,exist_ok=False)
    code=Path(sys.argv[0]).resolve()
    meta={'name':name,'directions':directions,'status':'running','started_utc':stamp(),
          'scope':'EXPLORATORY PILOT ONLY; development; not final test evidence',
          'command':sys.argv,'config':config,'python':sys.executable,
          'code_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [code,Path(__file__),ROOT/'tools/part2/evaluate_nyu.py']},
          'manifest_sha256':sha(OUT/'manifest.json'),'baseline_run_sha256':sha(BASELINE/'run.json')}
    snapshot=folder/'source_snapshot';snapshot.mkdir()
    for source in Path(__file__).parent.glob('*.py'):shutil.copy2(source,snapshot/source.name)
    shutil.copy2(ROOT/'tools/part2/evaluate_nyu.py',snapshot/'evaluate_nyu.py')
    meta['source_snapshot_sha256']={p.name:sha(p) for p in snapshot.glob('*.py')}
    dump(folder/'run.json',meta);event('run_started',name=name,directions=directions)
    return folder,meta
def finish_run(folder,meta,result):
    dump(folder/'result.json',result)
    meta.update(status='completed',completed_utc=stamp(),result='result.json')
    dump(folder/'run.json',meta);event('run_completed',name=meta['name'],directions=meta['directions'])
def diagnostics(p,g):
    result=evaluate_image(p,g)
    a=np.clip(crop(p),.001,10);t=crop(g);v=valid_gt(t)
    for lo,hi,label in [(0.,2.,'near'),(2.,4.,'middle'),(4.,10.0001,'far')]:
        m=v&(t>=lo)&(t<hi)
        result[f'{label}_AbsRel']=float(np.mean(np.abs(a[m]-t[m])/t[m])) if m.any() else None
    return result
def aggregate(records):
    r=summarize(records)
    for label in ['near','middle','far']:
        values=[x[f'{label}_AbsRel'] for x in records if x.get(f'{label}_AbsRel') is not None]
        r[f'{label}_AbsRel']=float(np.mean(values)) if values else None
    r['p95_image_AbsRel']=float(np.quantile([x['AbsRel'] for x in records],.95))
    return r
def initialize():
    if (OUT/'manifest.json').exists(): raise FileExistsError('manifest already initialized; reuse it')
    ids=development_ids(); group={}
    with h5py.File(DATA,'r') as f:
        for idx in ids:
            ref=f['scenes'][0,idx] if f['scenes'].shape[0]==1 else f['scenes'][idx,0]
            name=''.join(chr(int(x)) for x in f[ref][()].ravel())
            group[idx]=re.sub(r'(?<=[0-9])[a-z]$','',name)
    rng=np.random.default_rng(SEED); names=sorted(set(group.values())); rng.shuffle(names)
    names.sort(key=lambda n: -sum(g==n for g in group.values()))
    sizes=[0]*5; assignment={}
    for name in names:
        fold=int(np.argmin(sizes)); assignment[name]=fold;sizes[fold]+=sum(g==name for g in group.values())
    fold={i:assignment[group[i]] for i in ids}
    def select(pool,n):
        pool=list(pool); rng.shuffle(pool); seen=set(); chosen=[]
        for i in pool:
            if group[i] not in seen: chosen.append(i);seen.add(group[i])
            if len(chosen)>=n:return sorted(chosen)
        for i in pool:
            if i not in chosen:chosen.append(i)
            if len(chosen)>=n:return sorted(chosen)
        return sorted(chosen)
    explore=select([i for i in ids if fold[i]>=2],64)
    check=select([i for i in ids if fold[i]==1],32)
    extension=select([i for i in ids if fold[i]==0],64)
    assert not ({group[i] for i in explore}&{group[i] for i in check})
    assert not ({group[i] for i in extension}&{group[i] for i in explore+check})
    m={'created_utc':stamp(),'seed':SEED,'development_ids':ids,
       'group_by_id':group,'fold_by_id':fold,'group_count':len(names),'fold_sizes':sizes,
       'group_rule':'NYU scenes; merge trailing a-z after numbered room; physical independence not guaranteed',
       'explore_ids':explore,'check_ids':check,'extension_ids':extension,
       'sampling':'group-balanced IDs, no error-based selection; extension reserved for adaptive local checks',
       'test_rows_read':False,'baseline_fingerprints':{str(i):sha(BASELINE/'raw_predictions'/f'{i:04d}.npy') for i in ids}}
    dump(OUT/'manifest.json',m)
    reg={'created_utc':stamp(),'plan':'../../Project3_Part3探索实验计划与登记_2026-11-10.md','pilot_only':True,
         'directions':{key:{'status':'registered','attempts':[],'decision':None} for key in [*[f'A{i}' for i in range(1,7)],*[f'B{i}' for i in range(1,5)],*[f'C{i}' for i in range(1,5)]]}}
    dump(OUT/'registry.json',reg);event('initialized',group_count=len(names),explore=len(explore),check=len(check),extension=len(extension))
    print(json.dumps({k:m[k] for k in ['group_count','fold_sizes','explore_ids','check_ids','extension_ids']}),flush=True)
if __name__=='__main__': initialize()
