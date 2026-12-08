"""Deploy continued application from RGB/depth/point or metric focus; never GT."""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='2'
import argparse,hashlib,json,time
from pathlib import Path
import cv2
import numpy as np
from application_render import render,mapped_values,choose_point

cv2.setNumThreads(2)
ROOT=Path(__file__).resolve().parents[2]
MODEL=ROOT/'outputs/part3/continuation-20261112/models/application_continued_002.json'

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rgb',type=Path,required=True);ap.add_argument('--depth',type=Path,required=True)
    ap.add_argument('--model',type=Path,default=MODEL);ap.add_argument('--sigma',type=float,default=16.)
    focus=ap.add_mutually_exclusive_group(required=True);focus.add_argument('--focus-m',type=float);focus.add_argument('--focus-point',type=int,nargs=2,metavar=('X','Y'))
    ap.add_argument('--anchor',type=int,nargs=2,metavar=('X','Y'),help='same anchor with fixed metric focus; optional')
    ap.add_argument('--calibration-model',type=Path,help='optionally apply the fixed monotone calibration before rendering')
    ap.add_argument('--naive-width',action='store_true',help='diagnostic old fixed-width comparator; coordinate width by default')
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    comp=a.output.with_name(a.output.stem+'_comparison'+a.output.suffix);meta_path=a.output.with_suffix(a.output.suffix+'.json')
    if any(p.exists() for p in [a.output,comp,meta_path]):raise FileExistsError('Refusing to replace an existing application output')
    started=time.perf_counter();image=cv2.imread(str(a.rgb),cv2.IMREAD_COLOR)
    if image is None:raise ValueError('RGB cannot be decoded')
    image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB);raw=np.load(a.depth,allow_pickle=False)
    model=json.loads(a.model.read_text(encoding='utf-8'));config=model.get('config',model);depth=raw;curve=None
    if a.calibration_model:
        c=json.loads(a.calibration_model.read_text(encoding='utf-8'));curve=c.get('model',c);depth=mapped_values(raw,curve)
    point=tuple(a.focus_point or a.anchor or choose_point(depth,a.focus_m))
    if not(0<=point[0]<depth.shape[1] and 0<=point[1]<depth.shape[0]):raise ValueError('focus/anchor point is out of bounds')
    distance=float(depth[point[1],point[0]]) if a.focus_point else a.focus_m
    q,state=render(image.astype(np.float32)/255,depth,distance,a.sigma,config,point,None if a.naive_width else curve,True)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    result=np.uint8(np.clip(q,0,1)*255);comparison=np.hstack([image,result])
    if not cv2.imwrite(str(a.output),cv2.cvtColor(result,cv2.COLOR_RGB2BGR)):raise IOError('image output failed')
    if not cv2.imwrite(str(comp),cv2.cvtColor(comparison,cv2.COLOR_RGB2BGR)):raise IOError('comparison output failed')
    inputs={k:p for k,p in [('rgb',a.rgb),('depth',a.depth),('model',a.model),('calibration_model',a.calibration_model)] if p is not None}
    meta=dict(command='application',arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
        focus_m=distance,point=list(point),focus_protocol='same_click' if a.focus_point else 'fixed_metric',
        coordinate=state['coordinate'],subject=state['info'],config=config,ground_truth_input=False,
        elapsed_seconds=time.perf_counter()-started,input_sha256={k:sha(p) for k,p in inputs.items()},
        source_sha256={'application_render.py':sha(Path(__file__).with_name('application_render.py')),
                       'application_cli.py':sha(Path(__file__))},output_shape=list(q.shape),finite=bool(np.isfinite(q).all()))
    meta_path.write_text(json.dumps(meta,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(meta,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
