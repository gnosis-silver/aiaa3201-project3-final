"""Inference-only continuation CLI: user arrays in, new artifacts out, no dataset read."""
from pathlib import Path
import argparse,json,hashlib,time
import numpy as np
import cv2
from stereo_runtime import complete_risk
from structure_refine import inference
from video_runtime import fuse,RECOMMENDED

ROOT=Path(__file__).resolve().parents[2]
MODELS=ROOT/'outputs/part3/continuation-20261112/models'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='command',required=True)
    st=sub.add_parser('stereo');st.add_argument('--rgb',type=Path,required=True);st.add_argument('--disparity',type=Path,required=True);st.add_argument('--relative',type=Path,required=True);st.add_argument('--trusted',type=Path,required=True);st.add_argument('--calibration',type=Path,required=True);st.add_argument('--model',type=Path,default=MODELS/'stereo_risk_recommended.json')
    sr=sub.add_parser('structure');sr.add_argument('--rgb',type=Path,required=True);sr.add_argument('--depth',type=Path,required=True);sr.add_argument('--relative',type=Path,required=True);sr.add_argument('--model',type=Path,default=MODELS/'structure_recommended.json')
    te=sub.add_parser('temporal-frame');te.add_argument('--current',type=Path,required=True);te.add_argument('--warped-previous',type=Path,required=True);te.add_argument('--visible',type=Path,required=True);te.add_argument('--confidence',type=Path,required=True)
    for p in [st,sr,te]:p.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();output=a.output
    if output.suffix.lower()!='.npy':raise ValueError('output must be.npy')
    meta=output.with_suffix('.npy.json')
    if output.exists() or meta.exists():raise FileExistsError('choose a new output path')
    inputs={k:v for k,v in vars(a).items() if isinstance(v,Path) and k!='output'}
    fingerprints={k:dict(path=str(v.resolve()),sha256=sha(v)) for k,v in inputs.items()}
    start=time.perf_counter();load=lambda p:np.load(p,allow_pickle=False)
    if a.command=='stereo':
        image=cv2.imread(str(a.rgb))
        if image is None:raise ValueError('RGB input unreadable')
        image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        model=json.loads(a.model.read_text(encoding='utf-8'));calib=json.loads(a.calibration.read_text(encoding='utf-8'))
        q,info=complete_risk(image,load(a.disparity),load(a.relative),load(a.trusted).astype(bool),calib,model['config'])
    elif a.command=='structure':
        image=cv2.imread(str(a.rgb))
        if image is None:raise ValueError('RGB input unreadable')
        image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB);model=json.loads(a.model.read_text(encoding='utf-8'))
        depth=load(a.depth);relative=load(a.relative)
        if depth.ndim!=2 or depth.shape!=relative.shape or image.shape!=(*depth.shape,3):raise ValueError('aligned depth/RGB/relative shapes required')
        if not np.isfinite(depth).all() or np.min(depth)<=0 or not np.isfinite(relative).all():raise ValueError('finite positive metric depth and finite relative guide required')
        q=inference(image,depth,relative,model['config']);info=dict(config=model['config'],additional_metric_values_from_other_model=False)
    else:
        q=fuse(load(a.current),load(a.warped_previous),load(a.visible),load(a.confidence),RECOMMENDED)
        info=dict(config=RECOMMENDED,coordinate='fixed relative-depth normalization, current and prior must share it',input='prior already warped into current frame')
    elapsed=time.perf_counter()-start;output.parent.mkdir(parents=True,exist_ok=True);np.save(output,q)
    meta.write_text(json.dumps(dict(command=a.command,inputs=fingerprints,shape=list(q.shape),seconds=elapsed,output_sha256=sha(output),info=info,no_dataset_access=True),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(output=str(output),seconds=elapsed,shape=list(q.shape))),flush=True)
if __name__=='__main__':main()
