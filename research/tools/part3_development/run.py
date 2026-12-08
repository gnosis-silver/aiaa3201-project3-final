"""Inference CLI: RGB/depth inputs + fixed configs, never ground truth."""
from __future__ import annotations
import argparse,json,time,hashlib
from pathlib import Path
import cv2
import numpy as np
from depth_curve import apply_map
from focus_blur import render
from stereo_complete import complete

MODEL_DIR=Path(__file__).resolve().parents[2]/'outputs/part3/development-20261111/models'
def readjson(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def array(path):return np.load(path,allow_pickle=False)
def readrgb(path):
    im=cv2.imread(str(path),cv2.IMREAD_COLOR)
    if im is None:raise ValueError('RGB file cannot be decoded: '+str(path))
    return cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
def writejson(path,content):Path(path).write_text(json.dumps(content,ensure_ascii=False,indent=2,allow_nan=False)+chr(10),encoding='utf-8')
def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='command',required=True)
    c=sub.add_parser('calibrate');c.add_argument('--depth',type=Path,required=True);c.add_argument('--model',type=Path,default=MODEL_DIR/'depth_recommended.json');c.add_argument('--output',type=Path,required=True)
    b=sub.add_parser('blur');b.add_argument('--rgb',type=Path,required=True);b.add_argument('--depth',type=Path,required=True);b.add_argument('--config',type=Path,default=MODEL_DIR/'application_recommended.json')
    focus=b.add_mutually_exclusive_group(required=True);focus.add_argument('--focus-m',type=float);focus.add_argument('--focus-point',nargs=2,type=int,metavar=('X','Y'))
    b.add_argument('--sigma',type=float,default=16.);b.add_argument('--output',type=Path,required=True)
    s=sub.add_parser('stereo');s.add_argument('--rgb',type=Path,required=True);s.add_argument('--disparity',type=Path,required=True);s.add_argument('--relative',type=Path,required=True);s.add_argument('--trusted',type=Path,required=True)
    s.add_argument('--calibration',type=Path,required=True,help='JSON including doffs, ndisp, focal_px and baseline (millimeters)');s.add_argument('--config',type=Path,default=MODEL_DIR/'stereo_recommended.json');s.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
    if a.output.exists():raise FileExistsError('Refusing to overwrite an existing result: '+str(a.output))
    if a.command=='blur':
        comparison=a.output.with_name(a.output.stem+'_comparison'+a.output.suffix)
        if comparison.exists():raise FileExistsError('Refusing to overwrite comparison: '+str(comparison))
    start=time.perf_counter();meta=dict(command=a.command,arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()})
    if a.command=='calibrate':
        if a.output.suffix!='.npy':raise ValueError('calibrated output must end in .npy')
        cfg=readjson(a.model);q=apply_map(array(a.depth),cfg.get('model',cfg));np.save(a.output,q)
    elif a.command=='blur':
        rgb=readrgb(a.rgb);depth=array(a.depth)
        if a.focus_point:
            x,y=a.focus_point
            if not (0<=x<depth.shape[1] and 0<=y<depth.shape[0]):raise ValueError('focus point out of image')
            distance=float(depth[y,x])
        else:distance=a.focus_m
        cfg=readjson(a.config);q=render(rgb.astype(np.float32)/255,depth,distance,a.sigma,cfg.get('config',cfg));meta['focus_m']=distance
        if not cv2.imwrite(str(a.output),cv2.cvtColor(np.uint8(np.clip(q,0,1)*255),cv2.COLOR_RGB2BGR)):raise IOError('output image write failed')
        result=np.uint8(np.clip(q,0,1)*255);sheet=np.zeros((rgb.shape[0]+28,rgb.shape[1]*2,3),np.uint8);sheet[28:,:rgb.shape[1]]=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR);sheet[28:,rgb.shape[1]:]=cv2.cvtColor(result,cv2.COLOR_RGB2BGR)
        cv2.putText(sheet,'Original RGB',(5,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1);cv2.putText(sheet,f'Depth-aware blur; focus {distance:.3f}m',(rgb.shape[1]+5,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
        if not cv2.imwrite(str(comparison),sheet):raise IOError('comparison image write failed')
        meta['comparison']=str(comparison)
    else:
        if a.output.suffix!='.npy':raise ValueError('completed disparity must end in .npy')
        cfg=readjson(a.config);q,info=complete(readrgb(a.rgb),array(a.disparity),array(a.relative),array(a.trusted).astype(bool),readjson(a.calibration),cfg.get('config',cfg));np.save(a.output,q);meta['alignment']=info
    sourcepaths={k:str(v) for k,v in vars(a).items() if isinstance(v,Path) and k!='output'}
    hashes={}
    for k,p in sourcepaths.items():
        h=hashlib.sha256()
        with Path(p).open('rb') as stream:
            for block in iter(lambda:stream.read(1048576),b''):h.update(block)
        hashes[k]=h.hexdigest()
    meta.update(elapsed_seconds=time.perf_counter()-start,output_shape=list(q.shape),finite=bool(np.isfinite(q).all()),ground_truth_input=False,input_sha256=hashes)
    writejson(a.output.with_suffix(a.output.suffix+'.json'),meta);print(json.dumps(meta,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
