"""Apply a fixed image-conditioned calibration without dataset or GT access."""
from __future__ import annotations
import argparse,json,time,hashlib
from pathlib import Path
import cv2
import numpy as np
from calibration_models import apply,features,coefficient

def sha_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--depth',type=Path,required=True);ap.add_argument('--model',type=Path,required=True)
    ap.add_argument('--rgb',type=Path);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    sidecar=a.output.with_suffix(a.output.suffix+'.json')
    if a.output.suffix.lower()!='.npy':raise ValueError('output must have .npy suffix')
    if a.output.exists() or sidecar.exists():raise FileExistsError('refusing to overwrite output or its record')
    cfg=json.loads(a.model.read_text(encoding='utf-8'));model=cfg.get('model',cfg)
    if model.get('requires_rgb') and a.rgb is None:raise ValueError('this model requires aligned RGB')
    p=np.load(a.depth,allow_pickle=False);rgb=None
    if a.rgb is not None:
        rgb=cv2.imread(str(a.rgb),cv2.IMREAD_COLOR)
        if rgb is None:raise ValueError('RGB cannot be decoded')
        rgb=cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB)
    started=time.perf_counter();x=features(p,rgb);q=apply(p,model,rgb,x);c=coefficient(model,x)
    a.output.parent.mkdir(parents=True,exist_ok=True);np.save(a.output,q)
    info=dict(family=model['family'],shape=list(q.shape),coefficients=c.tolist(),elapsed_seconds=time.perf_counter()-started,
              finite=bool(np.isfinite(q).all()),ground_truth_input=False,model=str(a.model),depth=str(a.depth),rgb=str(a.rgb) if a.rgb else None,
              model_sha256=sha_file(a.model),depth_sha256=sha_file(a.depth),rgb_sha256=sha_file(a.rgb) if a.rgb else None,
              output_sha256=sha_file(a.output),runtime_sha256={name:sha_file(Path(__file__).parent/name) for name in ['calibration_cli.py','calibration_models.py']})
    sidecar.write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');print(json.dumps(info,ensure_ascii=False))
if __name__=='__main__':main()
