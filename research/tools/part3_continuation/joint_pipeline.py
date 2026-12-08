"""Compose bounded image-specific near/far calibration and focus rendering.

Runtime reads only explicit RGB/depth/model inputs. The effective curve is
derived from this image's input features, never from labels or image identity.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path
import cv2
import numpy as np
from calibration_models import features, coefficient, apply
from application_render import render, choose_point


def effective_curve(model, x):
    if model['family'] != 'joint':
        raise ValueError('This composition requires a joint near/far calibration model')
    c = coefficient(model, x)
    knots = np.asarray(model['base']['knots'], np.float64)
    values = np.asarray(model['base']['values'], np.float64)
    near = knots * np.clip((6-knots)/4, 0, 1)
    values = values + c[0]*near + c[1]*(knots-near)
    if np.any(np.diff(values) <= 0):
        raise ValueError('Effective image curve must be strictly monotone')
    return dict(knots=knots.tolist(), values=values.tolist(), coefficients=c.tolist(),
                source='image-conditioned joint map; coefficients from input features only')


def compose(image, depth, calibration, application, sigma, point=None, focus_m=None,
            coordinate_width=True):
    rgb = np.asarray(image)
    x = features(depth, rgb)
    curve = effective_curve(calibration, x)
    corrected = apply(depth, calibration, rgb, x)
    if point is None:
        point = choose_point(depth, focus_m)
    point = tuple(map(int, point))
    if not (0 <= point[0] < depth.shape[1] and 0 <= point[1] < depth.shape[0]):
        raise ValueError('Focus point outside image')
    focus = float(corrected[point[1], point[0]]) if focus_m is None else float(focus_m)
    output, state = render(rgb.astype(np.float32)/255, corrected, focus, sigma,
        application, point, curve if coordinate_width else None, True)
    return output, state, corrected, curve


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rgb',type=Path,required=True);ap.add_argument('--depth',type=Path,required=True)
    ap.add_argument('--calibration-model',type=Path,required=True)
    ap.add_argument('--application-model',type=Path,required=True)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--focus-m',type=float);group.add_argument('--focus-point',type=int,nargs=2)
    ap.add_argument('--anchor',type=int,nargs=2);ap.add_argument('--sigma',type=float,default=16.)
    ap.add_argument('--naive-width',action='store_true');ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();sidecar=a.output.with_suffix(a.output.suffix+'.json')
    if a.output.exists() or sidecar.exists():raise FileExistsError('Choose new output paths')
    if a.output.suffix.lower()!='.png':raise ValueError('Use PNG for reproducible image output')
    bgr=cv2.imread(str(a.rgb));rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB) if bgr is not None else None
    if rgb is None:raise ValueError('Unreadable RGB')
    depth=np.load(a.depth,allow_pickle=False)
    c=json.loads(a.calibration_model.read_text(encoding='utf-8'));c=c.get('model',c)
    app=json.loads(a.application_model.read_text(encoding='utf-8'));app=app.get('config',app)
    before=time.perf_counter()
    output,state,corrected,curve=compose(rgb,depth,c,app,a.sigma,a.focus_point or a.anchor,
        a.focus_m,not a.naive_width)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(a.output),cv2.cvtColor(np.uint8(np.clip(output,0,1)*255),cv2.COLOR_RGB2BGR)):
        raise IOError('Unable to write PNG')
    inputs={k:v for k,v in vars(a).items() if isinstance(v,Path) and k!='output'}
    info=dict(no_dataset_or_GT_access=True,focus_protocol='same_click' if a.focus_point else 'fixed_metric',
        point=list(state['point']),render_coordinate_focus=state['focus'],
        input_metric_focus=float(corrected[state['point'][1],state['point'][0]]) if a.focus_point else a.focus_m,
        curve=curve,coordinate=state['coordinate'],
        subject=state['info'],seconds=time.perf_counter()-before,shape=list(output.shape),
        input_sha256={k:sha(v) for k,v in inputs.items()},output_sha256=sha(a.output),
        source_sha256={p.name:sha(p) for p in [Path(__file__),Path(__file__).with_name('application_render.py'),
                                              Path(__file__).with_name('calibration_models.py')]})
    sidecar.write_text(json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(info,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
