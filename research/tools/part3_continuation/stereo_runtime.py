"""Input-only risk signals for residual stereo completion; no labels in runtime."""
from __future__ import annotations
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'part3_development'))
from stereo_complete import robust_alignment,propagate_residual,usable,nearest_fill

BASE=dict(balance=.5,huber=1.5,gradient=2.,iterations=12)
FIELDS={'heat4000':dict(steps=4000),'heat10000':dict(steps=10000),'heat25000':dict(steps=25000),
        'gaussian20':dict(method='gaussian',sigma=20.),'gaussian40':dict(method='gaussian',sigma=40.),
        'gaussian80':dict(method='gaussian',sigma=80.)}
RESIDUAL=dict(strength=1.,depth_sigma=3.,color_sigma=.15,downsample=3,support=.05,clip_mad=4)

def fields(rgb,mono,d,anchors,names=None):
    wanted=list(FIELDS) if names is None else list(names)
    heat=[FIELDS[n]['steps'] for n in wanted if n.startswith('heat')]
    values={}
    if heat:
        _,info=propagate_residual(rgb,mono,d,anchors,dict(RESIDUAL,steps=max(heat)),checkpoints=heat)
        values={f'heat{k}':v for k,v in info['fields'].items()}
    for name in wanted:
        conf=FIELDS[name]
        if not name.startswith('heat'):
            q,_=propagate_residual(rgb,mono,d,anchors,dict(RESIDUAL,**conf));values[name]=q-mono
    return values

def anchor_signals(rgb,d,relative,anchors,calib,mono,field_values):
    """Spatially withheld trusted stereo, never withheld ground truth.

    Four interleaved 8x6 cells imitate broad unobserved patches. A withheld
    cell contributes neither to global alignment nor local propagation.
    Surrogate agreement is deliberately not called error probability.
    """
    h,w=d.shape;yy,xx=np.indices(d.shape)
    cy=np.minimum(yy*6//h,5);cx=np.minimum(xx*8//w,7)
    cell=cy*8+cx;split=(cy%2)*2+(cx%2)
    stats={name:dict(res=[],delta=[],cell=[]) for name in field_values}
    for k in range(4):
        train=anchors&(split!=k);val=anchors&(split==k)
        if train.sum()<100 or val.sum()<100:continue
        m,info=robust_alignment(relative,d,train,calib,BASE)
        if m is None:continue
        fv=fields(rgb,m,d,train,list(field_values))
        indices=np.flatnonzero(val)[::max(1,int(val.sum()//10000))]
        for name,f in fv.items():
            stats[name]['res'].append((d-m).ravel()[indices].astype(np.float32))
            stats[name]['delta'].append(f.ravel()[indices].astype(np.float32))
            stats[name]['cell'].append(cell.ravel()[indices].astype(np.int16))
    gates={};summaries={}
    for name,st in stats.items():
        if not st['res']:
            gates[name]={g:(np.ones(d.shape,np.float32) if g=='none' else np.zeros(d.shape,np.float32))
                         for g in ['none','surrogate_soft','surrogate_strong','surrogate_signed','consensus','coherence','joint']}
            summaries[name]={'status':'no_surrogate_support','self_amplitude':0.};continue
        target=np.concatenate(st['res']);delta=np.concatenate(st['delta']);cells=np.concatenate(st['cell'])
        grid=np.linspace(0,4,81)
        loss=np.array([np.mean(np.abs(a*delta-target)) for a in grid])
        best=float(grid[np.argmin(loss)]);scale=max(float(np.median(np.abs(target))),.1)
        gain=(np.abs(target)-np.abs(2.3*delta-target))/scale
        local=np.zeros(48,np.float32);count=np.bincount(cells,minlength=48)
        sums=np.bincount(cells,weights=np.clip(gain,-4,4),minlength=48)
        local=np.divide(sums,count,out=local,where=count>20)
        local=cv2.resize(local.reshape(6,8),(w,h),interpolation=cv2.INTER_LINEAR)
        # Residual direction agreement is an input-derived support signal.
        f=field_values[name];other=np.stack([field_values[k] for k in ['heat4000','heat25000','gaussian40'] if k in field_values] or [f])
        consensus=np.mean(np.sign(other)==np.sign(f)[None],axis=0).astype(np.float32)
        den=cv2.GaussianBlur(anchors.astype(np.float32),(0,0),40.)
        signed=cv2.GaussianBlur(np.where(anchors,d-mono,0),(0,0),40.)
        absolute=cv2.GaussianBlur(np.where(anchors,np.abs(d-mono),0),(0,0),40.)
        coherent=np.clip(np.abs(signed)/np.maximum(absolute,1e-6),0,1)
        gates[name]={'none':np.ones(d.shape,np.float32),
                     'surrogate_soft':np.clip(1+.5*local,0,1),
                     'surrogate_strong':np.clip(1+2*local,0,1),
                     'surrogate_signed':np.clip(.5+local,0,1),
                     'consensus':.25+.75*consensus,
                     'coherence':.5+.5*coherent,
                     'joint':np.clip(1+local,0,1)*(.5+.5*coherent)}
        summaries[name]=dict(status='ok',withheld_count=len(target),self_amplitude=best,
                             surrogate_baseline_MAE=float(loss[0]),surrogate_best_MAE=float(loss.min()),
                             surrogate_gain_mean=float(gain.mean()),surrogate_gain_median=float(np.median(gain)),
                             scale=scale,cell_support_min=int(count.min()),loss_curve=loss.tolist())
    return gates,summaries

def prepare(rgb,d,relative,trusted,calib,with_surrogate=True,names=None):
    if d.ndim!=2 or relative.shape!=d.shape or trusted.shape!=d.shape or rgb.shape!=(*d.shape,3):
        raise ValueError('RGB, disparity, relative depth and trusted mask sizes must match')
    if not np.isfinite(relative).all() or not np.isfinite(rgb).all() or rgb.min()<0 or rgb.max()>255:
        raise ValueError('finite relative depth and RGB0-255 required')
    if not np.isfinite(calib['doffs']) or calib['ndisp']<=0:raise ValueError('invalid stereo calibration')
    valid=usable(d,calib)
    gradient=np.hypot(cv2.Sobel(d,cv2.CV_32F,1,0)/8,cv2.Sobel(d,cv2.CV_32F,0,1)/8)
    anchors=trusted&valid&(gradient<2)
    mono,info=robust_alignment(relative,d,anchors,calib,BASE)
    if mono is None:
        mono=nearest_fill(d,valid) if valid.any() else np.full(d.shape,max(calib['ndisp']/2,1),np.float32)
    fv=fields(rgb,mono,d,anchors,names) if anchors.sum()>=100 else {n:np.zeros_like(d) for n in (FIELDS if names is None else names)}
    if with_surrogate:gates,signals=anchor_signals(rgb,d,relative,anchors,calib,mono,fv)
    else:gates={n:{'none':np.ones(d.shape,np.float32)} for n in fv};signals={}
    return dict(mono=mono,fields=fv,gates=gates,signals=signals,valid=valid,anchors=anchors,fit=info)

def apply_prepared(prep,d,calib,field,gate,amplitude):
    q=prep['mono']+amplitude*prep['fields'][field]*prep['gates'][field][gate]
    valid=prep['valid'];fallback=nearest_fill(d,valid) if valid.any() else np.full(d.shape,max(calib['ndisp']/2,1),np.float32)
    q=np.where(usable(q,calib),q,fallback)
    q=np.where(valid,d,q).astype(np.float32)
    assert np.array_equal(q[valid],d[valid]) and usable(q,calib).all()
    return q

def add_refined_gates(prep):
    for field,dd in prep['gates'].items():
        g=dd['surrogate_strong'];holes=~prep['valid'];avg=float(np.mean(g[holes])) if holes.any() else 1.
        dd.update(surrogate_floor=.25+.75*g,surrogate_sqrt=np.sqrt(g),surrogate_sq=g*g,surrogate_cube=g*g*g,
                  surrogate_global=np.full(g.shape,avg,np.float32),surrogate_coherence=g*dd['coherence'],surrogate_consensus=g*dd['consensus'])

def complete_risk(rgb,d,relative,trusted,calib,config):
    if config['field'] not in FIELDS:raise ValueError('unknown propagation field')
    if not 0<=float(config['amplitude'])<=4 or not 0<=float(config.get('self_mix',0))<=1:
        raise ValueError('amplitude or self_mix outside fitted bounds')
    consensus=config['gate'] in ['consensus','surrogate_consensus']
    wanted=list(FIELDS) if consensus else [config['field']]
    prep=prepare(rgb,d,relative,trusted,calib,with_surrogate=config['gate']!='none' or config.get('self_mix',0)>0,names=wanted)
    if config['gate'] not in prep['gates'][config['field']]:add_refined_gates(prep)
    a=float(config['amplitude']);mix=float(config.get('self_mix',0))
    if mix:a=(1-mix)*a+mix*prep['signals'][config['field']]['self_amplitude']
    q=apply_prepared(prep,d,calib,config['field'],config['gate'],a)
    return q,dict(fit=prep['fit'],signals=prep['signals'],amplitude=a,original_valid_unchanged=True,coverage=1.)
