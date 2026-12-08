"""Small, bounded image-conditioned metric calibration; runtime has no GT.

Families share a frozen monotone distance curve. A single image's coefficients
are constant over its pixels. The two-coefficient family uses linear knot bases
whose worst possible slope change is bounded, including on unseen images.
"""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(_k,'2')
import cv2
import numpy as np
from scipy.optimize import minimize,minimize_scalar
cv2.setNumThreads(2)

FEATURE_NAMES = [
    'log_q10','log_q50','log_q90','log_iqr_ratio','fraction_lt2','fraction_gt4',
    'log_bottom_top','log_right_left','log_center_border','relative_gradient_mean',
    'relative_gradient_q90','relative_edge_fraction','gray_mean','gray_std',
    'fraction_bright','fraction_dark','rgb_gradient_mean','rgb_gradient_q90',
    'depth_rgb_gradient_corr','depth_edge_rgb_support','rgb_edge_depth_support',
]
FEATURE_SETS = {'depth':list(range(6)), 'layout':list(range(12)), 'rgb':list(range(len(FEATURE_NAMES)))}
FAMILY_BOUNDS = {'strength':([.5],[.5]), 'residual':([0.],[.12]), 'joint':([0.,0.],[.12,.12])}

def features(depth, rgb=None):
    depth=np.asarray(depth,dtype=np.float32)
    if depth.shape!=(480,640):raise ValueError('this NYU calibration requires aligned 480x640 depth')
    p=np.maximum(depth[45:471,41:601],.001)
    if p.ndim!=2 or not np.isfinite(p).all():raise ValueError('positive finite depth required')
    quant=np.quantile(p,[.1,.25,.5,.75,.9]);h,w=p.shape
    lp=np.log(p);gy,gx=np.gradient(lp);gp=np.minimum(np.hypot(gx,gy),2)
    center=lp[h//4:3*h//4,w//4:3*w//4];border=np.r_[lp[:h//4].ravel(),lp[3*h//4:].ravel(),lp[h//4:3*h//4,:w//4].ravel(),lp[h//4:3*h//4,3*w//4:].ravel()]
    values=[*np.log(quant[[0,2,4]]),np.log(quant[3]/quant[1]),np.mean(p<2),np.mean(p>4),
            np.median(lp[h//2:])-np.median(lp[:h//2]),np.median(lp[:,w//2:])-np.median(lp[:,:w//2]),
            np.median(center)-np.median(border),gp.mean(),np.quantile(gp,.9),np.mean(gp>.04)]
    if rgb is None:return np.asarray(values+[0.]*9,dtype=np.float64)
    rgb=np.asarray(rgb)
    if rgb.shape!=(480,640,3):raise ValueError('this NYU calibration requires aligned 480x640 RGB')
    im=np.asarray(rgb,dtype=np.float32)[45:471,41:601]/255.
    if im.shape[:2]!=p.shape or im.shape[-1]!=3:raise ValueError('aligned RGB/depth required')
    gray=im@np.array([.299,.587,.114],dtype=np.float32);iy,ix=np.gradient(gray);gi=np.hypot(ix,iy)
    ds=gp[::3,::3].ravel();rs=gi[::3,::3].ravel();sd=float(ds.std()*rs.std())
    corr=float(np.mean((ds-ds.mean())*(rs-rs.mean()))/sd) if sd>1e-9 else 0.
    de=gp>.04;re=gi>.06
    dil_re=cv2.dilate(re.astype(np.uint8),np.ones((5,5),np.uint8))>0
    dil_de=cv2.dilate(de.astype(np.uint8),np.ones((5,5),np.uint8))>0
    values += [gray.mean(),gray.std(),np.mean(gray>.95),np.mean(gray<.05),gi.mean(),np.quantile(gi,.9),corr,
               np.mean(dil_re[de]) if de.any() else 0.,np.mean(dil_de[re]) if re.any() else 0.]
    result=np.asarray(values,dtype=np.float64)
    if not np.isfinite(result).all():raise ValueError('non-finite feature')
    return result

def curve_raw(depth,base):
    p=np.asarray(depth,dtype=np.float32);k=np.asarray(base['knots']);v=np.asarray(base['values'])
    q=np.interp(p,k,v)
    q=np.where(p>k[-1],v[-1]+(p-k[-1])*(v[-1]-v[-2])/(k[-1]-k[-2]),q)
    return q.astype(np.float32)

def bases(depth,base):
    k=np.asarray(base['knots']);near=k*np.clip((6-k)/4,0,1);far=k-near
    template=dict(base);template['values']=near.tolist();n=curve_raw(depth,template)
    template['values']=far.tolist();f=curve_raw(depth,template)
    return n,f

def coefficient(model,x):
    if model['kind']=='fixed':return float(model.get('coefficient_shrink',1.))*np.asarray(model['coefficients'],dtype=np.float64)
    xx=np.asarray(x,dtype=np.float64)[model['feature_indices']]
    z=np.r_[1.,np.clip((xx-np.asarray(model['mean']))/np.asarray(model['std']),-6,6)]
    beta=np.asarray(model['beta']);mid=np.asarray(model['mid']);half=np.asarray(model['half'])
    return float(model.get('coefficient_shrink',1.))*(mid+half*np.tanh(z@beta))

def apply(depth,model,rgb=None,x=None):
    p=np.asarray(depth,dtype=np.float32)
    if p.ndim!=2 or not np.isfinite(p).all() or p.min()<=0:raise ValueError('finite positive 2D depth required')
    family=model['family'];base=model['base'];raw=curve_raw(p,base);b=np.clip(raw,.001,10)
    if x is None:x=features(p,rgb)
    if model.get('requires_rgb') and rgb is None:raise ValueError('this calibration requires aligned RGB')
    c=coefficient(model,x)
    if family=='strength':q=np.clip(p,.001,10)+c[0]*(b-np.clip(p,.001,10))
    elif family=='residual':q=b*(1+c[0])
    elif family=='joint':
        n,f=bases(p,base);q=raw+c[0]*n+c[1]*f
    else:raise ValueError(family)
    return np.clip(q,.001,10).astype(np.float32)

def context(p,g,rawbase,x,indices,base_models=None):
    p=np.asarray(p,dtype=np.float32);g=np.asarray(g,dtype=np.float32);rawbase=np.asarray(rawbase,dtype=np.float32)
    raw=np.clip(p,.001,10);base=np.clip(rawbase,.001,10);far=g>=4;counts=far.sum(1)
    return dict(p=p,g=g,raw=raw,base=base,rawbase=rawbase,x=x,indices=np.asarray(indices),far=far,far_counts=counts,
                raw_loss=np.mean(np.abs(raw-g)/g,axis=1),raw_far=np.divide((np.abs(raw-g)/g*far).sum(1),counts,out=np.full(len(g),np.nan),where=counts>0))

def ingredients(ctx,family):
    if family=='strength':return ctx['raw'],[ctx['base']-ctx['raw']]
    if family=='residual':return ctx['base'],[ctx['base']]
    return ctx['rawbase'],[ctx['near_basis'],ctx['far_basis']]

def evaluate(ctx,family,coeff):
    b,bb=ingredients(ctx,family);q=b.copy()
    for j,v in enumerate(bb):q+=coeff[:,j,None]*v
    q=np.clip(q,.001,10);e=np.abs(q-ctx['g'])/ctx['g'];loss=e.mean(1)
    far=np.divide((e*ctx['far']).sum(1),ctx['far_counts'],out=np.full(len(q),np.nan),where=ctx['far_counts']>0)
    return loss,far,np.maximum(loss-ctx['raw_loss']-.02,0),q

def predict_coefficients(model,x):
    if model['kind']=='fixed':return float(model.get('coefficient_shrink',1.))*np.tile(model['coefficients'],(len(x),1))
    z=np.column_stack([np.ones(len(x)),np.clip((x[:,model['feature_indices']]-model['mean'])/model['std'],-6,6)])
    return float(model.get('coefficient_shrink',1.))*(np.asarray(model['mid'])+np.asarray(model['half'])*np.tanh(z@np.asarray(model['beta'])))

def fit(ctx,family,feature_set=None,regularization=.001,far_weight=0.,harm_weight=.75,mse_weight=.015,maxiter=70):
    idx=[] if feature_set is None else FEATURE_SETS[feature_set]
    xx=ctx['x'][:,idx];mu=xx.mean(0);sd=np.maximum(xx.std(0),1e-5)
    z=np.column_stack([np.ones(len(xx)),np.clip((xx-mu)/sd,-6,6)])
    mid,half=(np.asarray(v,dtype=np.float64) for v in FAMILY_BOUNDS[family]);dims=len(mid)
    base,bb=ingredients(ctx,family);g=ctx['g'];n,m=g.shape
    valid_far=ctx['far_counts']>0;nf=max(int(valid_far.sum()),1)
    far_pixel=np.divide(ctx['far'],np.maximum(ctx['far_counts'][:,None],1)*nf)
    if feature_set is None:
        # Strong controls include exact coefficient bounds, unlike a saturated
        # tanh intercept. The scalar families also get a bracketing grid.
        def constant_fun(co):
            q=base.astype(np.float64,copy=True)
            for j,v in enumerate(bb):q+=co[j]*v
            qc=np.clip(q,.001,10);err=qc-g;e=np.abs(err)/g;loss=e.mean(1);active=loss-ctx['raw_loss']-.02>0
            value=float(loss.mean()+harm_weight*np.maximum(loss-ctx['raw_loss']-.02,0).mean())
            weight=(1+harm_weight*active[:,None])/(n*m*g)
            if far_weight:value+=far_weight*float((e*far_pixel).sum());weight=weight+far_weight*far_pixel/g
            deriv=np.sign(err)*weight
            if mse_weight:value+=mse_weight*float(np.mean(err*err));deriv+=2*mse_weight*err/(n*m)
            deriv*=((q>.001)&(q<10))
            return value,np.asarray([np.sum(deriv*v) for v in bb])
        lo=mid-half;hi=mid+half
        if dims==1:
            grid=np.linspace(lo[0],hi[0],17);values=[constant_fun([v])[0] for v in grid];j=int(np.argmin(values))
            opt=minimize_scalar(lambda v:constant_fun([v])[0],bounds=(grid[max(0,j-1)],grid[min(len(grid)-1,j+1)]),
                                method='bounded',options=dict(xatol=1e-6,maxiter=maxiter))
            candidates=[(values[j],[float(grid[j])]),(float(opt.fun),[float(opt.x)])]
            objective,co=min(candidates,key=lambda v:v[0]);iterations=int(opt.nfev)
        else:
            opt=minimize(constant_fun,np.zeros(dims),jac=True,method='L-BFGS-B',bounds=list(zip(lo,hi)),
                         options=dict(maxiter=maxiter,ftol=2e-10,gtol=2e-6,maxls=30))
            zero=constant_fun(np.zeros(dims))[0];objective,co=(float(opt.fun),opt.x.tolist()) if opt.fun<=zero else (zero,[0.]*dims);iterations=int(opt.nit)
        model=dict(kind='fixed',family=family,coefficients=co,feature_set=None,requires_rgb=False)
        return model,dict(success=bool(opt.success),message=str(opt.message),iterations=iterations,
                          initial_objective=float(constant_fun([.95] if family=='strength' else np.zeros(dims))[0]),objective=objective,
                          regularization=0.,far_weight=far_weight,harm_weight=harm_weight,mse_weight=mse_weight,
                          solver='scalar bracketing + bounded refinement' if dims==1 else 'bounded coefficient L-BFGS-B')
    beta=np.zeros((z.shape[1],dims));beta[0]=np.arctanh(.90) if family=='strength' else 0.
    def fun(flat):
        bet=flat.reshape(z.shape[1],dims);activation=np.tanh(z@bet);c=mid+half*activation
        q=base.astype(np.float64,copy=True)
        for j,v in enumerate(bb):q+=c[:,j,None]*v
        qc=np.clip(q,.001,10);err=qc-g;absrel=np.abs(err)/g;loss=absrel.mean(1)
        active=loss-ctx['raw_loss']-.02>0
        value=float(loss.mean()+harm_weight*np.maximum(loss-ctx['raw_loss']-.02,0).mean())
        weight=(1+harm_weight*active[:,None])/(n*m*g)
        if far_weight:
            value+=far_weight*float((absrel*far_pixel).sum());weight=weight+far_weight*far_pixel/g
        deriv=np.sign(err)*weight
        if mse_weight:
            value+=mse_weight*float(np.mean(err*err));deriv+=2*mse_weight*err/(n*m)
        deriv*=((q>.001)&(q<10))
        dc=np.column_stack([np.sum(deriv*v,axis=1) for v in bb])
        grad=z.T@(dc*half*(1-activation*activation))
        value+=regularization*float(np.sum(bet[1:]*bet[1:]));grad[1:]+=2*regularization*bet[1:]
        return value,grad.ravel()
    initial=fun(beta.ravel())[0]
    opt=minimize(fun,beta.ravel(),jac=True,method='L-BFGS-B',bounds=[(-4,4)]*beta.size,
                 options=dict(maxiter=maxiter,ftol=2e-9,gtol=3e-6,maxls=25))
    chosen=opt.x if np.isfinite(opt.fun) and opt.fun<=initial+1e-9 else beta.ravel()
    model=dict(kind='conditioned',family=family,feature_set=feature_set,feature_indices=idx,mean=mu.tolist(),std=sd.tolist(),
               mid=mid.tolist(),half=half.tolist(),beta=chosen.reshape(z.shape[1],dims).tolist(),requires_rgb=feature_set=='rgb')
    info=dict(success=bool(opt.success),message=str(opt.message),iterations=int(opt.nit),initial_objective=initial,objective=float(fun(chosen)[0]),
              regularization=regularization,far_weight=far_weight,harm_weight=harm_weight,mse_weight=mse_weight)
    return model,info

def summary(ctx,model):
    loss,far,harm,_=evaluate(ctx,model['family'],predict_coefficients(model,ctx['x']))
    return dict(AbsRel=float(loss.mean()),far=float(np.nanmean(far)),harm=float(harm.mean()),objective=float(loss.mean()+.75*harm.mean()),
                improved=int(np.sum(loss<ctx['raw_loss'])),p95_change=float(np.quantile(loss-ctx['raw_loss'],.95)))

def monotone_bound(base,bound=.12):
    k=np.asarray(base['knots']);v=np.asarray(base['values']);near=k*np.clip((6-k)/4,0,1);far=k-near
    slopes=np.diff(v)/np.diff(k);budget=bound*(np.abs(np.diff(near)/np.diff(k))+np.abs(np.diff(far)/np.diff(k)))
    return float(np.min(slopes-budget))
