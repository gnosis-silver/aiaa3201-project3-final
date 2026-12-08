"""Deployable monotone distance maps and constrained equal-image fitting.
No data paths or ground truth are used in apply_map().
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize, LinearConstraint

def apply_map(depth, model):
    depth=np.asarray(depth,dtype=np.float32)
    if depth.ndim!=2 or not np.isfinite(depth).all() or depth.min()<=0:raise ValueError('finite positive 2D metric depth required')
    kind=model['kind']
    if kind=='identity':q=depth.copy()
    elif kind=='scale':q=depth*model['scale']
    elif kind=='power':q=model['scale']*3*np.power(np.maximum(depth,.001)/3,model['power'])
    elif kind=='piecewise_power':
        q=model['scale']*3*np.power(np.maximum(depth,.001)/3,np.where(depth<3,model['low'],model['high']))
    elif kind in ('uniform','taper'):
        weight=model['strength']
        if kind=='taper':weight=weight*np.clip((model['start']+model['width']-depth)/model['width'],0,1)
        q=depth*(1+(model['scale']-1)*weight)
    elif kind=='curve':
        x=np.asarray(model['knots']);y=np.asarray(model['values']);q=np.interp(depth,x,y)
        q=np.where(depth>x[-1],y[-1]+(depth-x[-1])*(y[-1]-y[-2])/(x[-1]-x[-2]),q)
    else:raise ValueError(kind)
    return np.clip(q,.001,10).astype(np.float32)

def sample_apply(p,model):return apply_map(np.asarray(p,dtype=np.float32),model).astype(np.float64)
def sample_losses(p,g,model):
    q=sample_apply(p,model);e=np.abs(q-g)/g;far=g>=4;n=far.sum(1)
    f=np.divide((e*far).sum(1),n,out=np.full(len(g),np.nan),where=n>0)
    return float(e.mean()),float(np.nanmean(f)),float(np.mean((q-g)**2))
def fit_scale(p,g):
    ratio=(g/p).ravel();weight=(p/g).ravel();order=np.argsort(ratio)
    n=np.searchsorted(np.cumsum(weight[order]),weight.sum()/2)
    return float(np.clip(ratio[order[min(n,len(order)-1)]],.65,1.35))

class BinnedAbsoluteLoss:
    """Weighted empirical CDFs give a convex distance-map fit cheaply.
    Only input p is rounded to bins; GT values and per-image weights are exact.
    Full sampled and full-resolution losses are always evaluated separately.
    """
    def __init__(self,p,g,far=False,bins=1600):
        n,m=p.shape;self.centers=np.linspace(0,20,bins+1);step=20/bins
        b=np.clip(np.rint(p/step).astype(int),0,bins)
        if far:
            select=g>=4;counts=select.sum(1);images=int((counts>0).sum())
            w=np.divide(np.ones_like(g),np.maximum(counts[:,None],1)*max(images,1))/g
        else:select=np.ones_like(g,bool);w=np.full_like(g,1/(n*m))/g
        bb=b[select];gg=g[select];ww=w[select];key=bb*32.+gg;ix=np.argsort(key)
        self.keys=key[ix];ww=ww[ix];gg=gg[ix]
        self.cw=np.r_[0.,np.cumsum(ww)];self.cg=np.r_[0.,np.cumsum(ww*gg)]
        starts=np.searchsorted(self.keys,np.arange(bins+1)*32,'left')
        ends=np.searchsorted(self.keys,np.arange(bins+1)*32+16,'left')
        self.start_w=self.cw[starts];self.start_g=self.cg[starts]
        self.total_w=self.cw[ends]-self.start_w;self.total_g=self.cg[ends]-self.start_g
        # Ordinary image-equal MSE weights, independent of relative-error weights.
        mw=np.full_like(g,1/(n*m));self.mw=np.bincount(b.ravel(),weights=mw.ravel(),minlength=bins+1)
        self.mg=np.bincount(b.ravel(),weights=(mw*g).ravel(),minlength=bins+1)
        self.mg2=float(np.mean(g*g))
    def evaluate(self,q):
        clipped=np.clip(q,.001,10);j=np.searchsorted(self.keys,np.arange(len(q))*32+clipped,'right')
        wl=self.cw[j]-self.start_w;gl=self.cg[j]-self.start_g
        loss=np.sum(clipped*(2*wl-self.total_w)-2*gl+self.total_g)
        grad=(2*wl-self.total_w)*((q>.001)&(q<10))
        return float(loss),grad
    def mse(self,q):
        z=np.clip(q,.001,10);return float(np.sum(z*z*self.mw-2*z*self.mg)+self.mg2),(2*z*self.mw-2*self.mg)*((q>.001)&(q<10))

def interpolation_matrix(x,knots):
    k=np.asarray(knots,float);seg=np.clip(np.searchsorted(k,x,'right')-1,0,len(k)-2)
    frac=(x-k[seg])/(k[seg+1]-k[seg]);a=np.zeros((len(x),len(k)))
    a[np.arange(len(x)),seg]=1-frac;a[np.arange(len(x)),seg+1]=frac;return a

def fit_curve(p,g,knots,tolerance=.03,smooth=.003,mse_weight=0.,bins=1600,harm_weight=0.,harm_margin=.02):
    overall=BinnedAbsoluteLoss(p,g,bins=bins);far=BinnedAbsoluteLoss(p,g,far=True,bins=bins)
    k=np.asarray(knots,float);a=interpolation_matrix(overall.centers,k);n=len(k)
    slope=np.zeros((n-1,n))
    for i in range(n-1):slope[i,i]=-1/(k[i+1]-k[i]);slope[i,i+1]=-slope[i,i]
    curvature=np.diff(slope,axis=0);basefar=far.evaluate(a@k)[0]
    hp=p[:,::max(p.shape[1]//256,1)];hg=g[:,::max(g.shape[1]//256,1)];segment=np.clip(np.searchsorted(k,hp,'right')-1,0,n-2)
    fraction=(hp-k[segment])/(k[segment+1]-k[segment]);rawloss=np.mean(np.abs(np.clip(hp,.001,10)-hg)/hg,axis=1)
    def fun(y):
        q=a@y;l,grad=overall.evaluate(q);r=curvature@y
        value=l+smooth*np.mean(r*r);jac=a.T@grad+2*smooth*curvature.T@r/len(r)
        if mse_weight:
            ml,mg=overall.mse(q);value+=mse_weight*ml;jac+=mse_weight*a.T@mg
        if harm_weight:
            pred=y[segment]*(1-fraction)+y[segment+1]*fraction;z=np.clip(pred,.001,10);e=z-hg
            losses=np.mean(np.abs(e)/hg,axis=1);excess=losses-rawloss-harm_margin;active=excess>0
            value+=harm_weight*np.maximum(excess,0).mean()
            derivative=harm_weight*np.sign(e)/hg*active[:,None]*((pred>.001)&(pred<10))/hp.size
            jac+=np.bincount(segment.ravel(),weights=(derivative*(1-fraction)).ravel(),minlength=n)
            jac+=np.bincount((segment+1).ravel(),weights=(derivative*fraction).ravel(),minlength=n)
        return value,jac
    def constraint(y):l,grad=far.evaluate(a@y);return basefar*(1+tolerance)-l
    def cj(y):return -a.T@far.evaluate(a@y)[1]
    constraints=[LinearConstraint(slope,.35,1.4),LinearConstraint(curvature,-.45,.45),{'type':'ineq','fun':constraint,'jac':cj}]
    bounds=[(0,0)]+[(.75*x,1.15*x) for x in k[1:]]
    opt=minimize(fun,k,method='SLSQP',jac=True,bounds=bounds,constraints=constraints,options=dict(maxiter=180,ftol=2e-10))
    y=opt.x;feasible=constraint(y)>=-2e-6 and np.min(slope@y)>=.35-1e-6 and np.max(slope@y)<=1.4+1e-6 and np.max(np.abs(curvature@y))<=.45+1e-6
    if not feasible:y=k.copy()
    model=dict(kind='curve',knots=k.tolist(),values=y.tolist(),tolerance=tolerance,smooth=smooth,mse_weight=mse_weight,harm_weight=harm_weight,harm_margin=harm_margin)
    info=dict(success=bool(opt.success),feasible=bool(feasible),message=str(opt.message),iterations=int(opt.nit),objective=float(fun(y)[0]),
              binned_far=far.evaluate(a@y)[0],binned_raw_far=basefar,sample_losses=sample_losses(p,g,model),bins=bins)
    return model,info
