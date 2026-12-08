"""Stereo anchors + relative monocular structure. Runtime uses no GT."""
from __future__ import annotations
import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt

def usable(d,calib):return np.isfinite(d)&(d>0)&(d+calib['doffs']>0)
def nearest_fill(d,mask):
    if not mask.any():raise ValueError('no usable stereo anchors')
    _,ix=distance_transform_edt(~mask,return_indices=True)
    return d[tuple(ix)].astype(np.float32)
def row_fill(d,valid):
    h,w=d.shape;ix=np.broadcast_to(np.arange(w),(h,w));left=np.maximum.accumulate(np.where(valid,ix,-1),1)
    right=np.minimum.accumulate(np.where(valid,ix,w)[:,::-1],1)[:,::-1]
    lv=np.take_along_axis(d,np.clip(left,0,w-1),1);rv=np.take_along_axis(d,np.clip(right,0,w-1),1)
    values=np.minimum(np.where(left>=0,lv,np.inf),np.where(right<w,rv,np.inf))
    return np.where(valid,d,np.where(np.isfinite(values),values,nearest_fill(d,valid))).astype(np.float32)

def robust_alignment(relative,d,anchors,calib,config):
    ys,xs=np.nonzero(anchors&np.isfinite(relative));count=len(ys)
    if count<100:return None,dict(status='insufficient_anchors',count=count)
    # Deterministic spatial decimation, same initial parity as previous implementation.
    parity=(ys%2==0)&(xs%2==0);ys=ys[parity];xs=xs[parity]
    if len(ys)<100:return None,dict(status='insufficient_decimated_anchors',count=len(ys))
    x=relative[ys,xs].astype(float);y=d[ys,xs].astype(float)
    center=float(np.median(x));scale=max(float(np.quantile(x,.9)-np.quantile(x,.1)),1e-6)
    if np.std(x)<1e-7:return None,dict(status='degenerate_relative',count=len(x))
    X=np.column_stack([(x-center)/scale,np.ones(len(x))]);base=np.ones(len(x))
    balance=config.get('balance',0.)
    if balance:
        h,w=d.shape;cell=(ys*6//h)*8+xs*8//w;cnt=np.bincount(cell,minlength=48)
        rank=np.searchsorted(np.quantile(x,np.linspace(0,1,9)),x,'right')-1;rank=np.clip(rank,0,7);rc=np.bincount(rank,minlength=8)
        base=(len(x)/np.maximum(cnt[cell],1)/48)**balance*(len(x)/np.maximum(rc[rank],1)/8)**balance
        base=np.clip(base,.2,5);base/=base.mean()
    weights=base.copy();beta=np.linalg.lstsq(X*np.sqrt(weights[:,None]),y*np.sqrt(weights),rcond=None)[0]
    for _ in range(config.get('iterations',12)):
        e=X@beta-y;s=max(float(np.median(np.abs(e))),.05)
        weights=base*np.minimum(1,config.get('huber',1.5)*s/np.maximum(np.abs(e),1e-8))
        updated=np.linalg.lstsq(X*np.sqrt(weights[:,None]),y*np.sqrt(weights),rcond=None)[0]
        if np.max(np.abs(updated-beta))<1e-7:beta=updated;break
        beta=updated
    if beta[0]<=0:return None,dict(status='nonpositive_slope',beta=beta.tolist(),count=len(x))
    pred=((relative-center)/scale*beta[0]+beta[1]).astype(np.float32)
    return pred,dict(status='fitted',count=len(x),x_center=center,x_scale=scale,beta=beta.tolist(),anchor_MAE=float(np.mean(np.abs(pred[ys,xs]-y))),balance=balance)

def propagate_residual(rgb,mono,d,anchors,config,checkpoints=None):
    """Edge-weighted diffusion of supported stereo-minus-mono residual.
    Numerator/denominator diffuse together; unsupported output falls back.
    Relative structure and RGB jointly suppress transport across surfaces.
    """
    h,w=d.shape;down=config.get('downsample',3);small=(int(np.ceil(w/down)),int(np.ceil(h/down)))
    resize=lambda x:cv2.resize(x,small,interpolation=cv2.INTER_AREA)
    res=d-mono;s=max(float(np.median(np.abs(res[anchors]))),.1) if anchors.any() else .1
    keep=anchors&(np.abs(res)<config.get('clip_mad',4)*s)
    den=resize(keep.astype(np.float32));num=resize(np.where(keep,res,0).astype(np.float32))
    guide=resize(mono);color=resize(rgb.astype(np.float32)/255)
    sigma_depth=config.get('depth_sigma',3.);sigma_color=config.get('color_sigma',.15)
    wx=np.exp(-np.abs(np.diff(guide,axis=1))/sigma_depth-np.mean(np.abs(np.diff(color,axis=1)),axis=2)/sigma_color).astype(np.float32)
    wy=np.exp(-np.abs(np.diff(guide,axis=0))/sigma_depth-np.mean(np.abs(np.diff(color,axis=0)),axis=2)/sigma_color).astype(np.float32)
    if config.get('method')=='gaussian':
        sigma=config.get('sigma',40.);num=cv2.GaussianBlur(num,(0,0),sigma);den=cv2.GaussianBlur(den,(0,0),sigma)
        residual=num/np.maximum(den,1e-7)*np.clip(den/config.get('support',.05),0,1)
        correction=cv2.resize(residual,(w,h),interpolation=cv2.INTER_LINEAR)
        correction=np.clip(correction,-config.get('clip_mad',4)*s,config.get('clip_mad',4)*s)
        return (mono+config.get('strength',1.)*correction).astype(np.float32),dict(method='gaussian',anchor_residual_MAD=s,accepted_anchors=int(keep.sum()))
    if config.get('method')=='screened':
        from scipy.sparse import diags,coo_matrix
        from scipy.sparse.linalg import cg,LinearOperator
        sh,sw=den.shape;index=np.arange(sh*sw).reshape(sh,sw);a=index[:,:-1].ravel();b=index[:,1:].ravel();c=index[:-1].ravel();e=index[1:].ravel()
        edge_w=np.r_[wx.ravel(),wx.ravel(),wy.ravel(),wy.ravel()]
        matrix=coo_matrix((-edge_w,(np.r_[a,b,c,e],np.r_[b,a,e,c])),shape=(sh*sw,sh*sw)).tocsr()
        degree=-np.asarray(matrix.sum(1)).ravel();screen=config.get('screen',.005);weight=config.get('anchor_weight',1.)
        diagonal=degree+weight*den.ravel()+screen;matrix=matrix+diags(diagonal)
        pre=LinearOperator(matrix.shape,matvec=lambda x:x/diagonal,dtype=np.float32)
        correction,status=cg(matrix,weight*num.ravel(),rtol=1e-5,atol=1e-6,maxiter=1000,M=pre)
        if status!=0 or not np.isfinite(correction).all():
            return mono.copy(),dict(status='screened_solver_fallback',solver_status=int(status))
        correction=cv2.resize(correction.reshape(sh,sw),(w,h),interpolation=cv2.INTER_LINEAR)
        correction=np.clip(correction,-config.get('clip_mad',4)*s,config.get('clip_mad',4)*s)
        return (mono+config.get('strength',1.)*correction).astype(np.float32),dict(method='screened',anchor_residual_MAD=s,accepted_anchors=int(keep.sum()),solver_status=int(status))
    def diffuse(z):
        delta=np.zeros_like(z);dx=wx*(z[:,1:]-z[:,:-1]);dy=wy*(z[1:]-z[:-1]);delta[:,:-1]+=dx;delta[:,1:]-=dx;delta[:-1]+=dy;delta[1:]-=dy
        return z+.2*delta
    fields={};wanted=set(checkpoints or [])
    for step in range(1,config.get('steps',40)+1):
        num=diffuse(num);den=diffuse(den)
        if step in wanted:
            z=num/np.maximum(den,1e-7)*np.clip(den/config.get('support',.05),0,1)
            fields[step]=np.clip(cv2.resize(z,(w,h),interpolation=cv2.INTER_LINEAR),-config.get('clip_mad',4)*s,config.get('clip_mad',4)*s)
    residual=num/np.maximum(den,1e-7);support=np.clip(den/config.get('support',.05),0,1)
    residual=cv2.resize(residual*support,(w,h),interpolation=cv2.INTER_LINEAR)
    # Limit changes by the anchor-derived residual distribution, never the GT.
    residual=np.clip(residual,-config.get('clip_mad',4)*s,config.get('clip_mad',4)*s)
    info=dict(anchor_residual_MAD=s,accepted_anchors=int(keep.sum()),supported_fraction=float(np.mean(support>.5)))
    if checkpoints is not None:info['fields']=fields
    return (mono+config.get('strength',1.)*residual).astype(np.float32),info

def complete(rgb,d,relative,trusted,calib,config):
    if d.ndim!=2 or relative.shape!=d.shape or trusted.shape!=d.shape or rgb.shape!=(*d.shape,3):raise ValueError('RGB, disparity, relative depth and trusted mask must have matching sizes')
    if not np.isfinite(relative).all():raise ValueError('relative monocular prediction must be finite')
    if not np.isfinite(rgb).all() or rgb.min()<0 or rgb.max()>255:raise ValueError('RGB must be in0-255')
    if not np.isfinite(calib['doffs']) or calib['ndisp']<=0:raise ValueError('invalid stereo calibration')
    valid=usable(d,calib);gradient=np.hypot(cv2.Sobel(d,cv2.CV_32F,1,0)/8,cv2.Sobel(d,cv2.CV_32F,0,1)/8)
    anchors=trusted&valid&(gradient<config.get('gradient',2.));mono,info=robust_alignment(relative,d,anchors,calib,config)
    if mono is None:
        if valid.any():mono=nearest_fill(d,valid)
        else:mono=np.full(d.shape,max(float(calib['ndisp'])/2,1),np.float32)
        info['fallback']='nearest_usable_stereo' if valid.any() else 'fixed_half_disparity_range'
    if config.get('residual') and anchors.sum()>=100:
        mono,rinfo=propagate_residual(rgb,mono,d,anchors,config['residual']);info['residual']=rinfo
    bad=~usable(mono,calib)
    if bad.any():
        if valid.any():fallback=nearest_fill(d,valid)
        else:fallback=np.full(d.shape,max(float(calib['ndisp'])/2,1),np.float32)
        mono=np.where(bad,fallback,mono)
    result=np.where(valid,d,mono).astype(np.float32)
    if not np.array_equal(result[valid],d[valid]):raise AssertionError('original valid stereo pixels changed')
    if not usable(result,calib).all():raise AssertionError('completion has invalid output')
    info.update(original_valid_unchanged=True,fallback_pixels=int(bad.sum()),coverage_all_pixels=1.)
    return result,info
