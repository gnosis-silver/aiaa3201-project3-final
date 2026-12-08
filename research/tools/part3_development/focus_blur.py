"""Depth-aware blur with separate color sampling and opacity protection.

Inference-only module: accepts RGB, metric depth, focus and renderer settings.
All images are float RGB [0,1]. No GT or dataset identifier is accepted.
"""
from __future__ import annotations
import numpy as np
import cv2

def sigmoid_alpha(depth,focus,tau=.12):
    return (1/(1+np.exp(np.clip((depth-focus)/tau,-30,30)))).astype(np.float32)
def smoothstep(x):x=np.clip(x,0,1);return x*x*(3-2*x)
def guided_matte(rgb,depth,alpha,radius=4):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY);k=(2*radius+1,)*2
    box=lambda z:cv2.boxFilter(z,-1,k,borderType=cv2.BORDER_REFLECT)
    mi=box(gray);mp=box(alpha);var=np.maximum(box(gray*gray)-mi*mi,0)
    a=(box(gray*alpha)-mi*mp)/(var+.001);b=mp-a*mi
    refined=np.clip(box(a)*gray+box(b),0,1)
    depthvar=np.sqrt(np.maximum(box(depth*depth)-box(depth)**2,0))
    gate=np.clip(depthvar/.12,0,1)*np.clip(var/.003,0,1)
    return np.clip(alpha+(refined-alpha)*gate,0,1).astype(np.float32)
def validate(rgb,depth,focus,sigma):
    if rgb.ndim!=3 or rgb.shape[2]!=3 or depth.shape!=rgb.shape[:2]:raise ValueError('RGB/depth size mismatch')
    if not np.isfinite(rgb).all() or not np.isfinite(depth).all():raise ValueError('finite RGB and depth required')
    if rgb.min()<0 or rgb.max()>1 or np.min(depth)<=0:raise ValueError('RGB [0,1], positive metric depth required')
    if not np.isfinite(focus) or focus<=0 or not np.isfinite(sigma) or sigma<=0:raise ValueError('positive focus and sigma required')

def prepare(rgb,depth,focus,sigma,gammas=(2,)):
    rgb=np.asarray(rgb,np.float32);depth=np.asarray(depth,np.float32);validate(rgb,depth,focus,sigma)
    G=lambda z:cv2.GaussianBlur(z,(0,0),sigma)
    alpha=sigmoid_alpha(depth,focus);bg=1-alpha;ordinary=G(rgb);den=G(bg)
    old=G(rgb*bg[...,None])/np.maximum(den[...,None],1e-4)
    old=np.where((den>.01)[...,None],old,ordinary)
    colors={'naive':ordinary,'old':old};info={'alpha':alpha,'bg':bg,'old_den':den,'gamma':{}}
    for gamma in gammas:
        w=bg**gamma;d=G(w);z=G(rgb*w[...,None])/np.maximum(d[...,None],1e-8)
        blend=np.clip(d/.1,0,1);colors[f'g{gamma}']=blend[...,None]*z+(1-blend[...,None])*old
        info['gamma'][gamma]=dict(weight=w,den=d,blend=blend)
    return colors,info

def composite(rgb,depth,focus,colors,info,config):
    a=info['alpha']
    mode=config.get('matte','logistic')
    if mode=='shift':a=sigmoid_alpha(depth,focus+config['shift'])
    elif mode=='foreground_boost':a=np.clip(a+config['strength']*np.power(a,config['power'])*(1-a),0,1)
    elif mode=='one_sided':a=1-smoothstep((depth-focus)/config['width'])
    elif mode!='logistic':raise ValueError(mode)
    if config.get('guided',False):a=guided_matte(rgb,depth,a)
    sampling=config.get('sampling','g2')
    result=a[...,None]*rgb+(1-a[...,None])*colors[sampling]
    return np.clip(result,0,1).astype(np.float32),a

def render(rgb,depth,focus,sigma,config=None):
    if config is None:config=dict(sampling='g2',matte='foreground_boost',power=1.,strength=.5)
    sampling=config.get('sampling','g2');gammas=[int(sampling[1:])] if sampling.startswith('g') else []
    colors,info=prepare(rgb,depth,focus,sigma,gammas)
    return composite(rgb,depth,focus,colors,info,config)[0]
