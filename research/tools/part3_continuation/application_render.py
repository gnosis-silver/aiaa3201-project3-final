"""Point-supported foreground and restricted background layers; inference has no GT.

The old005 color/opacity separation remains an explicit baseline. New support
uses the selected focus point, connected RGB/depth-compatible pixels, and a
bounded change. Layered sampling only changes a fringe with observed support.
"""
from __future__ import annotations
import cv2
import numpy as np

cv2.setNumThreads(2)
OLD_CONFIG = dict(kind='old005', tau=.12, old_strength=.5)
DEFAULT = dict(kind='subject', tau=.12, old_strength=.5, depth_width=.32,
               color_width=.20, reach=.28, protection=.65, sampling=.5,
               layer=False, layer_gap=.65, layer_strength=.5)


def region(a):
    return a[45:471,41:601] if a.shape[0]>=471 and a.shape[1]>=601 else a


def logistic(x):
    return (1/(1+np.exp(np.clip(x, -30, 30)))).astype(np.float32)


def mapped_values(values, model):
    x=np.asarray(model['knots'],np.float64); y=np.asarray(model['values'],np.float64)
    z=np.asarray(values,np.float64); q=np.interp(z,x,y)
    q=np.where(z>x[-1],y[-1]+(z-x[-1])*(y[-1]-y[-2])/(x[-1]-x[-2]),q)
    return np.clip(q,.001,10).astype(np.float32)


def reference_coordinate(depth, focus, curve=None):
    """Coordinate transition widths through a fixed monotone curve.

    Inverse-map coordinates preserve the raw sigmoid width exactly for a
    corresponding clicked point. A fixed metric focus still changes threshold.
    Values clipped at 10m cannot be uniquely inverted; this is reported.
    """
    if curve is None:return depth, float(focus), dict(coordinated=False,clipped_fraction=0.)
    x=np.asarray(curve['knots'],np.float64);y=np.asarray(curve['values'],np.float64)
    if np.any(np.diff(y)<=0):raise ValueError('strictly increasing calibration required')
    def inverse(z):
        z=np.asarray(z,np.float64);a=np.interp(z,y,x)
        return np.where(z>y[-1],x[-1]+(z-y[-1])*(x[-1]-x[-2])/(y[-1]-y[-2]),a)
    return inverse(depth).astype(np.float32),float(inverse(focus)),dict(
        coordinated=True,clipped_fraction=float(np.mean(depth>=10)),
        coordinate='inverse of fixed monotone map; clipped values not recoverable')


def choose_point(depth, focus=None):
    """Deterministic predicted-depth point, fixed before any GT inspection."""
    h,w=depth.shape;y0,y1=int(h*.22),int(h*.78);x0,x1=int(w*.22),int(w*.78)
    p=depth[y0:y1,x0:x1];target=float(np.quantile(region(depth),.35)) if focus is None else float(focus)
    mean=cv2.boxFilter(depth,-1,(7,7));var=np.maximum(cv2.boxFilter(depth*depth,-1,(7,7))-mean*mean,0)
    yy,xx=np.indices(p.shape,dtype=np.float32)
    cost=np.abs(p-target)/max(target,.25)+.15*np.sqrt(var[y0:y1,x0:x1])
    cost+=.12*((yy-p.shape[0]/2)**2/p.shape[0]**2+(xx-p.shape[1]/2)**2/p.shape[1]**2)
    y,x=np.unravel_index(np.argmin(cost),cost.shape)
    return int(x+x0),int(y+y0)


def connected_support(rgb, depth, point, config):
    """Bounded focus-component growth, rather than an all-image opacity change."""
    h,w=depth.shape;x,y=map(int,point)
    if not(0<=x<w and 0<=y<h):raise ValueError('focus point out of image')
    scale=min(1.,192/w);sw=max(8,int(round(w*scale)));sh=max(8,int(round(h*scale)))
    image=cv2.resize(rgb,(sw,sh),interpolation=cv2.INTER_AREA)
    z=cv2.resize(depth,(sw,sh),interpolation=cv2.INTER_AREA)
    sx=min(sw-1,int(x*sw/w));sy=min(sh-1,int(y*sh/h))
    yy,xx=np.indices((sh,sw),dtype=np.float32)
    dist=np.hypot((xx-sx)/sw,(yy-sy)/sh)
    lab=cv2.cvtColor(image,cv2.COLOR_RGB2LAB)/np.array([100.,128.,128.],np.float32)
    lab[:,:,1:]-=1
    seedpatch=lab[max(0,sy-2):sy+3,max(0,sx-2):sx+3]
    color=np.median(seedpatch.reshape(-1,3),axis=0)
    cd=np.sqrt(np.sum((lab-color)**2,axis=2))
    center=float(depth[y,x]);dw=float(config.get('depth_width',.32))
    dd=np.abs(z-center);cw=float(config.get('color_width',.2));reach=float(config.get('reach',.28))
    mode=config.get('support_mode','seed_color')
    if mode=='grabcut':
        # Local RGB appearance mixtures can span several object colors. The
        # focus core is trusted; outside the depth/radius envelope is fixed BG.
        # This is a CPU image graph cut, with no learned external model or GT.
        initial=(dd<=dw)&(cd<=cw*1.5)&(dist<=reach)
        mask=np.full((sh,sw),cv2.GC_PR_BGD,np.uint8);mask[initial]=cv2.GC_PR_FGD
        mask[(dist>reach)|(dd>dw*2.5)]=cv2.GC_BGD
        mask[(dist<=.018)&(dd<=dw*.35)]=cv2.GC_FGD;mask[sy,sx]=cv2.GC_FGD
        background_model=np.zeros((1,65),np.float64);foreground_model=np.zeros((1,65),np.float64)
        cv2.setRNGSeed(32011112)
        cv2.grabCut(np.uint8(np.clip(image,0,1)*255),mask,None,background_model,foreground_model,
            int(config.get('grabcut_iterations',2)),cv2.GC_INIT_WITH_MASK)
        compatible=np.isin(mask,[cv2.GC_FGD,cv2.GC_PR_FGD]).astype(np.uint8)
        _,labels=cv2.connectedComponents(compatible,8)
        region=(labels==labels[sy,sx]).astype(np.float32)
        confidence=np.clip((1.1-dd/(dw*1.5))*2,0,1)
    elif mode=='local_rgb':
        # Floating-range growth follows gradual appearance changes instead of
        # requiring every supported pixel to share the seed's absolute color.
        # Absolute depth/radius limits still prevent unrestricted propagation.
        allowed=(dd<=dw)&(dist<=reach)
        mask=np.ones((sh+2,sw+2),np.uint8)
        mask[1:-1,1:-1]=(~allowed).astype(np.uint8)
        mask[sy+1,sx+1]=0
        step=float(config.get('color_step',.06))
        cv2.floodFill(lab.copy(),mask,(sx,sy),(0.,0.,0.),
            (step,step,step),(step,step,step),
            4|cv2.FLOODFILL_MASK_ONLY|(255<<8))
        region=(mask[1:-1,1:-1]==255).astype(np.float32)
        confidence=np.clip((1.1-dd/dw)*2,0,1)
    elif mode in ['seed_color','seed_unconnected','depth_connected']:
        compatible=(dd<=dw)&(dist<=reach)
        if mode!='depth_connected':compatible &= cd<=cw
        # Bridge a one-cell texture gap but not a large unsupported region.
        compatible=cv2.morphologyEx(compatible.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        compatible[sy,sx]=1
        if mode=='seed_unconnected':region=compatible.astype(np.float32)
        else:
            _,labels=cv2.connectedComponents(compatible,8)
            region=(labels==labels[sy,sx]).astype(np.float32)
        confidence=np.clip((1.1-dd/dw)*2,0,1)
        if mode!='depth_connected':confidence=np.minimum(confidence,np.clip((1.1-cd/cw)*2,0,1))
    else:raise ValueError('unknown support mode: '+str(mode))
    confidence*=np.clip((reach-dist)/max(reach*.2,1e-3),0,1)
    support=region*confidence
    support[sy,sx]=1.
    support=cv2.GaussianBlur(support,(3,3),.65)
    support=cv2.resize(support,(w,h),interpolation=cv2.INTER_LINEAR)
    return np.clip(support,0,1),dict(subject_fraction=float(np.mean(support)),
        connected_fraction=float(np.mean(region)),point_depth=center,
        point_rgb=[float(v) for v in rgb[y,x]],support_definition='point + connected RGB/depth/radius support',support_mode=mode)


def prepare(rgb,depth,focus,sigma,config=None,point=None,curve=None):
    cfg=dict(DEFAULT);cfg.update(config or {})
    image=np.asarray(rgb,np.float32);p=np.asarray(depth,np.float32)
    if image.ndim!=3 or image.shape[2]!=3 or p.shape!=image.shape[:2]:raise ValueError('RGB/depth sizes differ')
    if not np.isfinite(image).all() or image.min()<0 or image.max()>1 or not np.isfinite(p).all() or p.min()<=0:raise ValueError('finite RGB[0,1] and positive depth required')
    if not np.isfinite(sigma) or not np.isfinite(focus) or sigma<=0 or focus<=0:raise ValueError('finite positive sigma/focus required')
    z,f,coordinate=reference_coordinate(p,focus,curve)
    a=logistic((z-f)/cfg['tau']);aold=np.clip(a+cfg['old_strength']*a*(1-a),0,1)
    if point is None:point=choose_point(z,f)
    kind=cfg['kind'];support=np.zeros(p.shape,np.float32);info={}
    if kind in ['subject','layered','depth_only']:
        if kind=='depth_only':
            center=float(z[point[1],point[0]])
            support=np.exp(-.5*((z-center)/cfg['depth_width'])**2).astype(np.float32)
            info=dict(subject_fraction=float(support.mean()),support_definition='depth-only control; no RGB or connectivity')
        else:support,info=connected_support(image,z,point,cfg)
    alpha=np.clip(aold+cfg.get('protection',0.)*support*(1-aold),0,1) if kind not in ['old005','simple'] else aold.copy()
    # Restrict foreground rescue to a predicted depth neighborhood of focus.
    if kind in ['subject','layered','depth_only']:
        gate=logistic((z-f-cfg['depth_width'])/max(cfg['depth_width']*.3,.03))
        alpha=aold+(alpha-aold)*gate
        budget=cfg.get('max_extra_opacity')
        if budget is not None:
            extra=alpha-aold;mass=float(region(extra).mean())
            scale=min(1.,float(budget)/max(mass,1e-8));alpha=aold+extra*scale
            info.update(extra_opacity_before_budget=mass,opacity_budget=float(budget),opacity_budget_scale=scale)
    bg=1-a
    weights=bg**2
    if kind in ['subject','layered']:
        weights=weights*(1-cfg.get('sampling',.5)*support)
    state=dict(rgb=image,depth=z,focus=f,sigma=float(sigma),config=cfg,point=tuple(point),
               alpha=alpha,old_alpha=aold,bg=bg,weights=weights,support=support,info=info,coordinate=coordinate)
    if kind=='layered' or cfg.get('layer',False):
        gap=float(cfg.get('layer_gap',.65));width=max(.12,gap*.25)
        low=logistic((z-(f+gap))/width);high=1-logistic((z-(f+2.5*gap))/width)
        mid=np.maximum(1-low-high,0);total=np.maximum(low+mid+high,1e-6)
        state['memberships']=[low/total,mid/total,high/total]
        # Only intervene near the supported/predicted foreground fringe.
        fringe=cv2.GaussianBlur(np.maximum(support,a),(0,0),max(sigma*.5,1))
        state['layer_gate']=np.clip(fringe*4,0,1)*cfg.get('layer_strength',.5)
    return state


def sample_color(values,state):
    """Linear observed-color operator; also usable for separate attribution."""
    v=np.asarray(values,np.float32);single=v.ndim==2
    if single:v=v[...,None]
    G=lambda x:cv2.GaussianBlur(x,(0,0),state['sigma'])
    # RGB and diagnostic attribution use the same linear operator. Reuse its
    # input-only denominators while keeping value-dependent numerators apart.
    cache=state.setdefault('_sampling_denominators',{})
    def denominator(key,weights):
        if key not in cache:cache[key]=G(weights)
        return cache[key]
    def blur(x):
        q=G(x)
        return q[...,None] if q.ndim==2 else q
    naive=blur(v);bg=state['bg'];den=denominator('bg',bg)
    old=blur(v*bg[...,None])/np.maximum(den[...,None],1e-4)
    old=np.where((den>.01)[...,None],old,naive)
    w=bg**2;den=denominator('bg2',w);base=blur(v*w[...,None])/np.maximum(den[...,None],1e-8)
    blend=np.clip(den/.1,0,1);base=base*blend[...,None]+old*(1-blend[...,None])
    if state['config']['kind'] in ['subject','layered'] and state['config'].get('sampling',.5)>0:
        w=state['weights'];den=denominator('subject',w);q=blur(v*w[...,None])/np.maximum(den[...,None],1e-8)
        blend=np.clip(den/.1,0,1);base=q*blend[...,None]+base*(1-blend[...,None])
    if 'memberships' in state:
        layered=np.zeros_like(base)
        for layer_index,membership in enumerate(state['memberships']):
            w=state['weights']*membership;den=denominator('layer'+str(layer_index),w)
            q=blur(v*w[...,None])/np.maximum(den[...,None],1e-8)
            blend=np.clip(den/.06,0,1)
            layered+=membership[...,None]*(q*blend[...,None]+base*(1-blend[...,None]))
        gate=state['layer_gate'][...,None];base=gate*layered+(1-gate)*base
    return base[...,0] if single else base


def render(rgb,depth,focus,sigma,config=None,point=None,curve=None,debug=False):
    state=prepare(rgb,depth,focus,sigma,config,point,curve)
    if state['config'].get('output_control') in ['matched_local','matched_simple']:
        result,state=matched_simple(state,state['config']['output_control']=='matched_local')
        return (result,state) if debug else result
    color=sample_color(state['rgb'],state);a=state['alpha']
    result=np.clip(a[...,None]*state['rgb']+(1-a[...,None])*color,0,1).astype(np.float32)
    return (result,state) if debug else result


def matched_simple(state,localized=False):
    """Old color with equal mean opacity: stronger global protection control.

    Matching is input-only on the fixed evaluation crop. No GT sets the mass.
    """
    a=state['old_alpha'];target=float(region(state['alpha']).mean());location=np.ones_like(a)
    if localized:
        # Strong simple click control: a smooth disk with the same soft area
        # as input-only support, followed by exact mean-opacity matching.
        yy,xx=np.indices(a.shape,dtype=np.float32);x,y=state['point']
        distance2=((xx-x)/a.shape[1])**2+((yy-y)/a.shape[0])**2
        area=float(state['support'].mean());left,right=.0001,2.
        for _ in range(16):
            sd=(left+right)/2;disk=np.exp(-.5*distance2/sd**2)
            if float(disk.mean())<area:left=sd
            else:right=sd
        location=np.exp(-.5*distance2/((left+right)/2)**2)
    increment=a*(1-a)*location
    lo,hi=0.,32.
    while float(region(np.clip(a+hi*increment,0,1)).mean())<target and hi<1048576:hi*=2
    for _ in range(18):
        s=(lo+hi)/2;q=np.clip(a+s*increment,0,1)
        if float(region(q).mean())<target:lo=s
        else:hi=s
    simple=dict(state);simple['config']=dict(state['config'],kind='old005',layer=False)
    simple.pop('memberships',None);simple.pop('layer_gate',None)
    simple['support']=location if localized else np.zeros_like(state['support'])
    simple['alpha']=np.clip(a+((lo+hi)/2)*increment,0,1)
    color=sample_color(simple['rgb'],simple)
    image=simple['alpha'][...,None]*simple['rgb']+(1-simple['alpha'][...,None])*color
    simple['info']=dict(matched_mean_alpha_target=target,extra_global_strength=(lo+hi)/2,
                        localized_Gaussian=bool(localized),subject_fraction=float(location.mean()) if localized else 0.,
                        soft_area_target=float(state['support'].mean()) if localized else None,
                        soft_area_error=float(location.mean()-state['support'].mean()) if localized else None,
                        support_definition='simple Gaussian disk matched to soft support area' if localized else 'global opacity boost',
                        alpha_matching_error=float(region(simple['alpha']).mean())-target)
    return np.clip(image,0,1).astype(np.float32),simple
