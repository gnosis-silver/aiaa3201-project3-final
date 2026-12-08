"""Core-supported blur against the already protected compositor, fixed focus."""
from core import *
from scipy.ndimage import distance_transform_edt
def mean(a,m):return float(np.mean(a[m])) if m.any() else None
def render(image,p,score,sigma,gt,soft=False,compact=False):
    focus=float(np.quantile(crop(p),.35));alpha=1/(1+np.exp(np.clip((p-focus)/.12,-30,30)));bg=1-alpha
    G=lambda a:cv2.GaussianBlur(a,(0,0),sigma)
    ordinary=G(image);den=G(bg);oldbg=G(image*bg[...,None])/np.maximum(den[...,None],1e-4)
    oldbg=np.where((den>.01)[...,None],oldbg,ordinary)
    safeimg=alpha[...,None]*image+bg[...,None]*oldbg
    vv={'naive':alpha[...,None]*image+bg[...,None]*ordinary,'protected_old':safeimg}
    supports={'naive':np.ones_like(bg),'protected_old':bg};blends={}
    fallbacks={'naive':np.zeros_like(bg,bool),'protected_old':den<=.01}
    distance=distance_transform_edt(p>focus+.12);ranks=rank(score)
    for radius,quant in ([] if compact else [(2,.75),(5,.75),(2,1.)]):
        name=f'core_r{radius}_q{quant}'
        core=(distance>=radius)&(ranks<=quant)
        weight=bg*core;d=G(weight)
        candidate=G(image*weight[...,None])/np.maximum(d[...,None],1e-4)
        fallback=d<=.02;candidate=np.where(fallback[...,None],oldbg,candidate)
        vv[name]=alpha[...,None]*image+bg[...,None]*candidate
        supports[name]=weight;fallbacks[name]=fallback
    if soft:
        for gamma,use_score in ([(2,False)] if compact else [(2,False),(4,False),(2,True)]):
            name=f'soft_g{gamma}_score{int(use_score)}'
            weight=bg**gamma
            if use_score:weight=weight*(1-.75*ranks)
            d=G(weight);candidate=G(image*weight[...,None])/np.maximum(d[...,None],1e-4)
            blend=np.clip(d/.1,0,1)
            candidate=blend[...,None]*candidate+(1-blend[...,None])*oldbg
            vv[name]=alpha[...,None]*image+bg[...,None]*candidate
            supports[name]=weight;fallbacks[name]=blend<1;blends[name]=blend
    v=mask(gt);gtfore=v&(gt<=focus);gtback=v&(gt>focus+.12)
    evalmask=np.zeros(p.shape,bool);evalmask[old.ROW_START:old.ROW_STOP,old.COL_START:old.COL_STOP]=True
    band=cv2.dilate(gtfore.astype(np.uint8),np.ones((25,25),np.uint8)).astype(bool)&gtback&evalmask
    fg=gtfore&evalmask;interior=gtback&(distance_transform_edt(gtback)>12)&evalmask
    # Reference uses supplied GT geometry and the OLD compositor; not optical ground truth.
    ga=1/(1+np.exp(np.clip((gt-focus)/.12,-30,30)));gb=1-ga;gd=G(gb)
    gbcolor=G(image*gb[...,None])/np.maximum(gd[...,None],1e-4)
    gbcolor=np.where((gd>.01)[...,None],gbcolor,ordinary);reference=ga[...,None]*image+gb[...,None]*gbcolor
    oldleak=bg*G(gtfore.astype(np.float32)*bg)/np.maximum(den,1e-4)
    oldleak=np.where(den>.01,oldleak,bg*G(gtfore.astype(np.float32)))
    rr=[]
    for name,z in vv.items():
        assert np.isfinite(z).all() and z.min()>-.001 and z.max()<1.001
        w=supports[name]
        if name=='naive':leak=bg*G(gtfore.astype(np.float32))
        elif name=='protected_old':leak=oldleak
        else:
            d=G(w);leak=bg*G(gtfore.astype(np.float32)*w)/np.maximum(d,1e-4)
            leak=blends[name]*leak+(1-blends[name])*oldleak if name in blends else np.where(fallbacks[name],oldleak,leak)
        gray=cv2.cvtColor(z.astype(np.float32),cv2.COLOR_RGB2GRAY)
        grad=np.hypot(cv2.Sobel(gray,cv2.CV_32F,1,0)/8,cv2.Sobel(gray,cv2.CV_32F,0,1)/8)
        rr.append(dict(variant=name,sigma=sigma,focus=focus,GT_band_pixels=int(band.sum()),
            kernel_foreground_leak=mean(leak,band),GT_foreground_RGB_change=mean(np.mean(np.abs(z-image),2),fg),
            GT_geometry_reference_band_L1=mean(np.mean(np.abs(z-reference),2),band),
            GT_geometry_reference_all_L1=mean(np.mean(np.abs(z-reference),2),v&evalmask),
            background_interior_gradient=mean(grad,interior),support_fraction=float(np.mean(w>.1)),
            fallback_fraction=float(np.mean(fallbacks[name])),change_from_old=float(np.mean(np.abs(z-safeimg)))))
    return vv,rr,reference
def main():
    soft='--soft' in sys.argv
    m=manifest();ids=m['explore_ids'][:8]+m['check_ids'][:8]+m['extension_ids'][:8]
    extension='--extension' in sys.argv
    if extension:
        original=set(ids);ids=sorted(set(m['explore_ids']+m['check_ids']+m['extension_ids'])-original);soft=True
    folder,meta=start('application-003' if extension else ('application-002' if soft else 'application-001'),'application',dict(ids=ids,sigma=[8,16],depth='unchanged original',soft_followup=soft,fixed_expansion=extension,
        fixed_core_rules=[[2,.75],[5,.75],[2,1]],fallback='existing protected compositor',no_GT_for_inference=True,
        reference_limit='GT-geometry rendering uses old compositor; synthetic diagnostic, not photographed defocus or independent perceptual quality'))
    try:
        rows=[]
        for idx,rgb,g,p in nyu_rows(ids):
            score=np.load(OLD/'gpu-002/arrays'/f'{idx:04d}.npz')['confidence'];image=rgb.astype(np.float32)/255
            focus=np.quantile(crop(p),.35)
            assert np.mean((p<=focus)!=((p*.9)<=(focus*.9)))<1e-5
            for sigma in [8,16]:
                vv,rr,reference=render(image,p,score,sigma,g,soft,extension)
                role='explore' if idx in m['explore_ids'] else ('check' if idx in m['check_ids'] else 'extension')
                rows += [dict(id=idx,role=role,**r) for r in rr]
                if sigma==16 and (not extension or idx in ids[:5]):
                    tiles=[label(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),f'ID{idx} RGB')]
                    for name,z in vv.items():
                        tiles.append(label(cv2.cvtColor(np.uint8(np.clip(z,0,1)*255),cv2.COLOR_RGB2BGR),name))
                    cv2.imwrite(str(folder/f'example_{idx:04d}.jpg'),np.hstack(tiles))
            print(json.dumps(dict(done=idx)),flush=True)
        csvout(folder/'per_case.csv',rows)
        summary={}
        for name in sorted({r['variant'] for r in rows}):
            summary[name]={}
            for role in ['explore','check','extension','all']:
                rs=[r for r in rows if r['variant']==name and (role=='all' or r['role']==role)]
                summary[name][role]={k:float(np.mean([r[k] for r in rs if r[k] is not None])) for k in rs[0] if isinstance(rs[0][k],(int,float)) and k not in ['id','sigma','focus']}
        finish(folder,meta,dict(summary=summary,all_rules_reported=True,
            limits=['kernel attribution favors support protection by design','GT-reference operator favors the old compositor, is not optical GT','visual/perceptual review still necessary'],
            scale_ordering_invariance_checked=True))
        print(json.dumps({k:v['all'] for k,v in summary.items()},indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
