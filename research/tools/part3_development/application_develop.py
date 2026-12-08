"""Compare blur compositors at fixed depth/focus; development only."""
from dev_core import *
from focus_blur import prepare,composite,sigmoid_alpha,render
from scipy.ndimage import distance_transform_edt
import argparse

CONTROLS={'naive':dict(sampling='naive'),'protected_old':dict(sampling='old'),'soft_old':dict(sampling='g2')}
SPECS={**CONTROLS}
for gamma in [1,2,4]:
    for mode,kwargs in [('shift',dict(shift=.06)),('shift',dict(shift=.12)),('one_sided',dict(width=.12)),('one_sided',dict(width=.24)),('one_sided',dict(width=.48))]:
        name=f'g{gamma}_{mode}_{next(iter(kwargs.values()))}'
        SPECS[name]=dict(sampling='old' if gamma==1 else f'g{gamma}',matte=mode,**kwargs)
SPECS['g2_guided']=dict(sampling='g2',matte='one_sided',width=.24,guided=True)

def mean(array,mask):return float(np.mean(array[mask])) if mask.any() else None
def evaluate_all(image,p,g,focus,sigma,specs,keep=False):
    gammas=sorted({int(c.get('sampling','g2')[1:]) for c in specs.values() if c.get('sampling','g2').startswith('g')})
    colors,info=prepare(image,p,focus,sigma,gammas)
    valid=valid_gt(g);ev=np.zeros(g.shape,bool);ev[legacy.ROW_START:legacy.ROW_STOP,legacy.COL_START:legacy.COL_STOP]=True
    fg=valid&(g<=focus)&ev;back=valid&(g>focus+.12)
    band=cv2.dilate((valid&(g<=focus)).astype(np.uint8),np.ones((25,25),np.uint8)).astype(bool)&back&ev
    farback=valid&(g>focus+.75);interior=farback&(distance_transform_edt(farback)>12)&ev
    predicted_interior=(p>focus+.75)&(distance_transform_edt(p>focus+.75)>12)&ev
    G=lambda z:cv2.GaussianBlur(z,(0,0),sigma)
    fgmap=(valid&(g<=focus)).astype(np.float32);den=info['old_den'];bg=info['bg']
    oldattrib=G(fgmap*bg)/np.maximum(den,1e-4);oldattrib=np.where(den>.01,oldattrib,G(fgmap))
    attrib={'naive':G(fgmap),'old':oldattrib}
    for gamma,dd in info['gamma'].items():
        raw=G(fgmap*dd['weight'])/np.maximum(dd['den'],1e-8);b=dd['blend'];attrib[f'g{gamma}']=b*raw+(1-b)*oldattrib
    reference=render(image,np.maximum(g,.001),focus,sigma,dict(sampling='old'))
    gray0=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY);grad0=np.hypot(cv2.Sobel(gray0,cv2.CV_32F,1,0)/8,cv2.Sobel(gray0,cv2.CV_32F,0,1)/8)
    rows=[];images={};maps={}
    for name,config in specs.items():
        z,a=composite(image,p,focus,colors,info,config);change=np.mean(np.abs(z-image),2);err=np.mean(np.abs(z-reference),2)
        gray=cv2.cvtColor(z,cv2.COLOR_RGB2GRAY);grad=np.hypot(cv2.Sobel(gray,cv2.CV_32F,1,0)/8,cv2.Sobel(gray,cv2.CV_32F,0,1)/8)
        rows.append(dict(variant=name,sigma=sigma,focus=focus,foreground_RGB_change=mean(change,fg),
            foreground_clear_RGB_change=mean(change,fg&(p<=focus-.24)),foreground_wrong_depth_RGB_change=mean(change,fg&(p>focus+.24)),
            band_leak_attribution=mean((1-a)*attrib[config.get('sampling','g2')],band),reference_band_L1=mean(err,band),reference_all_L1=mean(err,valid&ev),
            far_background_gradient=mean(grad,interior),far_background_original_gradient=mean(grad0,interior),
            far_background_blur_weight=mean(1-a,interior),predicted_far_blur_weight=mean(1-a,predicted_interior),far_background_RGB_change=mean(change,interior),
            mean_blur_weight=float(np.mean(1-a)),foreground_pixels=int(fg.sum()),band_pixels=int(band.sum()),far_background_pixels=int(interior.sum())))
        if keep:images[name]=z;maps[name]=a
    return rows,images,maps

def summaries(rows):
    result={}
    for variant in sorted({r['variant'] for r in rows}):
        result[variant]={}
        for role in ['explore','other','all']:
            rr=[r for r in rows if r['variant']==variant and (role=='all' or r['role']==role)]
            if not rr:continue
            result[variant][role]={k:float(np.mean([r[k] for r in rr if r[k] is not None])) if any(r[k] is not None for r in rr) else None for k in rr[0] if k not in ['id','variant','role','sigma','focus']}
            result[variant][role]['cases']=len(rr)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='application-001');ap.add_argument('--full',action='store_true');ap.add_argument('--selection',type=Path);ap.add_argument('--refine',action='store_true');ap.add_argument('--boundary-protect',action='store_true');args=ap.parse_args()
    m=manifest();ids=m['development_ids'] if args.full else sorted(set(m['explore_ids']+m['check_ids']+m['extension_ids']))
    specs=SPECS
    if args.refine:
        specs=dict(CONTROLS)
        for gamma in [1,2,4]:
            for shift in [.06,.09,.12,.15,.18]:specs[f'g{gamma}_shift_{shift}']=dict(sampling='old' if gamma==1 else f'g{gamma}',matte='shift',shift=shift)
        specs['g2_guided_shift']=dict(sampling='g2',matte='shift',shift=.12,guided=True)
    if args.boundary_protect:
        specs=dict(CONTROLS)
        for gamma in [1,2,4]:
            for power in [1.,2.,4.]:
                for strength in [.5,1.]:specs[f'g{gamma}_boost_p{power}_s{strength}']=dict(sampling='old' if gamma==1 else f'g{gamma}',matte='foreground_boost',power=power,strength=strength)
    if args.selection:
        chosen=json.loads(args.selection.read_text(encoding='utf-8'));conf=chosen['config'];specs={**CONTROLS,'recommended':conf,
            'protection_only':dict(conf,sampling='old'),'sampling_only':dict(sampling=conf['sampling'])}
    folder,meta=start(args.name,'application',dict(ids=ids,specs=specs,sigma=[8,16],focus='35th percentile raw prediction, fixed across renderers',
        depth='unchanged original',selection='explore64 only; all images previously inspected development',reference='old compositor on GT geometry; NOT optical GT'))
    try:
        rows=[];timings=[]
        for n,(idx,rgb,g,p) in enumerate(nyu_rows(ids,True)):
            image=rgb.astype(np.float32)/255;focus=float(np.quantile(crop(p),.35));t=time.perf_counter()
            for sigma in [8,16]:
                rr,_,_=evaluate_all(image,p,g,focus,sigma,specs);rows.extend(dict(id=idx,role='explore' if idx in m['explore_ids'] else 'other',**r) for r in rr)
            timings.append(time.perf_counter()-t)
            if n%20==0:print(json.dumps(dict(done=n+1,total=len(ids),seconds_per_image=np.mean(timings))),flush=True)
        summary=summaries(rows);csvout(folder/'per_case.csv',rows)
        if not args.selection:
            base=summary['protected_old']['explore'];viable=[]
            for name,s in summary.items():
                if name in CONTROLS:continue
                v=s['explore']
                if v['foreground_RGB_change']<=base['foreground_RGB_change'] and v['band_leak_attribution']<base['band_leak_attribution'] and v['far_background_blur_weight']>=.98*base['far_background_blur_weight']:
                    viable.append(name)
            if args.boundary_protect:
                viable=[n for n in viable if summary[n]['explore']['reference_all_L1']<=base['reference_all_L1'] and summary[n]['explore']['reference_band_L1']<=base['reference_band_L1']]
                selected=min(viable,key=lambda n:summary[n]['explore']['band_leak_attribution']) if viable else 'protected_old'
                criteria='explore64: foreground RGB damage <=old, far blur >=98%old, both overall and boundary synthetic-reference L1 <=old, then min source leakage'
            elif args.refine:
                viable=[n for n in viable if summary[n]['explore']['reference_all_L1']<=base['reference_all_L1']]
                selected=min(viable,key=lambda n:summary[n]['explore']['band_leak_attribution']) if viable else 'protected_old'
                criteria='explore64 only: foreground <= old; far blur >=98%old; renderer-reference L1 <= old; then minimum foreground source-attribution. Reference L1 is a safeguard, not sole goal; inherently favors old operator.'
            else:
                selected=min(viable,key=lambda n:summary[n]['explore']['reference_all_L1']) if viable else 'soft_old'
                criteria='foreground <= old; leak < old; far blur >=98%old; then lowest old-reference L1 on explore64'
            dump(folder/'selection.json',dict(selected=selected,config=specs[selected],criteria=criteria,viable=viable))
        finish(folder,meta,dict(summary=summary,timing_median_seconds=float(np.median(timings)),
            limits='GT geometry reference and source-attribution proxy are renderer diagnostics, not real optical or human preference scores. Opacity changes are deliberate application design, not depth accuracy.'))
        print(json.dumps({k:v['all'] for k,v in summary.items()},indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
