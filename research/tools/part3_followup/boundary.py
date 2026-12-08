"""Boundary profile diagnosis and two fixed input-only narrow-band candidates."""
from core import *
from scipy.ndimage import distance_transform_edt
def profiles(p,g):
    t=crop(g);a=crop(p);gx=cv2.Sobel(t,cv2.CV_32F,1,0)/8;gy=cv2.Sobel(t,cv2.CV_32F,0,1)/8;mag=np.hypot(gx,gy)
    yy,xx=np.nonzero((mag>.1)&mask(t));yy=yy[::12];xx=xx[::12]
    inside=(xx>=12)&(xx<a.shape[1]-12)&(yy>=12)&(yy<a.shape[0]-12);xx=xx[inside];yy=yy[inside]
    if not len(xx):return {}
    nx=gx[yy,xx]/mag[yy,xx];ny=gy[yy,xx]/mag[yy,xx];offset=np.arange(-10,11)
    mx=(xx[:,None]+nx[:,None]*offset).astype(np.float32);my=(yy[:,None]+ny[:,None]*offset).astype(np.float32)
    pp=cv2.remap(a,mx,my,cv2.INTER_LINEAR);gg=cv2.remap(t,mx,my,cv2.INTER_LINEAR)
    pg=np.abs(np.diff(pp,axis=1));tg=np.abs(np.diff(gg,axis=1))
    pi=pg.argmax(1);ti=tg.argmax(1);shift=np.abs(pi-ti)
    pw=np.sum(pg>=.5*pg.max(1)[:,None],1);tw=np.sum(tg>=.5*tg.max(1)[:,None],1)
    endpoints=(np.abs(pp[:,0]-gg[:,0])/np.maximum(gg[:,0],.001)<.1)&(np.abs(pp[:,-1]-gg[:,-1])/np.maximum(gg[:,-1],.001)<.1)
    return dict(profile_count=len(xx),largest_gradient_offset_mean_px=float(shift.mean()),
        gradient_peak_within2_fraction=float(np.mean(shift<=2)),predicted_halfmax_support_mean=float(pw.mean()),
        GT_halfmax_support_mean=float(tw.mean()),predicted_transition_wider_by2_fraction=float(np.mean(pw>=tw+2)),
        endpoints_both_within10pct_fraction=float(endpoints.mean()),
        aligned_good_endpoints_broader_fraction=float(np.mean(endpoints&(shift<=2)&(pw>=tw+2))))
def main():
    m=manifest();ids=sorted(set(m['explore_ids']+m['check_ids']+m['extension_ids']))
    folder,meta=start('boundary-001','boundary_diagnostic',dict(ids=ids,candidates='fixed narrow bands RGB+predicted edge, rank optional',
        definition='prediction gradient>.1m/px within3px, RGB gradient>.02, guided candidate r3 eps.001; optional score percentile<.75',
        profile='GT gradient normals only diagnostic; 21 samples -10..10, halfmax support may include multiple edges'))
    try:
        rec={};profs=[];coverage=[]
        for idx,rgb,g,p in nyu_rows(ids):
            gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
            pg=np.hypot(cv2.Sobel(p,cv2.CV_32F,1,0)/8,cv2.Sobel(p,cv2.CV_32F,0,1)/8)
            rg=np.hypot(cv2.Sobel(gray,cv2.CV_32F,1,0)/8,cv2.Sobel(gray,cv2.CV_32F,0,1)/8)
            band=cv2.dilate((pg>.1).astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)&(rg>.02)
            q=guided(gray,p,3,.001);score=np.load(OLD/'gpu-002/arrays'/f'{idx:04d}.npz')['confidence'];r=rank(score)
            vv={'baseline':p,'full_guided':q,'narrow':np.where(band,q,p),'narrow_rank':np.where(band&(r<.75),q,p)}
            for name,z in vv.items():rec.setdefault(name,[]).append(dict(id=idx,fold=m['fold_by_id'][str(idx)],**local_metrics(z,g)))
            pp=profiles(p,g)
            if pp:profs.append(dict(id=idx,**pp))
            coverage.append(dict(id=idx,narrow_fraction=float(np.mean(crop(band))),rank_narrow_fraction=float(np.mean(crop(band&(r<.75))))))
        summary={}
        for name,rr in rec.items():
            s=aggregate(rr)
            for k in ['edge_AbsRel','interior_AbsRel']:s[k]=float(np.mean([r[k] for r in rr if r[k] is not None]))
            s['by_role']={role:aggregate([r for r in rr if r['id'] in m[role+'_ids']]) for role in ['explore','check','extension']}
            summary[name]=s;csvout(folder/(name+'.csv'),rr)
        csvout(folder/'profiles.csv',profs);csvout(folder/'processing_coverage.csv',coverage)
        ps={k:float(np.mean([r[k] for r in profs])) for k in profs[0] if k!='id'}
        finish(folder,meta,dict(summary=summary,profile_summary=ps,profile_limits='not clean single-edge width; GT filled geometry can differ from RGB; not causal category labels'))
        print(json.dumps(dict(summary={k:{x:s[x] for x in ['AbsRel','edge_AbsRel']} for k,s in summary.items()},profiles=ps),indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
