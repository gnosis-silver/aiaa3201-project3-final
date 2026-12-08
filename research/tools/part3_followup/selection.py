"""Benefit prediction with nested grouped development checks, plus edge diagnostics."""
from core import *
from dav2_pilot import align
from scipy.ndimage import distance_transform_edt
CANDIDATES=['gray','flip','dav2']
FRACS=[.1,.25,.5,1.]
def prepare(rgb,p,score):
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    gp=np.hypot(cv2.Sobel(p,cv2.CV_32F,1,0)/8,cv2.Sobel(p,cv2.CV_32F,0,1)/8)
    gi=np.hypot(cv2.Sobel(gray,cv2.CV_32F,1,0)/8,cv2.Sobel(gray,cv2.CV_32F,0,1)/8)
    return gray,rank(score),np.clip(gp,0,2),gi
def features(p,q,prep):
    gray,r,gp,gi=prep;delta=np.log(np.maximum(q,.001)/np.maximum(p,.001));a=np.minimum(np.abs(delta),2)
    return np.stack([r,a,np.clip(delta,-2,2),np.log(np.maximum(p,.001)),gp,gi,r*a,gp*a,gi*a],axis=-1).astype(np.float32)
def candidates(idx,p,score,prep):
    a=np.load(OLD/'gpu-002/arrays'/f'{idx:04d}.npz');relative=np.load(OLD/'dav2-001/arrays'/f'{idx:04d}.npy')
    inv,_=align(relative,p,score,True)
    return dict(gray=guided(prep[0],p,3,.001),flip=2/(1/p+1/a['flip']),dav2=1/(.75/p+.25*inv))
def fit_rule(x,y,kind,lam=10):
    if kind=='ridge':
        mu=x.mean(0,dtype=np.float64);std=np.maximum(x.std(0,dtype=np.float64),1e-5)
        z=np.column_stack([np.ones(len(x)),(x-mu)/std]);reg=np.eye(z.shape[1])*lam;reg[0,0]=0
        beta=np.linalg.solve(z.T@z+reg,z.T@y)
        return dict(kind=kind,mu=mu,std=std,beta=beta,lam=lam)
    cuts=np.quantile(x[:,1],[.25,.5,.75]);b=np.minimum((x[:,0]*4).astype(int),3)*4+np.searchsorted(cuts,x[:,1])
    n=np.bincount(b,minlength=16);s=np.bincount(b,weights=y,minlength=16);values=(s+1000*y.mean())/(n+1000)
    return dict(kind='table',cuts=cuts,values=values)
def predict(model,x):
    shape=x.shape[:-1];a=x.reshape(-1,x.shape[-1])
    if model['kind']=='ridge':
        v=((a-model['mu'])/model['std'])@model['beta'][1:]+model['beta'][0]
    else:
        b=np.minimum((a[:,0]*4).astype(int),3)*4+np.searchsorted(model['cuts'],a[:,1]);v=model['values'][b]
    return v.reshape(shape)
def acceptance(score,fraction):
    if score.ndim==1:threshold=np.quantile(score,1-fraction)
    else:threshold=np.quantile(crop(score),1-fraction)
    return (score>0)&(score>=threshold)
def edge_diag(p,g):
    t=crop(g);a=crop(p);v=mask(t)
    gx=cv2.Sobel(t,cv2.CV_32F,1,0)/8;gy=cv2.Sobel(t,cv2.CV_32F,0,1)/8
    gtmag=np.hypot(gx,gy);pmag=np.hypot(cv2.Sobel(a,cv2.CV_32F,1,0)/8,cv2.Sobel(a,cv2.CV_32F,0,1)/8)
    ge=(gtmag>.1)&v;pe=pmag>.1;dist=distance_transform_edt(~pe)
    yy,xx=np.nonzero(ge);sub=np.arange(len(yy))[::8];yy=yy[sub];xx=xx[sub]
    nx=gx[yy,xx]/np.maximum(gtmag[yy,xx],1e-6);ny=gy[yy,xx]/np.maximum(gtmag[yy,xx],1e-6)
    sides=[]
    for sign in [-1,1]:
        xx2=np.clip(np.rint(xx+sign*6*nx).astype(int),0,a.shape[1]-1);yy2=np.clip(np.rint(yy+sign*6*ny).astype(int),0,a.shape[0]-1)
        sides.append(np.abs(a[yy2,xx2]-t[yy2,xx2])/np.maximum(t[yy2,xx2],.001)<.1)
    both=sides[0]&sides[1];near=dist[yy,xx]<=3
    return dict(GT_edge_pixels=int(ge.sum()),prediction_edge_within2_fraction=float(np.mean(dist[ge]<=2)) if ge.any() else None,
        prediction_edge_within5_fraction=float(np.mean(dist[ge]<=5)) if ge.any() else None,
        both_sides_within10pct_fraction=float(np.mean(both)) if len(yy) else None,
        near_edge_and_both_sides_good_fraction=float(np.mean(near&both)) if len(yy) else None,
        far_or_missing_edge_fraction=float(np.mean(dist[ge]>5)) if ge.any() else None)
def main():
    m=manifest();ids=sorted(set(m['explore_ids']+m['check_ids']+m['extension_ids']));fold=np.array([m['fold_by_id'][str(i)] for i in ids])
    folder,meta=start('selection-001','benefit_selection',dict(ids=ids,pixels_per_image=1024,candidates=CANDIDATES,
        rules=['ridge_lambda1_10_100','rank_disagreement_4x4_shrunk_table'],accept_fractions=FRACS,
        selection='nested grouped development; candidate/model/fraction only inner',score='estimated correction benefit, not original error probability'))
    try:
        rng=np.random.default_rng(SEED);xs={k:[] for k in CANDIDATES};ys={k:[] for k in CANDIDATES};bs=[];edges=[]
        for idx,rgb,g,p in nyu_rows(ids):
            score=np.load(OLD/'gpu-002/arrays'/f'{idx:04d}.npz')['confidence'];prep=prepare(rgb,p,score);vv=candidates(idx,p,score,prep)
            v=mask(crop(g));positions=np.flatnonzero(v);sel=rng.choice(positions,1024,replace=False);t=crop(g).ravel()[sel]
            bp=np.clip(crop(p).ravel()[sel],.001,10);be=np.abs(bp-t)/t;bs.append(be)
            for name,q in vv.items():
                xs[name].append(crop(features(p,q,prep)).reshape(-1,9)[sel])
                qe=np.abs(np.clip(crop(q).ravel()[sel],.001,10)-t)/t;ys[name].append(be-qe)
            edges.append(dict(id=idx,fold=m['fold_by_id'][str(idx)],**edge_diag(p,g)))
        xs={k:np.stack(v) for k,v in xs.items()};ys={k:np.stack(v) for k,v in ys.items()};bs=np.stack(bs)
        np.savez_compressed(folder/'training_samples.npz',ids=ids,fold=fold,baseline_error=bs,**{f'x_{k}':v for k,v in xs.items()},**{f'gain_{k}':v for k,v in ys.items()})
        csvout(folder/'boundary_per_image.csv',edges)
        models={};selected={};selection_logs={}
        configs=[('ridge',x) for x in [1,10,100]]+[('table',0)]
        for f in sorted(set(fold)):
            train=fold!=f;log={};candidate_costs={}
            for name in CANDIDATES:
                costs={}
                for kind,lam in configs:
                    oof=np.zeros_like(ys[name])
                    for inner in sorted(set(fold[train])):
                        fit=train&(fold!=inner);val=train&(fold==inner)
                        model=fit_rule(xs[name][fit].reshape(-1,9),ys[name][fit].ravel(),kind,lam)
                        oof[val]=predict(model,xs[name][val])
                    for frac in FRACS:
                        gains=[]
                        for n in np.flatnonzero(train):
                            accept=acceptance(oof[n],frac);gains.append(float(np.mean(accept*ys[name][n])))
                        costs[(kind,lam,frac)]=float(np.mean(gains))
                best=max(costs,key=costs.get);model=fit_rule(xs[name][train].reshape(-1,9),ys[name][train].ravel(),best[0],best[1])
                models[(int(f),name)]=(model,best[2]);candidate_costs[name]=costs[best]
                log[name]=dict(kind=best[0],lam=best[1],fraction=best[2],inner_predicted_actual_gain=costs[best],model=model,
                    all_config_gains={str(k):v for k,v in costs.items()})
            selected[int(f)]=max(candidate_costs,key=candidate_costs.get) if max(candidate_costs.values())>0 else 'none'
            selection_logs[str(f)]=dict(candidates=log,selected=selected[int(f)])
            print(json.dumps(dict(stage='fitted',fold=int(f),selected=selected[int(f)],inner_gains=candidate_costs)),flush=True)
        rec={};aux=[];oracle=[];example_ids=set(m['check_ids'][:3])
        for n,(idx,rgb,g,p) in enumerate(nyu_rows(ids)):
            f=int(fold[n]);score=np.load(OLD/'gpu-002/arrays'/f'{idx:04d}.npz')['confidence'];prep=prepare(rgb,p,score);vv=candidates(idx,p,score,prep)
            gt=crop(g);valid=mask(gt);base_err=np.abs(np.clip(crop(p),.001,10)-gt)/np.maximum(gt,.001)
            variants={'baseline':p};gated={};accepts={}
            for name,q in vv.items():
                model,frac=models[(f,name)];s=predict(model,features(p,q,prep));accept=acceptance(s,frac)
                z=np.where(accept,q,p);gated[name]=z;accepts[name]=accept
                variants['full_'+name]=q;variants['accept_'+name]=z
                qe=np.abs(np.clip(crop(q),.001,10)-gt)/np.maximum(gt,.001);gain=base_err-qe;aa=crop(accept)&valid
                oracle.append(dict(id=idx,candidate=name,oracle_AbsRel=float(np.mean(np.minimum(base_err[valid],qe[valid]))),
                    baseline_AbsRel=float(np.mean(base_err[valid])),beneficial_fraction=float(np.mean(gain[valid]>0)),
                    corrected_fraction=float(np.mean(aa[valid])),accepted_harm_fraction=float(np.mean(gain[aa]<0)) if aa.any() else None))
            choice=selected[f]
            if choice=='none':
                variants['selected']=p;variants['native_same_area']=p
                expected=float(np.mean(base_err[valid]));frac=0.;harm=None
            else:
                q=vv[choice];accept=accepts[choice];variants['selected']=gated[choice]
                # Matching area on inference crop without consulting GT.
                frac=float(np.mean(crop(accept)));threshold=np.quantile(crop(prep[1]),1-frac) if frac>0 else 2.
                native=prep[1]>=threshold;variants['native_same_area']=np.where(native,q,p)
                qe=np.abs(np.clip(crop(q),.001,10)-gt)/np.maximum(gt,.001)
                expected=float(np.mean(base_err[valid]+float(np.mean(crop(accept)[valid]))*(qe[valid]-base_err[valid])))
                am=crop(accept)&valid;harm=float(np.mean(qe[am]>base_err[am])) if am.any() else None
            aux.append(dict(id=idx,fold=f,candidate=choice,acceptance_fraction=frac,random_same_area_expected_AbsRel=expected,accepted_harm_fraction=harm))
            for name,q in variants.items():rec.setdefault(name,[]).append(dict(id=idx,fold=f,**local_metrics(q,g)))
            if idx in example_ids:
                qq=variants['selected'];err=np.abs(qq-g)/np.maximum(g,.001)
                tiles=[label(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),f'ID{idx} RGB'),label(color_depth(g),'GT'),label(color_depth(p),'raw'),label(color_depth(qq),'selected '+choice),
                       label(cv2.applyColorMap(np.uint8(np.clip(err,0,1)*255),cv2.COLORMAP_MAGMA),'selected AbsRel')]
                cv2.imwrite(str(folder/f'example_{idx:04d}.jpg'),np.hstack(tiles))
            if n%20==0:print(json.dumps(dict(stage='full_check',done=n+1,total=len(ids))),flush=True)
        summary={}
        for name,rr in rec.items():
            s=aggregate(rr);s['by_fold']={int(f):aggregate([r for r in rr if r['fold']==f]) for f in sorted(set(fold))}
            s['by_role']={role:aggregate([r for r in rr if r['id'] in m[role+'_ids']]) for role in ['explore','check','extension']}
            summary[name]=s;csvout(folder/(name+'.csv'),rr)
        csvout(folder/'oracle_diagnostic.csv',oracle);csvout(folder/'selection_control.csv',aux)
        edge_summary={k:float(np.mean([r[k] for r in edges if r[k] is not None])) for k in edges[0] if k not in ['id','fold']}
        finish(folder,meta,dict(summary=summary,fold_rules=selection_logs,oracle_auxiliary_only=True,
            random_same_area_expected_AbsRel=float(np.mean([r['random_same_area_expected_AbsRel'] for r in aux])),
            acceptance_fraction=float(np.mean([r['acceptance_fraction'] for r in aux])),boundary_diagnostic=edge_summary,
            boundary_limits='GT normal probes and thresholds diagnose, do not define a deployable boundary rule'))
        print(json.dumps(dict(metrics={k:v['AbsRel'] for k,v in summary.items()},boundary=edge_summary),indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
