"""Nested grouped selection of bounded corrections versus uniform shrinkage."""
from core import *

def fit_scale(p,g):
    x=(g/p).ravel();w=(p/g).ravel();order=np.argsort(x);n=np.searchsorted(np.cumsum(w[order]),w.sum()/2)
    return float(np.clip(x[order[min(n,len(order)-1)]],.65,1.35))

SPECS=[dict(family='uniform',strength=s) for s in [0,.25,.5,.75,1]]
SPECS += [dict(family='taper',strength=s,start=t,width=w) for t in [2.,3.,4.] for w in [2.,4.] for s in [.25,.5,.75,1.]]
TOLS=[0.,.03,.06]
def apply(p,a,spec):
    weight=spec['strength']
    if spec['family']=='taper':weight=weight*np.clip((spec['start']+spec['width']-p)/spec['width'],0,1)
    return (p*(1+(a-1)*weight)).astype(np.float32)
def good(a,spec):
    return bool(np.all(np.diff(apply(np.linspace(.001,20,10000),a,spec))>=-1e-6))
def losses(q,g):
    e=np.abs(np.clip(q,.001,10)-g)/g
    far=g>=4;n=far.sum(1);f=np.divide((e*far).sum(1),n,out=np.full(len(g),np.nan),where=n>0)
    return e.mean(1),f

def main():
    if '--dense' in sys.argv:
        SPECS[:]=[dict(family='uniform',strength=float(s)) for s in np.linspace(0,1,21)]+[s for s in SPECS if s['family']=='taper']
    m=manifest();ids=m['development_ids'];fold=np.array([m['fold_by_id'][str(i)] for i in ids]);rng=np.random.default_rng(SEED)
    folder,meta=start('calibration-002' if '--dense' in sys.argv else 'calibration-001','calibration',dict(pixels_per_image=1024,outer_folds=5,inner_grouped_selection=True,
        specs=SPECS,relative_far_error_tolerances=TOLS,objective='minimum overall AbsRel subject to far constraint on inner validation',
        old_development_previously_observed=True,GT_only_in_fitting_or_evaluation=True))
    try:
        ps=[];gs=[]
        for idx,_,g,p in nyu_rows(ids,False):
            v=mask(crop(g));a=crop(p)[v];b=crop(g)[v];ix=rng.choice(len(a),1024,replace=False)
            ps.append(a[ix]);gs.append(b[ix])
        ps=np.asarray(ps,dtype=np.float64);gs=np.asarray(gs,dtype=np.float64)
        np.savez_compressed(folder/'fitting_sample.npz',p=ps,g=gs,ids=ids,fold=fold)
        chosen={};params={};grids=[]
        for f in range(5):
            train=fold!=f;a=fit_scale(ps[train],gs[train]);validation=np.flatnonzero(train)
            innerloss=np.full((len(SPECS),len(ids)),np.nan);innerfar=innerloss.copy();inner_scales={}
            for inner in sorted(set(fold[train])):
                fit=train&(fold!=inner);val=train&(fold==inner)
                assert not set(fold[fit])&{f,inner}
                ai=fit_scale(ps[fit],gs[fit]);inner_scales[int(inner)]=ai
                for k,spec in enumerate(SPECS):
                    if good(ai,spec):
                        z=apply(ps[val],ai,spec);innerloss[k,val],innerfar[k,val]=losses(z,gs[val])
            means=np.nanmean(innerloss[:,validation],axis=1);fars=np.nanmean(innerfar[:,validation],axis=1);basefar=fars[0]
            params[str(f)]=dict(scale=a,inner_scales=inner_scales,selections={})
            for family in ['uniform','taper']:
                pool=[k for k,s in enumerate(SPECS) if s['family']==family or k==0]
                for tol in TOLS:
                    allowed=[k for k in pool if good(a,SPECS[k]) and np.isfinite(means[k]) and fars[k]<=basefar*(1+tol)+1e-12]
                    best=min(allowed,key=lambda k:means[k]);key=f'{family}_far{int(tol*100)}'
                    chosen[(f,key)]=SPECS[best];params[str(f)]['selections'][key]=dict(spec=SPECS[best],inner_AbsRel=means[best],inner_far=fars[best])
            for k,spec in enumerate(SPECS):
                total,far=losses(apply(ps[fold==f],a,spec),gs[fold==f])
                grids.append(dict(fold=f,spec=k,**spec,AbsRel=float(total.mean()),far_AbsRel=float(np.nanmean(far))))
            print(json.dumps(dict(stage='selected',fold=f,scale=a,selections=params[str(f)]['selections'])),flush=True)
        rec={}
        for n,(idx,_,g,p) in enumerate(nyu_rows(ids,False)):
            f=int(fold[n]);a=params[str(f)]['scale'];vv={'baseline':p,'ordinary_scale':(a*p).astype(np.float32)}
            for family in ['uniform','taper']:
                for tol in TOLS:
                    key=f'{family}_far{int(tol*100)}';vv[key]=apply(p,a,chosen[(f,key)])
            for name,q in vv.items():
                assert np.isfinite(q).all()
                rec.setdefault(name,[]).append(dict(id=idx,fold=f,**metrics(q,g)))
            if n%100==0:print(json.dumps(dict(stage='full_evaluation',done=n+1,total=795)),flush=True)
        summaries={}
        for name,rr in rec.items():
            s=aggregate(rr);s['by_fold']={f:aggregate([r for r in rr if r['fold']==f]) for f in range(5)}
            s['group_AbsRel']=group_summary(rr);summaries[name]=s;csvout(folder/(name+'.csv'),rr)
        expected=json.loads((old.BASELINE/'run.json').read_text())['summary']['AbsRel']
        assert abs(summaries['baseline']['AbsRel']-expected)<1e-8
        csvout(folder/'outer_sample_grid.csv',grids)
        finish(folder,meta,dict(summaries=summaries,parameters=params,baseline_reproduced=True,
            constraint_applies_to_inner_development_not_guaranteed_on_new_data=True,
            no_test_access=True,contribution_question='Does prediction-specific protection improve the tradeoff over uniform shrinkage?'))
        print(json.dumps({k:{x:s[x] for x in ['AbsRel','far_AbsRel','near_AbsRel','RMSE']} for k,s in summaries.items()},indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
