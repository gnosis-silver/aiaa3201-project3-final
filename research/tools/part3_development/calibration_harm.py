"""Develop the mean-gain/image-harm tradeoff without new input features."""
from dev_core import *
from depth_curve import fit_curve,apply_map,sample_apply
from calibration_develop import FINE

def main():
    folder,meta=start('calibration-003','calibration',dict(question='reduce per-image harm tails while retaining mean and far-range gains',
        pixels_per_image=4096,bins=3200,harm_weights=[0,.1,.3,1.],harm_margin=.02,fit_far_tolerance=.015,
        outer_folds=5,hyperparameters='each fixed penalty reported; training only, not selected on outer labels'))
    try:
        m=manifest();ids=m['development_ids'];fold=np.array([m['fold_by_id'][str(i)] for i in ids]);rng=np.random.default_rng(SEED+1)
        ps=[];gs=[]
        for i,_,g,p in nyu_rows(ids):
            v=valid_gt(crop(g));pv=crop(p)[v];gv=crop(g)[v];ix=rng.choice(len(pv),4096,replace=len(pv)<4096);ps.append(pv[ix]);gs.append(gv[ix])
        ps=np.asarray(ps,float);gs=np.asarray(gs,float);np.savez_compressed(folder/'samples.npz',p=ps,g=gs,ids=ids,fold=fold)
        parameters={};optimization=[]
        for outer in range(5):
            train=fold!=outer;parameters[str(outer)]={}
            for weight in [0.,.1,.3,1.]:
                model,info=fit_curve(ps[train],gs[train],knots=FINE,tolerance=.015,smooth=.003,mse_weight=.015,bins=3200,harm_weight=weight)
                name=f'harm{weight}';parameters[str(outer)][name]=model;optimization.append(dict(fold=outer,weight=weight,**info))
                print(json.dumps(dict(fold=outer,weight=weight,info=info)),flush=True)
        records={}
        for n,(i,_,g,p) in enumerate(nyu_rows(ids)):
            f=int(fold[n])
            for name,model in parameters[str(f)].items():records.setdefault(name,[]).append(dict(id=i,fold=f,**metrics(apply_map(p,model),g)))
            if n%100==0:print(json.dumps(dict(evaluated=n+1)),flush=True)
        original=list(csv.DictReader((OUT/'calibration-002/baseline.csv').open()));base=np.array([float(r['AbsRel']) for r in original]);summaries={}
        for name,rr in records.items():
            s=summarize_rows(rr);delta=np.array([r['AbsRel'] for r in rr])-base
            s.update(improved_images=int((delta<0).sum()),p95_change=float(np.quantile(delta,.95)),worst_change=float(delta.max()),mean_harm_excess02=float(np.maximum(delta-.02,0).mean()))
            summaries[name]=s;csvout(folder/(name+'.csv'),rr)
        dump(folder/'optimization.json',optimization);finish(folder,meta,dict(summaries=summaries,parameters=parameters,all_development=True))
        print(json.dumps(summaries,indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
