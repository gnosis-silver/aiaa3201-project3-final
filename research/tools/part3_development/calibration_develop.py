"""Joint curve optimization, nested group selection, full795 development audit."""
from dev_core import *
from depth_curve import apply_map,fit_scale,fit_curve,sample_losses,sample_apply
import argparse

COARSE=[0,.75,1.5,2.5,4,6,10,20]
FINE=[0,.5,1,1.5,2,3,4,5,7,10,20]
SPECS=[dict(knots=k,smooth=s,mse_weight=w) for k in [COARSE,FINE] for s,w in [(.003,0.),(.02,0.),(.003,.015)]]
TOLS=[0.,.03,.06]
FIT_TOLS=[-.02,0.,.015,.03,.06]

def controls(p,g):
    scale=fit_scale(p,g);out={'identity':dict(kind='identity'),'ordinary_scale':dict(kind='scale',scale=scale)}
    for strength in np.linspace(0,1,21):out[f'uniform_{strength:.2f}']=dict(kind='uniform',scale=scale,strength=float(strength))
    for start in [2.,3.,4.]:
        for width in [2.,4.]:
            for s in [.25,.5,.75,1.]:out[f'taper_{start}_{width}_{s}']=dict(kind='taper',scale=scale,strength=s,start=start,width=width)
    power=[]
    for exponent in np.linspace(.8,1.2,17):
        transformed=3*np.power(np.maximum(p,.001)/3,exponent);model=dict(kind='power',scale=fit_scale(transformed,g),power=float(exponent))
        power.append((sample_losses(p,g,model)[0],model))
    out['power']=min(power,key=lambda z:z[0])[1]
    piece=[]
    for lo in [.9,1.,1.1]:
        for hi in [.9,1.,1.1]:
            transformed=3*np.power(np.maximum(p,.001)/3,np.where(p<3,lo,hi));model=dict(kind='piecewise_power',scale=fit_scale(transformed,g),low=lo,high=hi)
            piece.append((sample_losses(p,g,model)[0],model))
    out['piecewise']=min(piece,key=lambda z:z[0])[1];return out

def choose(scores,pool,tol):
    base=scores['identity'][1];allowed=[n for n in pool if scores[n][1]<=base*(1+tol)+1e-9]
    return min(allowed,key=lambda n:scores[n][0]) if allowed else 'identity'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='calibration-001');ap.add_argument('--pixels',type=int,default=2048);args=ap.parse_args()
    folder,meta=start(args.name,'calibration',dict(pixels_per_image=args.pixels,fit_input_bins=1600,outer=5,inner=4,specs=SPECS,tolerances=TOLS,fit_tolerances=FIT_TOLS,
        equal_image_weight=True,ID451_unchanged=True,primary_tolerance=.03,secondary_MSE_regularizer=True,GT_used_for_fitting=True))
    try:
        m=manifest();ids=m['development_ids'];fold=np.array([m['fold_by_id'][str(i)] for i in ids]);rng=np.random.default_rng(SEED)
        ps=[];gs=[]
        for i,_,g,p in nyu_rows(ids):
            v=valid_gt(crop(g));a=crop(p)[v];b=crop(g)[v];ix=rng.choice(len(a),args.pixels,replace=len(a)<args.pixels);ps.append(a[ix]);gs.append(b[ix])
        ps=np.asarray(ps,dtype=float);gs=np.asarray(gs,dtype=float);np.savez_compressed(folder/'samples.npz',p=ps,g=gs,ids=ids,fold=fold)
        parameters={};optimization=[];inner_scores=[]
        for outer in range(5):
            train=fold!=outer;scores={}
            for inner in sorted(set(fold[train])):
                fit=train&(fold!=inner);val=train&(fold==inner);n=int(val.sum());c=controls(ps[fit],gs[fit])
                for tol in FIT_TOLS:
                    for j,spec in enumerate(SPECS):
                        model,info=fit_curve(ps[fit],gs[fit],tolerance=tol,**spec);name=f'curve{j}_tol{tol}'
                        c[name]=model;optimization.append(dict(outer=outer,inner=int(inner),candidate=name,**info))
                for name,model in c.items():
                    losses=sample_losses(ps[val],gs[val],model);nf=int((gs[val]>=4).any(1).sum());scores.setdefault(name,[]).append((n,nf,losses))
                print(json.dumps(dict(stage='inner_fit',outer=outer,inner=int(inner))),flush=True)
            averaged={k:np.array([np.average([v[j] for _,_,v in vv],weights=[nf if j==1 else n for n,nf,_ in vv]) for j in range(3)]) for k,vv in scores.items()}
            selected={}
            for tol in TOLS:
                for family in ['uniform','taper','curve']:
                    pool=['identity']+[name for name in averaged if name.startswith(family)]
                    name=choose(averaged,pool,tol);selected[f'{family}_far{int(tol*100)}']=name
            fitted=controls(ps[train],gs[train]);models={'baseline':dict(kind='identity'),'ordinary_scale':fitted['ordinary_scale'],'power':fitted['power'],'piecewise':fitted['piecewise']}
            for label,name in selected.items():
                if name.startswith('curve'):
                    j=int(name.split('_')[0][5:]);tol=float(name.split('tol')[-1]);model,info=fit_curve(ps[train],gs[train],tolerance=tol,**SPECS[j])
                    optimization.append(dict(outer=outer,inner='refit',candidate=name,**info))
                else:model=fitted[name]
                models[label]=model
            parameters[str(outer)]=dict(models=models,selected=selected,inner_scores=averaged)
            dump(folder/'parameters_partial.json',parameters)
            inner_scores.extend(dict(outer=outer,candidate=name,AbsRel=v[0],far_AbsRel=v[1],MSE=v[2]) for name,v in averaged.items())
            print(json.dumps(dict(stage='outer_ready',outer=outer,selected=selected)),flush=True)
        records={}
        for n,(i,_,g,p) in enumerate(nyu_rows(ids)):
            f=int(fold[n])
            for name,model in parameters[str(f)]['models'].items():
                q=apply_map(p,model);records.setdefault(name,[]).append(dict(id=i,fold=f,**metrics(q,g)))
            if n%100==0:print(json.dumps(dict(stage='full795_evaluation',done=n+1)),flush=True)
        base=np.array([r['AbsRel'] for r in records['baseline']]);summaries={}
        for name,rr in records.items():
            s=summarize_rows(rr);delta=np.array([r['AbsRel'] for r in rr])-base;s.update(improved_images=int((delta<0).sum()),worsened_images=int((delta>0).sum()),p95_change=float(np.quantile(delta,.95)),worst_change=float(delta.max()))
            summaries[name]=s;csvout(folder/(name+'.csv'),rr)
        expected=json.loads((legacy.BASELINE/'run.json').read_text(encoding='utf-8'))['summary']['AbsRel'];assert abs(summaries['baseline']['AbsRel']-expected)<1e-8
        csvout(folder/'inner_scores.csv',inner_scores);dump(folder/'optimization.json',optimization)
        finish(folder,meta,dict(summaries=summaries,parameters=parameters,baseline_exact_reproduction=True,fit_approximation='Prediction values quantized for convex fitting; evaluation unquantized.',
            limits='Repeatedly inspected development, not untouched test; far constraint applies to development training/selection, no per-image or new-data guarantee.'))
        print(json.dumps({k:{x:v[x] for x in ['AbsRel','far_AbsRel','RMSE','delta1']} for k,v in summaries.items()},indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
