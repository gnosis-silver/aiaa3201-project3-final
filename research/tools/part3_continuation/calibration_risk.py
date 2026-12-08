"""Inner-selected coefficient shrinkage for the already nested joint procedure.

The profile is a development refinement. Its risk budget is measured against
004 inside training partitions; no outer image score selects a shrink amount.
"""
from __future__ import annotations
from core import *
from calibration_models import *
sys.path.insert(0,str(Path(__file__).resolve().parent))
from calibration_develop import samples,ctx_for,BASE_RUN,FEATURE_RUN,log
import argparse,copy

SHRINKS=[0.,.125,.25,.375,.5,.625,.75,.875,1.]
PROFILES={'risk_strict':1.,'risk_balanced':1.15}

def describe(rows,raw,old):
    s=previous.summarize_rows(rows);loss=np.asarray([r['AbsRel'] for r in rows]);delta=loss-raw
    s.update(improved_images=int((delta<0).sum()),worsened_images=int((delta>0).sum()),p95_change=float(np.quantile(delta,.95)),worst_change=float(delta.max()),
             mean_harm_excess02=float(np.maximum(delta-.02,0).mean()),mean_delta_vs004=float((loss-old).mean()),
             selection_objective=float(loss.mean()+.75*np.maximum(delta-.02,0).mean()))
    return s

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--name',required=True)
    ap.add_argument('--strict-only',action='store_true',help='continue only the strict risk procedure; no relaxed profile or half-strength diagnostic');a=ap.parse_args()
    profiles={'risk_strict':PROFILES['risk_strict']} if a.strict_only else PROFILES
    source=OUT/a.source;srcmeta=json.loads((source/'run.json').read_text(encoding='utf-8'));srcresult=json.loads((source/'result.json').read_text(encoding='utf-8'))
    params=json.loads((source/'parameters.json').read_text(encoding='utf-8'));pixels=srcmeta['config']['pixels'];maxiter=srcmeta['config']['maxiter']
    folder,meta=start(a.name,'calibration',dict(source=a.source,source_result_sha256=sha(source/'result.json'),pixels=pixels,maxiter=maxiter,
        families=['baseline','joint_common','joint_adaptive'],shrink_grid=SHRINKS,profiles=profiles,strict_only=a.strict_only,
        inner_constraint='mean positive increase over raw beyond .02 <= profile ratio * 004; far <= raw*1.03',
        inner_objective='AbsRel + .75 * mean positive increase beyond .02',outer_scores_used_to_choose_shrink=False,
        evidence=('continued repeated development; strict budget continuation only, selected-source hyperparameters fixed' if a.strict_only else
            'continued repeated development; fixed-grid half-strength is a descriptive mechanism diagnostic')))
    try:
        ids,fold,p,g=samples(pixels)
        with np.load(OUT/FEATURE_RUN/'features.npz',allow_pickle=False) as arr:x=arr['x']
        bm=json.loads((OUT/BASE_RUN/'result.json').read_text(encoding='utf-8'));allrows=[];fitlogs=[];choices={};model_sets={}
        for outer in [0,1,2,3,4,'all']:
            excluded=() if outer=='all' else (outer,);key=str(outer)
            available=params['deployment'] if outer=='all' else params['outer'][key]
            parts={(name,sh):[] for name in ['joint_common','joint_adaptive'] for sh in SHRINKS};base_parts=[]
            for inner in range(5):
                if inner in excluded:continue
                train=ctx_for(tuple(sorted((*excluded,inner))),ids,fold,p,g,x,bm['models'])
                val=ctx_for(excluded,ids,fold,p,g,x,bm['models'],validation=inner)
                base_loss=np.mean(np.abs(val['base']-val['g'])/val['g'],1)
                base_parts.append(dict(loss=base_loss,harm=np.maximum(base_loss-val['raw_loss']-.02,0),rawfar=val['raw_far'],rawloss=val['raw_loss']))
                for name in ['joint_common','joint_adaptive']:
                    cfg=srcresult['configs'][available[name]['selected']['candidate']]
                    mm,info=fit(train,maxiter=maxiter,**cfg);co=predict_coefficients(mm,val['x'])
                    fitlogs.append(dict(outer=key,inner=inner,method=name,**info))
                    for sh in SHRINKS:
                        loss,far,harm,_=evaluate(val,'joint',co*sh)
                        parts[(name,sh)].append(dict(loss=loss,far=far,harm=harm))
                log(folder,dict(stage='inner_risk',outer=key,inner=inner))
            base_harm=float(np.concatenate([v['harm'] for v in base_parts]).mean())
            far_limit=float(np.nanmean(np.concatenate([v['rawfar'] for v in base_parts]))*1.03);rows=[]
            for (name,sh),vv in parts.items():
                loss=np.concatenate([v['loss'] for v in vv]);far=np.concatenate([v['far'] for v in vv]);harm=np.concatenate([v['harm'] for v in vv])
                rows.append(dict(outer=key,method=name,shrink=sh,AbsRel=float(loss.mean()),far=float(np.nanmean(far)),harm=float(harm.mean()),
                    objective=float(loss.mean()+.75*harm.mean()),base004_harm=base_harm,raw_far_limit=far_limit))
            raw_loss=float(np.concatenate([v['rawloss'] for v in base_parts]).mean())
            rows.append(dict(outer=key,method='baseline',shrink=0.,AbsRel=raw_loss,
                far=float(np.nanmean(np.concatenate([v['rawfar'] for v in base_parts]))),harm=0.,objective=raw_loss,
                base004_harm=base_harm,raw_far_limit=far_limit))
            choices[key]={};model_sets[key]={}
            for profile,ratio in profiles.items():
                allowed=[r for r in rows if r['harm']<=base_harm*ratio+1e-8 and r['far']<=far_limit]
                assert allowed,'raw prediction is always a feasible inner fallback'
                choice=min(allowed,key=lambda r:r['objective']);choices[key][profile]=choice
                if choice['method']=='baseline':
                    model=dict(kind='fixed',family='strength',coefficients=[0.],base=available['joint_adaptive']['model']['base'],requires_rgb=False)
                else:
                    model=copy.deepcopy(available[choice['method']]['model']);model['coefficient_shrink']=choice['shrink']
                model_sets[key][profile]=model
            if not a.strict_only:
                diagnostic=copy.deepcopy(available['joint_adaptive']['model']);diagnostic['coefficient_shrink']=.5;model_sets[key]['joint_half_diagnostic']=diagnostic
            allrows+=rows;dump(folder/'inner_choices_partial.json',choices);csvout(folder/'inner_risk_candidates.csv',allrows);dump(folder/'fit_logs.json',fitlogs)
            log(folder,dict(stage='risk_outer_complete',outer=key,choices=choices[key]))
        records={name:[] for name in ['baseline','004',*model_sets['all']]};co_rows=[]
        for n,(idx,rgb,gt,pred) in enumerate(nyu_rows(ids,rgb=True)):
            f=str(int(fold[n]));xx=features(pred,rgb)
            for name in records:
                if name=='baseline':q=pred
                elif name=='004':q=np.clip(curve_raw(pred,bm['models'][f]),.001,10)
                else:
                    model=model_sets[f][name];q=apply(pred,model,rgb,xx);co=coefficient(model,xx)
                    co_rows.append(dict(id=int(idx),fold=int(f),method=name,coefficients=json.dumps(co.tolist())))
                records[name].append(dict(id=int(idx),fold=int(f),**metrics(q,gt)))
            if n%100==0:log(folder,dict(stage='risk_full_images',done=n+1))
        raw=np.array([v['AbsRel'] for v in records['baseline']]);old=np.array([v['AbsRel'] for v in records['004']])
        summaries={name:describe(rows,raw,old) for name,rows in records.items()}
        for name,rr in records.items():csvout(folder/(name+'.csv'),rr)
        csvout(folder/'image_coefficients.csv',co_rows);dump(folder/'outer_models.json',model_sets);dump(folder/'choices.json',choices)
        deployment={name:dict(model=model,selected=choices['all'].get(name,dict(mechanism_diagnostic='fixed 0.5 shrink'))) for name,model in model_sets['all'].items()}
        paths={};md=OUT/'models';md.mkdir(exist_ok=True)
        for name,value in deployment.items():
            path=md/(a.name+'_'+name+'.json')
            if path.exists():raise FileExistsError(path)
            dump(path,dict(**value,scope='all795 development refit; not test',no_test_access=True));paths[name]=str(path.relative_to(ROOT))
        finish(folder,meta,dict(summaries=summaries,deployment=deployment,choices=choices,model_paths=paths,
            source_run=a.source,source_samples_sha256=srcresult['source_samples_sha256'],source_features_sha256=srcresult['source_features_sha256'],
            source_base_sha256=srcresult['source_base_sha256'],all795_included=True,outer_training_base_crossfit=True,no_test_access=True))
        print(json.dumps(safe(dict(summaries=summaries,choices=choices)),ensure_ascii=False,indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
