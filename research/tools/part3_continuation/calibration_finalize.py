"""Select the complete calibration procedure inside each training partition.

Outer image metrics are only copied after the selector has been fixed from
inner results; they never decide which family is used for that outer fold.
"""
from __future__ import annotations
from core import *
from calibration_models import *
# core exposes mature helpers from the earlier development directory. Restore
# this entrypoint's precedence before importing its same-named sibling.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from calibration_develop import samples,ctx_for,BASE_RUN,FEATURE_RUN
import argparse

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--name',required=True);a=ap.parse_args()
    folder,meta=start(a.name,'calibration',dict(source=a.source,question='complete nested selector, including common models and unchanged004/raw fallback',
        objective='mean AbsRel + .75 * mean positive increase beyond .02',far_budget=1.03,outer_metrics_used_for_selection=False))
    try:
        source=OUT/a.source;result=json.loads((source/'result.json').read_text(encoding='utf-8'));params=json.loads((source/'parameters.json').read_text(encoding='utf-8'))
        srcmeta=json.loads((source/'run.json').read_text(encoding='utf-8'));ids,fold,p,g=samples(srcmeta['config']['pixels'])
        with np.load(OUT/FEATURE_RUN/'features.npz',allow_pickle=False) as arr:x=arr['x']
        bm=json.loads((OUT/BASE_RUN/'result.json').read_text(encoding='utf-8'));rows=list(csv.DictReader((source/'inner_choices.csv').open(encoding='utf-8')))
        choices={};models={};selection_tables=[]
        for outer in [0,1,2,3,4,'all']:
            excluded=() if outer=='all' else (outer,);key=str(outer);candidates=[];raw_parts=[];base_parts=[];far_parts=[];rawfar_parts=[]
            for inner in range(5):
                if inner in excluded:continue
                ctx=ctx_for(excluded,ids,fold,p,g,x,bm['models'],validation=inner)
                e=np.abs(ctx['base']-ctx['g'])/ctx['g'];base_parts.append(e.mean(1));raw_parts.append(ctx['raw_loss']);rawfar_parts.append(ctx['raw_far'])
                far_parts.append(np.divide((e*ctx['far']).sum(1),ctx['far_counts'],out=np.full(len(e),np.nan),where=ctx['far_counts']>0))
            rawloss=np.concatenate(raw_parts);baseloss=np.concatenate(base_parts);far=np.concatenate(far_parts);rawfar=np.concatenate(rawfar_parts);limit=float(np.nanmean(rawfar)*1.03)
            for name,loss,fe in [('baseline',rawloss,rawfar),('004',baseloss,far)]:
                harm=float(np.maximum(loss-rawloss-.02,0).mean());candidates.append(dict(method=name,AbsRel=float(loss.mean()),far=float(np.nanmean(fe)),harm=harm,objective=float(loss.mean()+.75*harm),allowed=bool(np.nanmean(fe)<=limit)))
            for row in rows:
                if row['outer']!=key:continue
                kind='common' if not row['feature_set'] else 'adaptive';method=row['family']+'_'+kind
                candidates.append(dict(method=method,candidate=int(row['candidate']),AbsRel=float(row['AbsRel']),far=float(row['far']),harm=float(row['harm']),objective=float(row['objective']),allowed=row['far_allowed']=='True'))
            best=min([v for v in candidates if v['allowed']],key=lambda v:v['objective']);choices[key]=best;selection_tables+= [dict(outer=key,**v) for v in candidates]
            base=bm['deployment'] if outer=='all' else bm['models'][key]
            if best['method'] in ['baseline','004']:
                model=dict(kind='fixed',family='strength',coefficients=[0. if best['method']=='baseline' else 1.],base=base,requires_rgb=False)
            else:
                row=params['deployment'][best['method']] if outer=='all' else params['outer'][key][best['method']]
                assert row['selected']['candidate']==best['candidate'];model=row['model']
            models[key]=model
        source_records={key:list(csv.DictReader((source/(key+'.csv')).open(encoding='utf-8'))) for key in result['summaries']}
        rr=[]
        for n,idx in enumerate(ids):
            f=str(int(fold[n]));row=source_records[choices[f]['method']][n]
            assert int(row['id'])==int(idx)
            parsed={k:(int(v) if k in ['id','fold'] else (float(v) if v else None)) for k,v in row.items()};rr.append(parsed)
        raw=np.array([float(row['AbsRel']) for row in source_records['baseline']]);old=np.array([float(row['AbsRel']) for row in source_records['004']]);change=np.array([r['AbsRel'] for r in rr])-raw
        ss=previous.summarize_rows(rr);ss.update(improved_images=int((change<0).sum()),worsened_images=int((change>0).sum()),p95_change=float(np.quantile(change,.95)),worst_change=float(change.max()),mean_harm_excess02=float(np.maximum(change-.02,0).mean()),
                mean_delta_vs004=float(np.mean([r['AbsRel'] for r in rr])-old.mean()),selection_objective=float(ss['AbsRel']+.75*np.maximum(change-.02,0).mean()))
        result['summaries']['nested_selected']=ss;result['deployment']['nested_selected']=dict(model=models['all'],selected=choices['all']);result['outer_nested_choices']=choices
        csvout(folder/'nested_selected.csv',rr);csvout(folder/'nested_selector_candidates.csv',selection_tables);dump(folder/'outer_selected_models.json',models)
        # Stage-specific files are immutable. The coordinator may publish its own current pointer.
        md=OUT/'models';md.mkdir(exist_ok=True);paths={}
        for name,value in result['deployment'].items():
            path=md/(a.name+'_'+name+'.json')
            if path.exists():raise FileExistsError(path)
            dump(path,dict(model=value['model'],selected=value['selected'],source=a.source,selection_scope='all795 inner cross-validation; repeated development',no_test_access=True))
            paths[name]=str(path.relative_to(ROOT))
        result.update(source_run=a.source,model_paths=paths,complete_nested_selector=True,outer_selection_did_not_use_outer_GT=True)
        dump(folder/'selected_models.json',dict(outer=models,deployment=result['deployment']));finish(folder,meta,result)
        print(json.dumps(safe(dict(choices=choices,selected_summary=ss,models=paths)),ensure_ascii=False,indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
