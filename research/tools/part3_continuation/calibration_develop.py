"""Nested, cross-fitted continuation of image calibration; no test options."""
from __future__ import annotations
from core import *
from calibration_models import *
from depth_curve import fit_curve
from itertools import combinations
import argparse
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import multiprocessing
import threading

SOURCE_SAMPLES=OLD/'calibration-003/samples.npz'
SOURCE_CURVES=OLD/'calibration-004/result.json'
FEATURE_RUN='calibration-data-001'
BASE_RUN='calibration-base-001'

def log(folder,value):
    content=json.dumps(safe(dict(utc=stamp(),**value)),ensure_ascii=False,allow_nan=False)
    print(content,flush=True)
    with (folder/'progress.jsonl').open('a',encoding='utf-8') as stream:stream.write(content+'\n')

def samples(pixels=1024):
    with np.load(SOURCE_SAMPLES,allow_pickle=False) as a:
        ids=a['ids'];fold=a['fold'];step=max(a['p'].shape[1]//pixels,1)
        p=a['p'][:,::step][:,:pixels].astype(np.float32);g=a['g'][:,::step][:,:pixels].astype(np.float32)
    legacy.assert_development(ids)
    registered=manifest()
    assert len(ids)==795 and 451 in ids and list(ids)==registered['development_ids']
    assert np.array_equal(fold,np.asarray([registered['fold_by_id'][str(int(i))] for i in ids]))
    return ids,fold,p,g

def prepare():
    folder,meta=start(FEATURE_RUN,'calibration',dict(question='prediction-only layout/RGB information beyond B1 histogram',feature_names=FEATURE_NAMES,
        feature_crop=[45,471,41,601],GT_mask_used_for_features=False,ID451_included=True))
    try:
        m=manifest();ids=m['development_ids'];xx=[];started=time.perf_counter()
        for n,(idx,rgb,g,p) in enumerate(nyu_rows(ids,rgb=True)):
            xx.append(features(p,rgb))
            if n%100==0:log(folder,dict(stage='prediction_RGB_features',done=n+1))
        np.savez_compressed(folder/'features.npz',x=np.asarray(xx),ids=np.asarray(ids))
        finish(folder,meta,dict(images=len(ids),dimensions=len(FEATURE_NAMES),feature_names=FEATURE_NAMES,sets=FEATURE_SETS,
                               runtime_seconds=time.perf_counter()-started,prediction_only=True,GT_mask_used=False,
                               features_sha256=sha(folder/'features.npz'),old_samples_sha256=sha(SOURCE_SAMPLES)))
    except Exception:fail(folder,meta);raise

def prepare_bases():
    folder,meta=start(BASE_RUN,'calibration',dict(question='base curves excluding all training-label targets; reusable nested cross-fitting',
        reused_outer004=True,internal_recipe=dict(smooth=.003,mse_weight=.015,harm_weight=1.,tolerance=.015,bins=3200),
        excluded_fold_set_sizes=[1,2,3],all795_base_deployment_only=True))
    try:
        ids,fold,p,g=samples(4096);old=json.loads(SOURCE_CURVES.read_text(encoding='utf-8'))['parameters'];models={};timings=[]
        for size in [1,2,3]:
            for exc in combinations(range(5),size):
                started=time.perf_counter();key=','.join(map(str,exc));train=~np.isin(fold,exc)
                if size==1:
                    model=old[str(exc[0])]['recommended'];info=dict(reused_source='development-20261111/calibration-004/result.json',training_folds=[i for i in range(5) if i not in exc])
                else:
                    model,info=fit_curve(p[train].astype(np.float64),g[train].astype(np.float64),[0,.5,1,1.5,2,3,4,5,7,10,20],tolerance=.015,smooth=.003,mse_weight=.015,bins=3200,harm_weight=1.)
                assert monotone_bound(model)>0
                models[key]=model;timings.append(dict(excluded_folds=exc,training_images=int(train.sum()),seconds=time.perf_counter()-started,**info))
                dump(folder/'models_partial.json',models);log(folder,dict(stage='base_curve',excluded=exc,done=len(models),seconds=timings[-1]['seconds']))
        deployment=json.loads((OLD/'models/depth_recommended.json').read_text(encoding='utf-8'))['model']
        finish(folder,meta,dict(models=models,deployment=deployment,optimization=timings,source_curves_sha256=sha(SOURCE_CURVES),
                               samples_sha256=sha(SOURCE_SAMPLES),feature_sha256=sha(OUT/FEATURE_RUN/'features.npz'),
                               no_test_access=True,training_exclusion_asserted=True))
    except Exception:fail(folder,meta);raise

def ctx_for(excluded,ids,fold,p,g,x,base_models,validation=None):
    mask=~np.isin(fold,excluded) if validation is None else fold==validation
    ii=np.flatnonzero(mask);pp=p[ii];gg=g[ii];rb=np.empty_like(pp);nb=np.empty_like(pp);fb=np.empty_like(pp)
    for f in sorted(set(fold[ii])):
        use=fold[ii]==f;exc=tuple(sorted(set(excluded)|{int(f)}));key=','.join(map(str,exc))
        model=base_models[key]
        rb[use]=curve_raw(pp[use],model);nb[use],fb[use]=bases(pp[use],model)
        assert f in exc
    c=context(pp,gg,rb,x[ii],ii);c['near_basis']=nb;c['far_basis']=fb
    return c

_FIT_CONTEXT=None

def fit_worker_init(ctx):
    global _FIT_CONTEXT
    assert all(os.environ.get(key)=='1' for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'])
    cv2.setNumThreads(1);_FIT_CONTEXT=ctx

def fit_worker(job):
    j,cfg,maxiter=job;model,info=fit(_FIT_CONTEXT,maxiter=maxiter,**cfg)
    info.update(worker_pid=os.getpid(),worker_numerical_threads=1)
    return j,model,info

def candidate_fits(train,configs,maxiter,workers,backend='thread'):
    if workers==1:
        for j,cfg in enumerate(configs):
            model,info=fit(train,maxiter=maxiter,**cfg);yield j,model,info
    elif backend=='process':
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),
                                 initializer=fit_worker_init,initargs=(train,)) as pool:
            yield from pool.map(fit_worker,[(j,cfg,maxiter) for j,cfg in enumerate(configs)])
    else:
        def run(job):
            j,cfg=job;model,info=fit(train,maxiter=maxiter,**cfg)
            info.update(worker_thread=threading.get_ident(),worker_numerical_threads=1)
            return j,model,info
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs=list(enumerate(configs))
            # Complete each small fit batch before main-thread validation so
            # no third numerical thread overlaps the two active optimizers.
            for begin in range(0,len(jobs),workers):
                yield from list(pool.map(run,jobs[begin:begin+workers]))

def select_candidates(folder,excluded,ids,fold,p,g,x,base_models,configs,maxiter,workers=1,backend='thread'):
    label='all' if not excluded else ','.join(map(str,excluded));scores={i:[] for i in range(len(configs))};fitlogs=[]
    for inner in [i for i in range(5) if i not in excluded]:
        # Rebuild this small partition instead of retaining every sampled
        # pixel context: 4096-pixel refinement must fit the shared 16-GB host.
        key=tuple(sorted(set(excluded)|{inner}));train=ctx_for(key,ids,fold,p,g,x,base_models)
        val=ctx_for(excluded,ids,fold,p,g,x,base_models,validation=inner)
        for j,model,info in candidate_fits(train,configs,maxiter,workers,backend):
            loss,far,harm,_=evaluate(val,model['family'],predict_coefficients(model,val['x']))
            scores[j].append(dict(loss=loss,far=far,harm=harm,raw_far=val['raw_far']))
            fitlogs.append(dict(outer=label,inner=inner,candidate=j,**info))
        log(folder,dict(stage='inner_selection',outer=label,inner=inner,candidates=len(configs)))
    rows=[]
    for j,parts in scores.items():
        loss=np.concatenate([v['loss'] for v in parts]);far=np.concatenate([v['far'] for v in parts]);harm=np.concatenate([v['harm'] for v in parts]);rawfar=np.concatenate([v['raw_far'] for v in parts])
        rows.append(dict(outer=label,candidate=j,**configs[j],AbsRel=float(loss.mean()),far=float(np.nanmean(far)),harm=float(harm.mean()),
                         objective=float(loss.mean()+.75*harm.mean()),far_allowed=bool(np.nanmean(far)<=np.nanmean(rawfar)*1.03)))
    selected={}
    for family in FAMILY_BOUNDS:
        for kind in ['common','adaptive']:
            pool=[r for r in rows if r['family']==family and (r['feature_set'] is None)==(kind=='common')]
            allowed=[r for r in pool if r['far_allowed']]
            selected[family+'_'+kind]=min(allowed or pool,key=lambda v:v['objective'])
    return selected,rows,fitlogs

def develop(args):
    assert 1<=args.workers<=2
    assert args.worker_backend=='thread','process-pool route failed isolated readiness check and is not accepted for development execution'
    if args.workers>1:
        assert all(os.environ.get(key)=='1' for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']), 'launch fit workers with all numerical thread environment values set to 1'
    configs=[]
    for family in FAMILY_BOUNDS:
        for fw in args.far_weights:
            configs.append(dict(family=family,feature_set=None,regularization=0.,far_weight=fw,harm_weight=args.harm_weight,mse_weight=.015))
            for fs in args.feature_sets:
                for reg in args.regularizations:
                    configs.append(dict(family=family,feature_set=fs,regularization=reg,far_weight=fw,harm_weight=args.harm_weight,mse_weight=.015))
    if args.candidate_config is not None:
        configs=json.loads(args.candidate_config.read_text(encoding='utf-8'))
        assert configs and all(c['family'] in FAMILY_BOUNDS and (c['feature_set'] is None or c['feature_set'] in FEATURE_SETS) for c in configs)
        assert all(c['regularization']>=0 and c['far_weight']>=0 and c['harm_weight']>=0 and c['mse_weight']>=0 for c in configs)
        for family in FAMILY_BOUNDS:
            assert any(c['family']==family and c['feature_set'] is None for c in configs)
            assert any(c['family']==family and c['feature_set'] is not None for c in configs)
    reuse=None
    checks={}
    if args.workers>1:
        assert args.worker_validation,'parallel execution requires registered parity checks'
        for name in args.worker_validation:
            path=OUT/name/'result.json';assert json.loads(path.read_text(encoding='utf-8'))['passed'];checks[name]=sha(path)
    if args.reuse_source:
        prior=OUT/args.reuse_source;oldmeta=json.loads((prior/'run.json').read_text(encoding='utf-8'))
        assert args.reuse_outer and oldmeta['config']['pixels']==args.pixels and oldmeta['config']['maxiter']==args.maxiter
        assert oldmeta['config']['configs']==configs and oldmeta['input_manifest_sha256']==sha(OLD/'input_manifest.json')
        reuse=dict(source=args.reuse_source,outer=args.reuse_outer,
            files_sha256={name:sha(prior/name) for name in ['run.json','parameters_partial.json','inner_choices.csv','fit_progress.json']})
    else:assert not args.reuse_outer
    folder,meta=start(args.name,'calibration',dict(families=list(FAMILY_BOUNDS),feature_sets=args.feature_sets,configs=configs,pixels=args.pixels,
        nested_outer_folds=5,secondary_training_base_crossfit=True,inner_selection='AbsRel + .75 * mean positive change beyond .02; far <= raw*1.03',
        source_bases=BASE_RUN,source_features=FEATURE_RUN,maxiter=args.maxiter,retained_contexts='one training partition at a time',
        candidate_config=str(args.candidate_config) if args.candidate_config else None,
        candidate_config_sha256=sha(args.candidate_config) if args.candidate_config else None,
        fit_workers=args.workers,fit_worker_backend=args.worker_backend,worker_validation_sha256=checks,
        numerical_thread_environment={key:os.environ.get(key) for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']},
        reused_outer_checkpoints=reuse,
        base_recipe_scope='reused004 outer; fixed004 recipe internally; repeated development evidence'))
    try:
        started=time.perf_counter();ids,fold,p,g=samples(args.pixels)
        with np.load(OUT/FEATURE_RUN/'features.npz',allow_pickle=False) as a:
            assert np.array_equal(a['ids'],ids);x=a['x']
        bases_value=json.loads((OUT/BASE_RUN/'result.json').read_text(encoding='utf-8'));base_models=bases_value['models']
        parameters={};allrows=[];alllogs=[]
        if reuse:
            oldparams=json.loads((prior/'parameters_partial.json').read_text(encoding='utf-8'))
            parameters={str(f):oldparams[str(f)] for f in args.reuse_outer}
            for row in csv.DictReader((prior/'inner_choices.csv').open(encoding='utf-8')):
                if row['outer'] not in parameters:continue
                j=int(row['candidate']);parsed=dict(outer=row['outer'],candidate=j,**configs[j],
                    **{key:float(row[key]) for key in ['AbsRel','far','harm','objective']},far_allowed=row['far_allowed']=='True')
                allrows.append(parsed)
            alllogs=[v for v in json.loads((prior/'fit_progress.json').read_text(encoding='utf-8')) if v['outer'] in parameters]
            assert len(allrows)==len(parameters)*len(configs) and len(alllogs)==len(parameters)*4*len(configs)
            dump(folder/'parameters_partial.json',parameters);csvout(folder/'inner_choices.csv',allrows);dump(folder/'fit_progress.json',alllogs)
        for outer in range(5):
            if str(outer) in parameters:
                log(folder,dict(stage='reused_complete_outer',outer=outer,source=args.reuse_source));continue
            excluded=(outer,);best,rows,logs=select_candidates(folder,excluded,ids,fold,p,g,x,base_models,configs,args.maxiter,args.workers,args.worker_backend)
            allrows+=rows;alllogs+=logs;train=ctx_for(excluded,ids,fold,p,g,x,base_models);parameters[str(outer)]={}
            for label,choice in best.items():
                cfg=configs[choice['candidate']];model,info=fit(train,maxiter=args.maxiter,**cfg)
                model['base']=base_models[str(outer)];parameters[str(outer)][label]=dict(model=model,selected=choice,fit=info)
            dump(folder/'parameters_partial.json',parameters);csvout(folder/'inner_choices.csv',allrows);dump(folder/'fit_progress.json',alllogs)
            log(folder,dict(stage='outer_complete',outer=outer,selected={k:v['candidate'] for k,v in best.items()}))
        best,rows,logs=select_candidates(folder,(),ids,fold,p,g,x,base_models,configs,args.maxiter,args.workers,args.worker_backend)
        allrows+=rows;alllogs+=logs;train=ctx_for((),ids,fold,p,g,x,base_models);deployment={}
        for label,choice in best.items():
            model,info=fit(train,maxiter=args.maxiter,**configs[choice['candidate']]);model['base']=bases_value['deployment'];deployment[label]=dict(model=model,selected=choice,fit=info)
        csvout(folder/'inner_choices.csv',allrows);dump(folder/'fit_progress.json',alllogs)
        dump(folder/'parameters.json',dict(outer=parameters,deployment=deployment))
        # Full image evaluation uses outer models only. Every GT is read from development.
        records={label:[] for label in ['baseline','004']+list(deployment)};coeffrows=[]
        for n,(idx,rgb,gt,pred) in enumerate(nyu_rows(ids,rgb=True)):
            f=int(fold[n]);xx=features(pred,rgb)
            for label in records:
                if label=='baseline':q=pred
                elif label=='004':q=np.clip(curve_raw(pred,base_models[str(f)]),.001,10)
                else:
                    model=parameters[str(f)][label]['model'];q=apply(pred,model,rgb,xx);c=coefficient(model,xx)
                    coeffrows.append(dict(id=int(idx),fold=f,method=label,coefficients=json.dumps(c.tolist())))
                records[label].append(dict(id=int(idx),fold=f,**metrics(q,gt)))
            if n%100==0:log(folder,dict(stage='full_image_evaluation',done=n+1))
        summaries={};base=np.array([v['AbsRel'] for v in records['baseline']]);base004=np.array([v['AbsRel'] for v in records['004']])
        for label,rr in records.items():
            delta=np.array([r['AbsRel'] for r in rr])-base;d004=np.array([r['AbsRel'] for r in rr])-base004;s=previous.summarize_rows(rr)
            s.update(improved_images=int(np.sum(delta<0)),worsened_images=int(np.sum(delta>0)),p95_change=float(np.quantile(delta,.95)),worst_change=float(delta.max()),
                     mean_harm_excess02=float(np.maximum(delta-.02,0).mean()),mean_delta_vs004=float(d004.mean()),improved_vs004=int(np.sum(d004<0)),
                     selection_objective=float(s['AbsRel']+.75*np.maximum(delta-.02,0).mean()))
            summaries[label]=s;csvout(folder/(label+'.csv'),rr)
        expected_raw=json.loads((legacy.BASELINE/'run.json').read_text(encoding='utf-8'))['summary']['AbsRel']
        assert abs(summaries['baseline']['AbsRel']-expected_raw)<1e-10
        assert abs(summaries['004']['AbsRel']-.10334973810313844)<1e-8
        csvout(folder/'image_coefficients.csv',coeffrows)
        finish(folder,meta,dict(summaries=summaries,parameters='parameters.json',deployment=deployment,configs=configs,
            runtime_seconds=time.perf_counter()-started,source_samples_sha256=sha(SOURCE_SAMPLES),source_features_sha256=sha(OUT/FEATURE_RUN/'features.npz'),
            source_base_sha256=sha(OUT/BASE_RUN/'result.json'),reused_outer_checkpoints=reuse,fit_workers=args.workers,
            all795_included=True,outer_training_base_crossfit=True,no_test_access=True))
        print(json.dumps({k:{j:v.get(j) for j in ['AbsRel','RMSE','far_AbsRel','p95_change','selection_objective']} for k,v in summaries.items()},indent=2),flush=True)
    except Exception:fail(folder,meta);raise

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['features','bases','develop']);ap.add_argument('--name',default='calibration-001');ap.add_argument('--pixels',type=int,default=1024)
    ap.add_argument('--feature-sets',nargs='+',default=['depth','rgb']);ap.add_argument('--regularizations',nargs='+',type=float,default=[.001,.01,.1])
    ap.add_argument('--far-weights',nargs='+',type=float,default=[0.,.25]);ap.add_argument('--harm-weight',type=float,default=.75);ap.add_argument('--maxiter',type=int,default=70)
    ap.add_argument('--candidate-config',type=Path,help='optional exact candidate list; full list and file hash are recorded in run.json')
    ap.add_argument('--workers',type=int,default=1);ap.add_argument('--reuse-source');ap.add_argument('--reuse-outer',type=int,nargs='*',default=[])
    ap.add_argument('--worker-backend',choices=['thread','process'],default='thread')
    ap.add_argument('--worker-validation',nargs='+',default=[])
    args=ap.parse_args()
    if args.stage=='features':prepare()
    elif args.stage=='bases':prepare_bases()
    else:develop(args)
if __name__=='__main__':main()
