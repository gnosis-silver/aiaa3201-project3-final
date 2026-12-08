"""Streamed subject/layer/focus development, strict registered NYU795 rows only."""
from core import *
import argparse
import cv2
from scipy.ndimage import distance_transform_edt
from application_render import render,prepare,sample_color,matched_simple,choose_point,mapped_values,DEFAULT,OLD_CONFIG
from focus_blur import render as old_render

cv2.setNumThreads(2)
SUBJECTS={
    'subject_tight':dict(DEFAULT,depth_width=.22,color_width=.14,reach=.20,protection=.55,sampling=.5),
    'subject_medium':dict(DEFAULT,depth_width=.32,color_width=.20,reach=.28,protection=.65,sampling=.5),
    'subject_colorwide':dict(DEFAULT,depth_width=.32,color_width=.32,reach=.28,protection=.65,sampling=.5),
    'subject_widedepth':dict(DEFAULT,depth_width=.50,color_width=.20,reach=.28,protection=.65,sampling=.5),
    'layer_medium':dict(DEFAULT,kind='layered',depth_width=.32,color_width=.20,reach=.28,protection=.65,sampling=.5,layer_gap=.65,layer_strength=.5),
    'layer_gentle':dict(DEFAULT,kind='layered',depth_width=.22,color_width=.20,reach=.22,protection=.55,sampling=.35,layer_gap=.9,layer_strength=.35),
}


def avg(a,mask):return float(np.mean(a[mask])) if mask.any() else None


def truth_context(rgb,g,focus,sigma,point=None):
    valid=valid_gt(g);ev=np.zeros(g.shape,bool);ev[legacy.ROW_START:legacy.ROW_STOP,legacy.COL_START:legacy.COL_STOP]=True
    fg=(g<=focus)&valid;back=(g>focus+.12)&valid
    band=cv2.dilate(fg.astype(np.uint8),np.ones((25,25),np.uint8)).astype(bool)&back&ev
    far=(g>focus+.75)&valid;interior=far&(distance_transform_edt(far)>12)&ev
    ref=old_render(rgb,np.maximum(g,.001),focus,sigma,dict(sampling='old'))
    if point is None:near=np.ones(g.shape,bool)
    else:
        yy,xx=np.indices(g.shape,dtype=np.float32)
        near=np.hypot((xx-point[0])/g.shape[1],(yy-point[1])/g.shape[0])<=.12
    # This is a depth-compatible click neighborhood, not a semantic object mask.
    focal=near&(abs(g-focus)<=.20)&valid&ev
    return dict(fg=fg&ev,source_fg=fg.astype(np.float32),back=back&ev,band=band,far=interior,
                focal=focal,near_back=near&back&ev,
                valid=valid&ev,reference=ref,target_focus_m=float(focus))


def measure(rgb,image,state,truth):
    change=np.mean(np.abs(image-rgb),axis=2);err=np.mean(np.abs(image-truth['reference']),axis=2)
    alpha=state['alpha'];leak=(1-alpha)*sample_color(truth['source_fg'],state)
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY);gradient=np.hypot(cv2.Sobel(gray,cv2.CV_32F,1,0)/8,cv2.Sobel(gray,cv2.CV_32F,0,1)/8)
    rescue=np.maximum(alpha-state['old_alpha'],0);support=state['support'];supported=float(support[truth['valid']].sum())
    return dict(foreground_RGB_change=avg(change,truth['fg']),foreground_missed_opacity=avg(1-alpha,truth['fg']),
        background_overprotection=avg(alpha,truth['back']),band_leak_attribution=avg(leak,truth['band']),
        reference_band_L1=avg(err,truth['band']),reference_all_L1=avg(err,truth['valid']),
        far_background_blur_weight=avg(1-alpha,truth['far']),far_background_gradient=avg(gradient,truth['far']),
        far_background_RGB_change=avg(change,truth['far']),mean_blur_weight=float(crop(1-alpha).mean()),
        foreground_pixels=int(truth['fg'].sum()),band_pixels=int(truth['band'].sum()),far_background_pixels=int(truth['far'].sum()),
        foreground_rescue_mass=avg(rescue,truth['fg']),background_rescue_mass=avg(rescue,truth['back']),
        focus_neighborhood_RGB_change=avg(change,truth['focal']),
        focus_neighborhood_background_overprotection=avg(alpha,truth['near_back']),focus_neighborhood_pixels=int(truth['focal'].sum()),
        support_foreground_purity=float(support[truth['fg']].sum()/supported) if supported>1e-6 else None,
        supported_subject_fraction=float(state['info'].get('subject_fraction',0)),focus_point_x=state['point'][0],focus_point_y=state['point'][1],
        rendered_focus_m=float(state.get('input_focus',state['focus'])),target_focus_m=truth['target_focus_m'],
        same_click_RGB_L1_from_raw=state.get('same_click_RGB_L1_from_raw'),
        same_click_RGB_max_from_raw=state.get('same_click_RGB_max_from_raw'),
        calibration_coordinate=bool(state['coordinate']['coordinated']),calibration_clip_fraction=state['coordinate']['clipped_fraction'])


def summarize(records):
    summary={};fields=['foreground_RGB_change','foreground_missed_opacity','background_overprotection','band_leak_attribution',
        'reference_band_L1','reference_all_L1','far_background_blur_weight','far_background_gradient','far_background_RGB_change',
        'mean_blur_weight','supported_subject_fraction','foreground_rescue_mass','background_rescue_mass','support_foreground_purity',
        'same_click_RGB_L1_from_raw','same_click_RGB_max_from_raw','focus_neighborhood_RGB_change','focus_neighborhood_background_overprotection']
    keys=sorted({(r['protocol'],r['context'],r['variant'],r['sigma']) for r in records})
    for protocol,context,variant,sigma in keys:
        key=f'{protocol}/{context}/{variant}/sigma{sigma}'
        summary[key]={}
        for role in ['explore','check','all']:
            rr=[r for r in records if (r['protocol'],r['context'],r['variant'],r['sigma'])==(protocol,context,variant,sigma) and (role=='all' or r['role']==role)]
            if not rr:continue
            v={f:float(np.mean([r[f] for r in rr if r[f] is not None])) if any(r[f] is not None for r in rr) else None for f in fields}
            v['cases']=len(rr);summary[key][role]=v
    return summary


def choose(summary,specs,sigmas):
    comparisons=[]
    for name in specs:
        vals=[];ok=True
        for protocol in ['fixed_metric','same_click']:
            for sigma in sigmas:
                b=summary[f'{protocol}/raw/old005/sigma{sigma}']['explore']
                v=summary[f'{protocol}/raw/{name}/sigma{sigma}']['explore']
                if v['far_background_blur_weight'] is not None and b['far_background_blur_weight'] is not None:
                    ok &= v['far_background_blur_weight']>=.98*b['far_background_blur_weight']
                # Explicit harm accounting; no pretending the synthetic reference is optical GT.
                cost=(v['foreground_RGB_change']+.15*v['reference_band_L1']+.02*v['background_overprotection'])
                basecost=(b['foreground_RGB_change']+.15*b['reference_band_L1']+.02*b['background_overprotection'])
                vals.append(cost-basecost)
        comparisons.append(dict(variant=name,mean_objective_change=float(np.mean(vals)),background_blur_guard=bool(ok)))
    allowed=[r for r in comparisons if r['background_blur_guard']]
    improving=[r for r in allowed if r['mean_objective_change']<0]
    selected=min(improving,key=lambda r:r['mean_objective_change'])['variant'] if improving else 'old005'
    return selected,comparisons


def invariants():
    y,x=np.indices((48,64));depth=(1.5+.02*x).astype(np.float32);rgb=np.stack([x/64,y/48,np.full(x.shape,.4)],-1).astype(np.float32)
    q=render(rgb,depth,2.,3.,OLD_CONFIG,point=(25,24))
    old=old_render(rgb,depth,2.,3.,dict(sampling='g2',matte='foreground_boost',power=1.,strength=.5))
    assert np.max(np.abs(q-old))<2e-6,'old005 must be exactly reproduced'
    ablated=render(rgb,depth,2.,3.,dict(DEFAULT,protection=0.,sampling=0.),point=(25,24))
    assert np.max(np.abs(ablated-old))<2e-6,'zero subject components must reproduce old005'
    color=np.full_like(rgb,.37);r,st=render(color,depth,2.,3.,DEFAULT,point=(25,24),debug=True)
    assert np.max(np.abs(r-color))<2e-6,'constant RGB must remain constant'
    _,simple=matched_simple(st)
    assert abs(float(simple['alpha'].mean())-float(st['alpha'].mean()))<2e-5,'matched mean opacity differs'
    _,local=matched_simple(st,True)
    assert abs(float(local['alpha'].mean())-float(st['alpha'].mean()))<2e-5,'local control matched mean opacity differs'
    assert abs(float(local['support'].mean())-float(st['support'].mean()))<1e-4,'local control soft area differs'
    for name,localized in [('matched_local',True),('matched_simple',False)]:
        direct,_=matched_simple(st,localized)
        deployed=render(color,depth,2.,3.,dict(DEFAULT,output_control=name),point=(25,24))
        assert np.max(abs(direct-deployed))<2e-6,'deployable simple control differs'
    model=dict(knots=[0,1,2,4,10,20],values=[0,.9,1.8,3.5,8,15])
    mapped=mapped_values(depth,model);f0=float(depth[24,25]);f1=float(mapped[24,25])
    a=prepare(rgb,depth,f0,3.,DEFAULT,point=(25,24))
    b=prepare(rgb,mapped,f1,3.,DEFAULT,point=(25,24),curve=model)
    assert np.max(np.abs(a['alpha']-b['alpha']))<2e-5,'corresponding click width coordination is inconsistent'
    for cfg in [dict(DEFAULT,kind='layered',layer=True),dict(DEFAULT,support_mode='local_rgb',color_step=.06)]:
        out=render(color,depth,f0,3.,cfg,point=(25,24))
        assert np.max(np.abs(out-color))<2e-6,'subject/layer sampling changed constant RGB'
        raw=render(rgb,depth,f0,3.,cfg,point=(25,24))
        coordinated=render(rgb,mapped,f1,3.,cfg,point=(25,24),curve=model)
        assert np.max(np.abs(raw-coordinated))<2e-5,'same-click complete render coordination differs'
    return dict(old005_exact=True,zero_subject_components_exact=True,constant_RGB=True,matched_opacity=True,matched_local_opacity=True,corresponding_click_coordinate=True,
                layer_constant_RGB=True,local_growth_constant_RGB=True,same_click_render_coordinate=True,
                inference_accepts_no_GT=True,maximum_threads=2)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',required=True);ap.add_argument('--stage',choices=['subject','integration','full'],default='subject')
    ap.add_argument('--model',type=Path);ap.add_argument('--sweep',type=Path,help='registered JSON mapping of variant names to configurations')
    ap.add_argument('--compact',action='store_true',help='recommended, old005 and opacity-matched simple control; omit ablations')
    ap.add_argument('--explore-only',action='store_true',help='read only the existing64 selection images')
    ap.add_argument('--limit',type=int);ap.add_argument('--sigmas',nargs='+',type=int,default=[16]);ap.add_argument('--full',action='store_true')
    args=ap.parse_args();m=manifest();pilot=legacy.manifest();explore=set(pilot['explore_ids'])
    ids=m['development_ids'] if args.full else m['local160_ids']
    if args.explore_only:ids=sorted(explore)
    if args.limit:ids=ids[:args.limit]
    specs=SUBJECTS if not args.sweep else json.loads(args.sweep.read_text(encoding='utf-8'))
    if args.model:
        config=json.loads(args.model.read_text(encoding='utf-8'))['config']
        specs={'recommended':config} if args.compact else {'recommended':config,'subject_only':dict(config,kind='subject',layer=False),
               'layer_only':dict(config,kind='layered',protection=0.,sampling=0.),
               'depth_only':dict(config,kind='depth_only',layer=False)}
    calpath=OLD/'calibration-004/result.json';cal=json.loads(calpath.read_text(encoding='utf-8'))
    config=dict(ids=ids,stage=args.stage,specs=specs,sigmas=args.sigmas,protocols=['fixed_metric','same_click'],
        point_rule='predicted depth35th percentile, central low-variance deterministic selection; fixed before GT read',
        fixed_metric='raw clicked prediction distance selected once, same meter value for raw/calibrated',
        same_click='same preselected pixel; GT point depth only defines diagnostic masks/reference, never the rendering focus',
        selection='explore64 only; repeated development; held-out96 / additional635 do not reselect',
        calibration_source=str(calpath.relative_to(ROOT)),calibration_sha256=sha(calpath),
        calibration='004 outer model for evaluation image; no all795 deployment curve in scores',maximum_CPU_threads=2,
        optical_ground_truth=False,no_test_access=True,old005_model_sha256=sha(OLD/'models/application_recommended.json'),
        model_sha256=sha(args.model) if args.model else None,sweep_sha256=sha(args.sweep) if args.sweep else None,
        compact=args.compact,controls=['old005','equal_mean_opacity_global','equal_mean_opacity_Gaussian_click_with_equal_soft_support_area'],
        partial_records='append-only per_case.partial.jsonl, flushed per image')
    config['extra_diagnostic']='click neighborhood radius .12 normalized image axes, GT distance within .20m of target; not semantic object GT; does not affect selection'
    folder,meta=start(args.name,'application',config)
    try:
        tests=invariants();dump(folder/'invariants.json',tests)
        records=[];timings=[];example_ids={145,353,623,1060,11,257};processed=[]
        for n,(idx,rgb,g,p) in enumerate(nyu_rows(ids,True)):
            tick=time.perf_counter();first_record=len(records);image=rgb.astype(np.float32)/255;point=choose_point(p);focus=float(p[point[1],point[0]])
            gt_point=float(g[point[1],point[0]]);click_valid=np.isfinite(gt_point) and .001<=gt_point<=10
            contexts=[('raw',p,focus,None,['fixed_metric','same_click'])]
            if args.stage=='integration':
                curve=cal['parameters'][str(m['fold_by_id'][str(idx)])]['recommended'];corrected=mapped_values(p,curve)
                contexts += [('calibrated_fixed',corrected,focus,curve,['fixed_metric']),
                             ('calibrated_click',corrected,float(corrected[point[1],point[0]]),curve,['same_click'])]
            for sigma in args.sigmas:
                raw_outputs={}
                def click_diagnostic(name,out,state,context):
                    if context=='raw':raw_outputs[name]=out
                    elif context=='calibrated_click' and name in raw_outputs:
                        d=abs(out-raw_outputs[name]);state['same_click_RGB_L1_from_raw']=float(d.mean())
                        state['same_click_RGB_max_from_raw']=float(d.max())
                truths={'fixed_metric':truth_context(image,g,focus,sigma,point)}
                if click_valid:truths['same_click']=truth_context(image,g,gt_point,sigma,point)
                for context,depth,actual_focus,curve,protocols in contexts:
                    # Naive corrected005 exposes the fixed-width mismatch explicitly.
                    if curve is not None:
                        out,st=render(image,depth,actual_focus,sigma,OLD_CONFIG,point,None,True);st['input_focus']=actual_focus
                        st['coordinate']['clipped_fraction']=float(np.mean(depth>=10))
                        click_diagnostic('old005',out,st,context)
                        for protocol in protocols:
                            if protocol in truths:records.append(dict(id=idx,fold=m['fold_by_id'][str(idx)],role='explore' if idx in explore else 'check',
                                protocol=protocol,context=context,variant='old005_naive_width',sigma=sigma,**measure(image,out,st,truths[protocol])))
                    allspecs={'old005':OLD_CONFIG,**specs}
                    matched_from='recommended' if 'recommended' in specs else ('subject_medium' if 'subject_medium' in specs else next(iter(specs)))
                    for name,spec in allspecs.items():
                        out,st=render(image,depth,actual_focus,sigma,spec,point,curve,True);st['input_focus']=actual_focus
                        click_diagnostic(name,out,st,context)
                        for protocol in protocols:
                            if protocol not in truths:continue
                            records.append(dict(id=idx,fold=m['fold_by_id'][str(idx)],role='explore' if idx in explore else 'check',protocol=protocol,
                                context=context,variant=name,sigma=sigma,**measure(image,out,st,truths[protocol])))
                        if name==matched_from:
                            for control_name,localized in [('matched_simple',False),('matched_local',True)]:
                                control,cst=matched_simple(st,localized);cst['input_focus']=actual_focus
                                click_diagnostic(control_name,control,cst,context)
                                for protocol in protocols:
                                    if protocol in truths:records.append(dict(id=idx,fold=m['fold_by_id'][str(idx)],role='explore' if idx in explore else 'check',
                                        protocol=protocol,context=context,variant=control_name,sigma=sigma,**measure(image,control,cst,truths[protocol])))
                        if idx in example_ids and sigma==max(args.sigmas) and context=='raw' and name in ['old005','subject_medium','layer_medium','recommended']:
                            sheet=np.hstack([image,out,np.repeat(st['support'][...,None],3,axis=2)])
                            cv2.imwrite(str(folder/f'example_{idx:04d}_{name}.jpg'),cv2.cvtColor(np.uint8(np.clip(sheet,0,1)*255),cv2.COLOR_RGB2BGR))
            with (folder/'per_case.partial.jsonl').open('a',encoding='utf-8') as partial:
                for record in records[first_record:]:partial.write(json.dumps(safe(record),allow_nan=False)+'\n')
            processed.append(idx);timings.append(time.perf_counter()-tick)
            if n%10==0 or n+1==len(ids):
                progress=dict(done=n+1,total=len(ids),seconds_per_image=float(np.mean(timings)),last_id=int(idx),elapsed_seconds=sum(timings))
                dump(folder/'progress.json',progress);print(json.dumps(progress),flush=True)
        csvout(folder/'per_case.csv',records);summary=summarize(records)
        selection=None
        if args.stage=='subject' and not args.limit:
            selected,comparison=choose(summary,specs,args.sigmas)
            selection=dict(selected=selected,config=specs[selected] if selected in specs else OLD_CONFIG,comparisons=comparison,
                scope='selected on explore64; local160 check already observed development; no global optimum claim',
                objective='foreground RGB change + .15 synthetic boundary L1 + .02 background overprotection; far blur >=98%old')
            dump(folder/'selection.json',selection)
        finish(folder,meta,dict(summary=summary,selection=selection,invariants=tests,processed_ids=processed,
            median_seconds_per_image=float(np.median(timings)),elapsed_seconds=sum(timings),
            limits='GT reference/masks/source attribution are diagnostics, not optical GT or human preference. Same-click GT point depth never enters render. Reused development only.'))
        print(json.dumps(dict(completed=args.name,selection=selection,elapsed_seconds=sum(timings))),flush=True)
    except Exception:fail(folder,meta);raise


if __name__=='__main__':main()
