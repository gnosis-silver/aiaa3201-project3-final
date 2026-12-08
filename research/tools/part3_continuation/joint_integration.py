"""Fixed160 composition audit; image calibration always from the outer model."""
from core import *
sys.path.insert(0,str(Path(__file__).resolve().parent))
import argparse
import subprocess
import cv2
from calibration_models import features, apply, curve_raw
from joint_pipeline import effective_curve, compose
from application_render import render, OLD_CONFIG, choose_point
from application_develop import truth_context, measure, summarize


def get_models(source,method):
    if method=='nested_selected':
        return json.loads((source/'outer_selected_models.json').read_text(encoding='utf-8'))
    if method.startswith('risk_'):
        allmodels=json.loads((source/'outer_models.json').read_text(encoding='utf-8'))
        return {k:v[method] for k,v in allmodels.items()}
    params=json.loads((source/'parameters.json').read_text(encoding='utf-8'))
    return {k:v[method]['model'] for k,v in params['outer'].items()}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--name',required=True);ap.add_argument('--source',required=True)
    ap.add_argument('--method',default='nested_selected');ap.add_argument('--application-model',type=Path,required=True)
    ap.add_argument('--sigma',type=float,default=16.)
    a=ap.parse_args();source=OUT/a.source
    assert json.loads((source/'run.json').read_text(encoding='utf-8'))['status']=='completed'
    models=get_models(source,a.method)
    app=json.loads(a.application_model.read_text(encoding='utf-8'))['config']
    m=manifest();ids=m['local160_ids'];explore=set(previous.manifest()['explore_ids'])
    folder,meta=start(a.name,'root',dict(source=a.source,method=a.method,ids=ids,sigma=a.sigma,
        selection='fixed follow-up audit, no tuning or model selection',source_result_sha256=sha(source/'result.json'),
        application_model=str(a.application_model),application_model_sha256=sha(a.application_model),
        calibration='outer training-only model for each image; no all795 deployment in scores',
        protocols=['fixed_metric','same_click'],reference='GT diagnostics only; not optical ground truth'))
    try:
        records=[];audits=[];timings=[];checks=[]
        for n,(idx,rgb,g,p) in enumerate(nyu_rows(ids,True)):
            tick=time.perf_counter();point=choose_point(p);focus=float(p[point[1],point[0]])
            fold=str(m['fold_by_id'][str(idx)]);model=models[fold]
            assert model['family']=='joint','Do not silently compose a different function family'
            x=features(p,rgb);curve=effective_curve(model,x);corrected=apply(p,model,rgb,x)
            reproduced=np.clip(curve_raw(p,curve),.001,10)
            max_curve_delta=float(np.max(abs(reproduced-corrected)))
            assert max_curve_delta<3e-6,'Effective curve must match the deployed pixel transform'
            image=rgb.astype(np.float32)/255;role='explore' if idx in explore else 'check'
            gtpoint=float(g[point[1],point[0]])
            protocols=['fixed_metric']+(['same_click'] if np.isfinite(gtpoint) and .001<=gtpoint<=10 else [])
            for protocol in protocols:
                target=focus if protocol=='fixed_metric' else gtpoint
                truth=truth_context(image,g,target,a.sigma,point)
                calibrated_focus=focus if protocol=='fixed_metric' else float(corrected[point[1],point[0]])
                variants={};raw_outputs={}
                for name,cfg in [('old005',OLD_CONFIG),('new_application',app)]:
                    out,st=render(image,p,focus,a.sigma,cfg,point,None,True)
                    variants[name+'_raw']=(out,st);raw_outputs[name]=out
                    for mode,coord in [('naive',None),('coordinated',curve)]:
                        out,st=render(image,corrected,calibrated_focus,a.sigma,cfg,point,coord,True)
                        st['same_click_RGB_L1_from_raw']=float(abs(out-raw_outputs[name]).mean()) if protocol=='same_click' else None
                        st['same_click_RGB_max_from_raw']=float(abs(out-raw_outputs[name]).max()) if protocol=='same_click' else None
                        variants[name+'_'+mode]=(out,st)
                for name,(out,st) in variants.items():
                    st['input_focus']=focus if name.endswith('_raw') else calibrated_focus
                    records.append(dict(id=idx,fold=int(fold),role=role,protocol=protocol,context='joint',
                        variant=name,sigma=a.sigma,**measure(image,out,st,truth)))
                if idx in [145,353,623,402,451]:
                    tiles=[]
                    for name in ['new_application_raw','new_application_naive','new_application_coordinated']:
                        tile=np.uint8(np.clip(variants[name][0],0,1)*255)
                        cv2.putText(tile,name,(5,22),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
                        tiles.append(tile)
                    cv2.imwrite(str(folder/f'example_{idx:04d}_{protocol}.jpg'),cv2.cvtColor(np.hstack(tiles),cv2.COLOR_RGB2BGR))
            audits.append(dict(id=idx,fold=int(fold),effective_curve_max_difference=max_curve_delta,
                clipped_fraction=float(np.mean(corrected>=10)),point=list(point),coefficients=curve['coefficients']))
            if n==0:
                inputs=folder/'inference_inputs';inputs.mkdir()
                cv2.imwrite(str(inputs/'rgb.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR));np.save(inputs/'depth.npy',p)
                dump(inputs/'calibration.json',dict(model=model))
                dest=folder/'composed_cli.png'
                cmd=[sys.executable,str(Path(__file__).parent/'joint_pipeline.py'),'--rgb',str(inputs/'rgb.png'),
                    '--depth',str(inputs/'depth.npy'),'--calibration-model',str(inputs/'calibration.json'),
                    '--application-model',str(a.application_model),'--focus-point',str(point[0]),str(point[1]),
                    '--sigma',str(a.sigma),'--output',str(dest)]
                run=subprocess.run(cmd,capture_output=True,text=True)
                assert run.returncode==0,run.stderr
                expected=compose(rgb,p,model,app,a.sigma,point)[0]
                actual=cv2.cvtColor(cv2.imread(str(dest)),cv2.COLOR_BGR2RGB)
                assert np.array_equal(actual,np.uint8(np.clip(expected,0,1)*255))
                before=sha(dest);run2=subprocess.run(cmd,capture_output=True,text=True)
                assert run2.returncode!=0 and sha(dest)==before
                checks.extend(['joint effective curve identical to calibration','joint CLI reproduces API','joint CLI refuses overwrite'])
            timings.append(time.perf_counter()-tick)
            if n%20==0:print(json.dumps(dict(done=n+1,total=len(ids),seconds_per_image=float(np.mean(timings)))),flush=True)
        csvout(folder/'per_case.csv',records);csvout(folder/'input_audits.csv',audits)
        result=dict(summary=summarize(records),images=len(ids),no_test_access=True,
            checks=checks,calibration_source=a.source,calibration_method=a.method,
            median_seconds_per_image=float(np.median(timings)),maximum_effective_curve_difference=max(r['effective_curve_max_difference'] for r in audits),
            limitations='reused development; synthetic diagnostics; clipped depths cannot be exactly inverted; no optical preference claim')
        finish(folder,meta,result);print(json.dumps(dict(images=len(ids),checks=checks)),flush=True)
    except Exception:fail(folder,meta);raise


if __name__=='__main__':main()
