"""Scientific invariants and saved-model CLI replay for continuation calibration."""
from __future__ import annotations
from core import *
from calibration_models import *
import argparse,subprocess

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--name',default='calibration-validation-001');a=ap.parse_args()
    folder,meta=start(a.name,'calibration',dict(source=a.source,tests='synthetic recovery, monotone corners, zero residual, feature parity, CLI replay, old-source integrity'))
    try:
        source=OUT/a.source;result=json.loads((source/'result.json').read_text(encoding='utf-8'));checks={}
        runmeta=json.loads((source/'run.json').read_text(encoding='utf-8'))
        for key,expected in runmeta['source_sha256'].items():
            rel=Path(key);snapshot=source/'source_snapshot'/(rel.parent.name+'_'+rel.name)
            assert sha(snapshot)==expected,key
        checks['registered_source_snapshot_hashes_match']=True
        reuse=result.get('reused_outer_checkpoints')
        if reuse:
            prior=OUT/reuse['source']
            for name,expected in reuse['files_sha256'].items():assert sha(prior/name)==expected
            original=json.loads((prior/'parameters_partial.json').read_text(encoding='utf-8'))
            model_source=OUT/result.get('source_run',a.source)
            current=json.loads((model_source/'parameters.json').read_text(encoding='utf-8'))['outer']
            for f in reuse['outer']:assert current[str(f)]==original[str(f)]
            checks['reused_outer_checkpoints_and_hashes_unchanged']=True
        base=json.loads((OLD/'models/depth_recommended.json').read_text(encoding='utf-8'))['model']
        p=np.linspace(.01,25,480*640,dtype=np.float32).reshape(480,640);x=np.zeros(len(FEATURE_NAMES))
        minimum=monotone_bound(base);assert minimum>0;checks['joint_unseen_image_slope_lower_bound']=minimum
        for near in [-.12,.12]:
            for far in [-.12,.12]:
                model=dict(kind='fixed',family='joint',coefficients=[near,far],base=base)
                q=apply(p,model,x=x);assert np.diff(q.ravel()).min()>=-1e-6
        checks['all_joint_coefficient_corners_monotone']=True
        for family,coefficients,target in [('strength',[0.],np.clip(p,.001,10)),('strength',[1.],np.clip(curve_raw(p,base),.001,10)),
                                            ('residual',[0.],np.clip(curve_raw(p,base),.001,10)),('joint',[0.,0.],np.clip(curve_raw(p,base),.001,10))]:
            model=dict(kind='fixed',family=family,coefficients=coefficients,base=base)
            assert np.max(np.abs(apply(p,model,x=x)-target))<2e-6
        checks['zero_strength_and_zero_residual_endpoints']=True
        shrink_model=dict(kind='fixed',family='joint',coefficients=[.1,-.1],coefficient_shrink=0.,base=base)
        assert np.array_equal(apply(p,shrink_model,x=x),np.clip(curve_raw(p,base),.001,10))
        checks['zero_joint_shrink_exactly_recovers004']=True
        rng=np.random.default_rng(101);sp=rng.uniform(.5,8,(20,256)).astype(np.float32);sb=curve_raw(sp,base);nb,fb=bases(sp,base);sx=rng.normal(size=(20,len(FEATURE_NAMES)))
        recovered={}
        for family,true_coeff in [('strength',[.4]),('residual',[.035]),('joint',[-.025,.04])]:
            if family=='strength':sg=sp+.4*(sb-sp)
            elif family=='residual':sg=sb*1.035
            else:sg=sb-.025*nb+.04*fb
            cc=context(sp,sg,sb,sx,np.arange(20));cc['near_basis']=nb;cc['far_basis']=fb
            mm,info=fit(cc,family,None,0,0,0,0,150);co=predict_coefficients(mm,sx)[0]
            assert max(abs(co-np.asarray(true_coeff)))<.003,(family,co,info)
            recovered[family]=co.tolist()
        checks['synthetic_parameter_recovery']=recovered
        adaptive_recovery={};sp=rng.uniform(.5,8,(80,128)).astype(np.float32)
        sb=curve_raw(sp,base);nb,fb=bases(sp,base);sx=rng.normal(size=(80,len(FEATURE_NAMES)))
        for family in ['strength','residual','joint']:
            if family=='strength':true=np.column_stack([.5+.5*np.tanh(.6+.3*sx[:,0]-.2*sx[:,1])]);sg=sp+true[:,0,None]*(sb-sp)
            elif family=='residual':true=np.column_stack([.12*np.tanh(.1+.25*sx[:,0]-.15*sx[:,1])]);sg=sb*(1+true[:,0,None])
            else:
                true=.12*np.tanh(np.column_stack([-.1+.25*sx[:,0]-.15*sx[:,1],.2-.2*sx[:,0]+.3*sx[:,2]]))
                sg=sb+true[:,0,None]*nb+true[:,1,None]*fb
            cc=context(sp,sg,sb,sx,np.arange(len(sp)));cc['near_basis']=nb;cc['far_basis']=fb
            mm,info=fit(cc,family,'depth',0,0,0,0,240);predicted=predict_coefficients(mm,sx)
            max_error=float(np.abs(predicted-true).max());assert max_error<.004,(family,max_error,info)
            adaptive_recovery[family]=dict(maximum_coefficient_error=max_error,fit=info)
        checks['synthetic_image_conditioned_parameter_recovery']=adaptive_recovery
        source_samples=OLD/'calibration-003/samples.npz';source_features=OUT/'calibration-data-001/features.npz';source_bases=OUT/'calibration-base-001/result.json'
        for key,path in [('source_samples_sha256',source_samples),('source_features_sha256',source_features),('source_base_sha256',source_bases)]:
            assert sha(path)==result[key]
        checks['registered_source_files_unchanged']=True
        bm=json.loads(source_bases.read_text(encoding='utf-8'))
        all_bounds={k:monotone_bound(v) for k,v in bm['models'].items()};assert min(all_bounds.values())>0
        checks['all25_base_curves_have_positive_unseen_joint_slope_bound']=all_bounds
        metric_source=OUT/result.get('source_run',a.source)
        reference_paths={'baseline':OLD/'calibration-002/baseline.csv','004':OLD/'calibration-004/recommended.csv'}
        replayed_metrics={}
        for name,path in reference_paths.items():
            before=list(csv.DictReader(path.open(encoding='utf-8')));after=list(csv.DictReader((metric_source/(name+'.csv')).open(encoding='utf-8')))
            assert [v['id'] for v in before]==[v['id'] for v in after]
            for key in ['AbsRel','RMSE','delta1','near_AbsRel','far_AbsRel']:
                assert [v[key] for v in before]==[v[key] for v in after],(name,key)
            replayed_metrics[name]=dict(exact_per_image_match=True,images=len(after),reference_sha256=sha(path))
        checks['baseline_and004_exact_per_image_reproduction']=replayed_metrics
        mm=manifest();fingerprints={}
        for idx in mm['development_ids']:
            path=legacy.BASELINE/'raw_predictions'/f'{int(idx):04d}.npy'
            observed=sha(path);assert observed==mm['prediction_sha256'][str(idx)],str(idx)
            fingerprints[str(idx)]=observed
        dump(folder/'development_prediction_sha256.json',fingerprints)
        checks['all_795_development_predictions_unchanged_including_ID451']=True
        with np.load(source_features,allow_pickle=False) as ff:
            cached_x=ff['x'];cached_ids=ff['ids']
        ii=int(cached_ids[0]);_,rgb,g,pred=next(nyu_rows([ii],rgb=True));px=features(pred,rgb)
        assert np.allclose(px,cached_x[0],atol=1e-10);checks['prediction_RGB_feature_replay']=True
        np.save(folder/'input_depth.npy',pred);cv2.imwrite(str(folder/'input_rgb.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        replays={}
        for label,value in result['deployment'].items():
            config=folder/(label+'_model.json');dump(config,dict(model=value['model'],scope='all-development refit; not independent test'))
            if label in result.get('model_paths',{}):
                exported=ROOT/result['model_paths'][label]
                assert json.loads(exported.read_text(encoding='utf-8'))['model']==value['model']
            output=folder/(label+'_output.npy');command=[sys.executable,str(ROOT/'tools/part3_continuation/calibration_cli.py'),'--depth',str(folder/'input_depth.npy'),
                    '--rgb',str(folder/'input_rgb.png'),'--model',str(config),'--output',str(output)]
            proc=subprocess.run(command,capture_output=True,text=True,timeout=60)
            if proc.returncode:raise RuntimeError(proc.stdout+proc.stderr)
            observed=np.load(output,allow_pickle=False);expected=apply(pred,value['model'],rgb,px)
            assert np.array_equal(observed,expected)
            runtime_record=json.loads(proc.stdout)
            assert runtime_record['model_sha256']==sha(config) and runtime_record['output_sha256']==sha(output)
            assert runtime_record['depth_sha256']==sha(folder/'input_depth.npy') and runtime_record['rgb_sha256']==sha(folder/'input_rgb.png')
            assert np.allclose(coefficient(value['model'],px),predict_coefficients(value['model'],px[None])[0],atol=1e-12)
            repeat=subprocess.run(command,capture_output=True,text=True,timeout=60);assert repeat.returncode!=0 and 'overwrite' in repeat.stderr
            without_rgb=command.copy();j=without_rgb.index('--rgb');del without_rgb[j:j+2]
            no_rgb_output=folder/(label+'_noRGB.npy');without_rgb[-1]=str(no_rgb_output)
            no_rgb=subprocess.run(without_rgb,capture_output=True,text=True,timeout=60)
            if value['model'].get('requires_rgb'):
                assert no_rgb.returncode!=0 and 'requires aligned RGB' in no_rgb.stderr
            else:
                assert no_rgb.returncode==0 and np.array_equal(np.load(no_rgb_output,allow_pickle=False),expected)
            replays[label]=dict(exact_array_match=True,overwrite_rejected=True,hash_sidecar_matches=True,command=command,output_sha256=sha(output),runtime=runtime_record)
        checks['CLI_replays']=replays
        assert result['all795_included'] and result['outer_training_base_crossfit'] and result['no_test_access']
        finish(folder,meta,dict(checks=checks,source_result_sha256=sha(source/'result.json'),passed=True,no_test_access=True))
        print(json.dumps(safe(dict(passed=True,checks=checks)),ensure_ascii=False,indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
