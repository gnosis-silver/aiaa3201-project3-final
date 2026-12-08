"""Verify optimized inference equals cached evaluation; save deployable fixed config."""
from core import *
from stereo_runtime import complete_risk,apply_prepared,FIELDS,usable,add_refined_gates
from stereo_develop import family,metric
from aiaa3201_depth.common import read_pfm,parse_middlebury_calibration
import cv2,argparse

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='stereo-005');args=ap.parse_args()
    configs=json.loads((OUT/'stereo-003/deployment_candidates.json').read_text())
    selected=configs['local_risk_harm0.0']
    simple=json.loads((OUT/'stereo-004/deployment_candidates.json').read_text())['fixed_gaussian_strong']
    choices=json.loads((OUT/'stereo-003/outer_choices.json').read_text())
    folder,meta=start(args.name,'stereo',dict(selected=selected,simple_component=simple,
        goal='runtime equality to cached outer predictions plus all15 inference-only deployment refit',
        GT_use='only full-resolution metric after runtime has returned',runtime_optimized='compute selected field only unless consensus needs others'))
    try:
        rows=[];checks=[];ds=ROOT/'sources/datasets/middlebury-pilot';scenes=sorted(p.stem for p in (previous.PILOTS/'stereo-002/arrays').glob('*.npz'))
        (folder/'arrays').mkdir()
        for i,s in enumerate(scenes):
            with np.load(previous.PILOTS/'stereo-002/arrays'/f'{s}.npz') as a:d=a['sgbm'];rel=a['relative'];trust=a['trusted'].astype(bool)
            rgb=cv2.cvtColor(cv2.imread(str(ds/'data'/s/'im0.png')),cv2.COLOR_BGR2RGB);calib=parse_middlebury_calibration(ds/'data'/s/'calib.txt')
            gt=read_pfm(ds/'gt'/s/'disp0GT.pfm').squeeze()
            with np.load(OUT/'stereo-002/cache'/f'{s}.npz') as a:
                prep=dict(mono=a['mono'],valid=usable(d,calib),fields={f:a['field_'+f] for f in FIELDS},
                     gates={f:{g:a['gate_'+f+'_'+g] for g in ['none','surrogate_soft','surrogate_strong','surrogate_signed','consensus','coherence','joint']} for f in FIELDS})
            add_refined_gates(prep)
            for name,config in [('outer_risk',choices[family(s)]['local_risk_harm0.0']),('deployment_refit',selected)]:
                t=time.perf_counter();q,info=complete_risk(rgb,d,rel,trust,calib,config);elapsed=time.perf_counter()-t
                expected=apply_prepared(prep,d,calib,config['field'],config['gate'],config['amplitude'])
                err=float(np.max(np.abs(q-expected)));assert err<2e-4,(s,name,err)
                checks.append(dict(scene=s,variant=name,max_abs_difference=err,runtime_seconds=elapsed,original_valid_unchanged=bool(np.array_equal(q[prep['valid']],d[prep['valid']]))))
                rows.append(dict(scene=s,family=family(s),variant=name,**metric(q,gt,calib,d)))
                if name=='deployment_refit':np.save(folder/'arrays'/f'{s}.npy',q)
            print(json.dumps(dict(done=i+1,total=len(scenes),scene=s)),flush=True)
        csvout(folder/'per_scene.csv',rows);csvout(folder/'runtime_checks.csv',checks)
        model=dict(config=selected,selection='stereo003 nested family gate/field selection; fit all15 development',
                   no_runtime_GT=True,no_change_to_original_valid=True,coverage=1.,development_evidence='stereo003 local_risk_harm0.0',
                   caveat='15 reused trainQ scenes; not independent test; adds stereo inputs')
        dump(OUT/'models/stereo_risk_recommended.json',model)
        dump(OUT/'models/stereo_risk_simple_component.json',dict(config=simple,selection='fixed_gaussian_strong component chosen after mechanism audit; development only',no_runtime_GT=True))
        summary={n:{k:float(np.mean([r[k] for r in rows if r['variant']==n])) for k in ['coverage','MAE_px','added_MAE_px','common_MAE_px','RMSE_px']} for n in ['outer_risk','deployment_refit']}
        finish(folder,meta,dict(summary=summary,equality_max_abs=max(r['max_abs_difference'] for r in checks),
            runtime_median_seconds=float(np.median([r['runtime_seconds'] for r in checks])),model='models/stereo_risk_recommended.json'))
        print(json.dumps(summary,indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
