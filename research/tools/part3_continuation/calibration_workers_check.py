"""Check process-isolated one-thread fits against the serial implementation."""
from __future__ import annotations
from core import *
from calibration_models import *
sys.path.insert(0,str(Path(__file__).resolve().parent))
from calibration_develop import samples,ctx_for,candidate_fits,BASE_RUN,FEATURE_RUN
import argparse

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',required=True);ap.add_argument('--backend',choices=['thread','process'],default='thread');a=ap.parse_args()
    folder,meta=start(a.name,'calibration',dict(question='same inputs/objective: serial vs two one-thread candidate workers',pixels=4096,backend=a.backend,test_access=False))
    try:
        assert all(os.environ.get(k)=='1' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'])
        ids,fold,p,g=samples(4096)
        with np.load(OUT/FEATURE_RUN/'features.npz',allow_pickle=False) as arr:x=arr['x']
        bm=json.loads((OUT/BASE_RUN/'result.json').read_text(encoding='utf-8'))
        ctx=ctx_for((0,1),ids,fold,p,g,x,bm['models']);val=ctx_for((0,),ids,fold,p,g,x,bm['models'],validation=1)
        cfgs=[]
        for family in FAMILY_BOUNDS:
            for fs in [None,'layout']:
                cfgs.append(dict(family=family,feature_set=fs,regularization=.001 if fs else 0.,far_weight=0.,harm_weight=.75,mse_weight=.015))
        runs={};times={}
        for workers in [1,2]:
            print(json.dumps(dict(stage='workers_check',workers=workers,backend=a.backend)),flush=True)
            started=time.perf_counter();runs[workers]=list(candidate_fits(ctx,cfgs,160,workers,a.backend));times[workers]=time.perf_counter()-started
        checks=[]
        for serial,parallel in zip(runs[1],runs[2]):
            j,model,info=serial;pj,pm,pi=parallel;assert pj==j
            co=predict_coefficients(model,val['x']);pc=predict_coefficients(pm,val['x'])
            maxdiff=float(np.max(np.abs(co-pc)));assert maxdiff<1e-10,(j,maxdiff)
            eq=bool(np.array_equal(evaluate(val,model['family'],co)[3],evaluate(val,pm['family'],pc)[3]));assert eq
            assert abs(info['objective']-pi['objective'])<1e-12
            checks.append(dict(candidate=j,**cfgs[j],coefficient_max_difference=maxdiff,exact_validation_depth_match=eq,
                serial_fit=info,parallel_fit=pi))
        finish(folder,meta,dict(passed=True,checks=checks,seconds=times,source_sample_sha256=sha(OLD/'calibration-003/samples.npz'),no_test_access=True))
        print(json.dumps(safe(dict(passed=True,seconds=times,checks=checks)),ensure_ascii=False,indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
