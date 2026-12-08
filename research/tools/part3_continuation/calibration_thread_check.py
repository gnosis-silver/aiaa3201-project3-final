"""Check single-thread refits against saved two-thread outer checkpoints."""
from __future__ import annotations
from core import *
from calibration_models import *
sys.path.insert(0,str(Path(__file__).resolve().parent))
from calibration_develop import samples,ctx_for,BASE_RUN,FEATURE_RUN
import argparse

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--name',required=True);a=ap.parse_args()
    folder,meta=start(a.name,'calibration',dict(source=a.source,question='saved two-thread outer refit vs current one-thread refit; same objective and inputs'))
    try:
        assert all(os.environ.get(k)=='1' for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'])
        source=OUT/a.source;sr=json.loads((source/'run.json').read_text(encoding='utf-8'))
        models=json.loads((source/'parameters_partial.json').read_text(encoding='utf-8'))['0']
        ids,fold,p,g=samples(sr['config']['pixels'])
        with np.load(OUT/FEATURE_RUN/'features.npz',allow_pickle=False) as arr:x=arr['x']
        bm=json.loads((OUT/BASE_RUN/'result.json').read_text(encoding='utf-8'))
        ctx=ctx_for((0,),ids,fold,p,g,x,bm['models']);checks=[]
        for name,value in models.items():
            cfg=sr['config']['configs'][value['selected']['candidate']]
            mm,info=fit(ctx,maxiter=sr['config']['maxiter'],**cfg)
            prior=predict_coefficients(value['model'],x);current=predict_coefficients(mm,x)
            delta=float(np.abs(current-prior).max());assert delta<1e-9,(name,delta)
            assert abs(info['objective']-value['fit']['objective'])<1e-12
            checks.append(dict(method=name,max_coefficient_difference=delta,fit=info))
        finish(folder,meta,dict(passed=True,checks=checks,source_checkpoint_sha256=sha(source/'parameters_partial.json'),no_test_access=True))
        print(json.dumps(safe(dict(passed=True,checks=checks)),ensure_ascii=False,indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
