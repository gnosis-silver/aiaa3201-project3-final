"""Local parameter robustness audit; does not reselect the frozen application."""
from dev_core import *
from application_develop import evaluate_all,summaries

def main():
    m=manifest();ids=sorted(set(m['explore_ids']+m['check_ids']+m['extension_ids']))
    specs={'protected_old':dict(sampling='old')}
    specs.update({f'power{power}_strength{s}':dict(sampling='g2',matte='foreground_boost',power=power,strength=s) for power in [.8,1.,1.2] for s in [.35,.5,.65]})
    folder,meta=start('application-sensitivity-001','application',dict(ids=ids,specs=specs,configuration_reselection=False,purpose='robustness near fixed p1 strength.5',sigmas=[8,16]))
    try:
        rows=[]
        for n,(idx,rgb,g,p) in enumerate(nyu_rows(ids,True)):
            image=rgb.astype(np.float32)/255;focus=float(np.quantile(crop(p),.35))
            for sigma in [8,16]:
                rr,_,_=evaluate_all(image,p,g,focus,sigma,specs);rows.extend(dict(r,id=idx,role='explore' if idx in m['explore_ids'] else 'other') for r in rr)
            if n%20==0:print(json.dumps(dict(done=n+1)),flush=True)
        csvout(folder/'per_case.csv',rows);summary=summaries(rows);finish(folder,meta,dict(summary=summary,configuration_reselected=False))
        print(json.dumps({k:v['all'] for k,v in summary.items()},indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
