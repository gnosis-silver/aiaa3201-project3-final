"""Compare final renderer with actual evaluation source snapshots on RGB fixtures."""
from core import *
import importlib.util
import cv2


def main():
    from application_render import render,matched_simple
    model=OUT/'models/application_continued_002.json';cfg=json.loads(model.read_text(encoding='utf-8'))['config']
    fixture=OUT/'application-click-examples-004';examples=json.loads((fixture/'result.json').read_text(encoding='utf-8'))['cases']
    runs=['application-full-002','application-integration-002']
    folder,meta=start('application-source-equivalence-001','application',dict(model_sha256=sha(model),source_runs=runs,
        no_GT_decoded=True,goal='final renderer preserves exact outputs from immutable evaluation snapshots for deployed configuration'))
    try:
        records=[]
        for run in runs:
            source=OUT/run/'source_snapshot/part3_continuation_application_render.py'
            spec=importlib.util.spec_from_file_location('snapshot_'+run.replace('-','_'),source)
            module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            for e in examples:
                target=fixture/f"input_{e['id']:04d}"
                image=cv2.cvtColor(cv2.imread(str(target/'rgb.png')),cv2.COLOR_BGR2RGB).astype(np.float32)/255
                depth=np.load(target/'depth.npy',allow_pickle=False);point=tuple(e['point']);f=float(depth[point[1],point[0]])
                for sigma in [8,16]:
                    expected,old=module.render(image,depth,f,sigma,cfg,point,debug=True)
                    actual,current=render(image,depth,f,sigma,cfg,point,debug=True)
                    d=float(abs(expected-actual).max());assert d==0,'final selected renderer changed vs run snapshot'
                    for local in [False,True]:
                        q,_=module.matched_simple(old,local);r,_=matched_simple(current,local)
                        diff=float(abs(q-r).max());assert diff==0,'matched controls changed vs run snapshot'
                    records.append(dict(run=run,id=e['id'],sigma=sigma,max_RGB_difference=d,controls_exact=True,snapshot_sha256=sha(source)))
        finish(folder,meta,dict(checks=dict(source_snapshots_match_final=True,selected_RGB_exact=True,matched_controls_exact=True,
            cases=len(records),no_GT_decoded=True),records=records));print(json.dumps(dict(completed=meta['name'],cases=len(records))))
    except Exception:fail(folder,meta);raise


if __name__=='__main__':main()
