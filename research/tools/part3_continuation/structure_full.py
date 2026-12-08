"""Fixed structure recipe795 audit and multi-resolution comparisons, no final test."""
from core import *
from structure_refine import inference
from structure_continue import local_metric
from depth_curve import apply_map
import cv2,argparse

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='structure-004');args=ap.parse_args()
    m=manifest();ids=m['development_ids'];pm=previous.manifest();exp=set(pm['explore_ids']);prior=set(m['local160_ids'])
    selection=json.loads((OUT/'structure-003/selection.json').read_text());specs=selection['configs']
    cal=json.loads((OLD/'calibration-004/result.json').read_text())['parameters']
    multires=OUT/'structure-infer-multires-001';extra=OUT/'structure-infer-dav2-001/relative'
    assert json.loads((multires/'run.json').read_text())['status']=='completed'
    folder,meta=start(args.name,'structure',dict(ids=ids,specs=specs,selection='structure003 explore64 frozen;795 audit',
        additional_inference=['structure-infer-dav2-001','structure-infer-multires-001'],
        calibration='004 outer training-only curve for evaluation fold; no reselect on additional635',
        multires_levels=[2,8],scope='direct resolution controls and structure-only extension; no claim resolution change alone is an original innovation'))
    try:
        rows=[];changes=[];timings=[];(folder/'examples').mkdir()
        examples=set(sorted(pm['check_ids'])[:2]+[451,457,495,402])&set(ids)
        for n,(idx,rgb,g,p) in enumerate(nyu_rows(ids,True)):
            t=time.perf_counter();old=previous.PILOTS/'dav2-001/arrays'/f'{idx:04d}.npy'
            rel=np.load(old if old.exists() else extra/f'{idx:04d}.npy')
            low=np.load(multires/'level2'/f'{idx:04d}.npy');high=np.load(multires/'level8'/f'{idx:04d}.npy')
            vv={'baseline':p,'dav2_structure':inference(rgb,p,rel,specs['dav2']),
                'self_structure':inference(rgb,p,rel,specs['self']),
                'level2_direct':low,'level8_direct':high,
                'high_structure':inference(rgb,p,-np.log(np.maximum(high,.001)),dict(specs['dav2'],guide='dav2'))}
            for w in [.25,.5]:vv[f'level8_blend{w}']=p*(1-w)+high*w
            curve=cal[str(m['fold_by_id'][str(idx)])]['recommended']
            vv.update(calibration004=apply_map(p,curve),dav2_structure_cal004=apply_map(vv['dav2_structure'],curve),high_structure_cal004=apply_map(vv['high_structure'],curve))
            role='tuning64' if idx in exp else ('prior96' if idx in prior else 'additional635')
            for name,q in vv.items():
                rows.append(dict(id=idx,role=role,fold=m['fold_by_id'][str(idx)],variant=name,**local_metric(q,g)))
                changes.append(dict(id=idx,variant=name,changed_fraction=float(np.mean(np.abs(q-p)>1e-5)),mean_change_m=float(np.mean(np.abs(q-p)))))
            if idx in examples:
                tiles=[]
                for name,a in [('RGB',rgb),('GT',g),('UniDepth',p),('DAv2_structure',vv['dav2_structure']),('high_structure',vv['high_structure'])]:
                    im=cv2.cvtColor(a,cv2.COLOR_RGB2BGR) if name=='RGB' else cv2.applyColorMap(np.uint8(np.clip(a/10,0,1)*255),cv2.COLORMAP_INFERNO)
                    tile=np.zeros((268,320,3),np.uint8);tile[28:]=cv2.resize(im,(320,240));cv2.putText(tile,f'{idx} {name}',(4,19),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1);tiles.append(tile)
                cv2.imwrite(str(folder/'examples'/f'{idx:04d}.jpg'),np.hstack(tiles))
            timings.append(time.perf_counter()-t)
            if n%50==0:print(json.dumps(dict(done=n+1,total=len(ids),seconds_per_image=float(np.mean(timings)))),flush=True)
        csvout(folder/'per_image.csv',rows);csvout(folder/'changes.csv',changes);summary={}
        for name in sorted({r['variant'] for r in rows}):
            summary[name]={}
            for role in ['tuning64','prior96','additional635','all']:
                rr=[r for r in rows if r['variant']==name and (role=='all' or r['role']==role)];s=aggregate(rr)
                s.update({k:float(np.mean([r[k] for r in rr if r[k] is not None])) for k in ['edge_AbsRel','interior_AbsRel']});summary[name][role]=s
        dump(OUT/'models/structure_recommended.json',dict(config=specs['dav2'],selection='explore64 structure003; fixed795 development audit',
            input='matching RGB/UniDepth meter depth/DAv2 relative inverse depth; runtime no GT',additional_cost='DAv2vits inference required'))
        finish(folder,meta,dict(summary=summary,timing_median_seconds=float(np.median(timings)),no_test_access=True))
        print(json.dumps({k:v['all'] for k,v in summary.items()},indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
