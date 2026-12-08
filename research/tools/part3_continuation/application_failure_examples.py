"""Show diagnostic worst cases after the selected version is frozen."""
from core import *
import argparse
import cv2
from application_render import render,matched_simple,OLD_CONFIG
from application_examples import panel


def rgb_prediction_rows(ids):
    legacy.assert_development(ids)
    with previous.h5py.File(legacy.DATA,'r') as source:
        for idx in ids:
            yield idx,source['images'][idx].transpose(2,1,0),legacy.pred(idx)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',required=True);ap.add_argument('--full',type=Path,required=True)
    ap.add_argument('--model',type=Path,required=True);a=ap.parse_args()
    with (a.full/'per_case.csv').open(encoding='utf-8',newline='') as f:records=list(csv.DictReader(f))
    records=[r for r in records if r['protocol']=='same_click' and r['context']=='raw' and float(r['sigma'])==16]
    by={(int(r['id']),r['variant']):r for r in records};config=json.loads(a.model.read_text(encoding='utf-8'))['config']
    deltas=[]
    for r in records:
        if r['variant']!='recommended':continue
        old=by[(int(r['id']),'old005')]
        if not r['foreground_RGB_change'] or not old['foreground_RGB_change']:continue
        deltas.append(dict(id=int(r['id']),foreground_damage_delta=float(r['foreground_RGB_change'])-float(old['foreground_RGB_change']),
            boundary_L1_delta=float(r['reference_band_L1'])-float(old['reference_band_L1']) if r['reference_band_L1'] and old['reference_band_L1'] else 0.))
    reasons={}
    for key in ['foreground_damage_delta','boundary_L1_delta']:
        for r in sorted([r for r in deltas if r[key]>1e-8],key=lambda x:x[key],reverse=True)[:3]:reasons.setdefault(r['id'],[]).append(key)
    ids=sorted(reasons);legacy.assert_development(ids)
    folder,meta=start(a.name,'application',dict(model_sha256=sha(a.model),evaluation_sha256=sha(a.full/'per_case.csv'),
        chosen_ids=ids,selection='top3 strictly positive foreground damage regressions and top3 strictly positive synthetic boundary L1 regressions vs005, same-click sigma16; empty axis omitted; visualization only, no reselect',
        no_new_GT_decode=True,no_test_access=True,maximum_CPU_threads=2))
    try:
        cases=[]
        for idx,rgb,p in rgb_prediction_rows(ids):
            rec=by[(idx,'recommended')];point=(int(rec['focus_point_x']),int(rec['focus_point_y']));focus=float(p[point[1],point[0]])
            image=rgb.astype(np.float32)/255;old=render(image,p,focus,16,OLD_CONFIG,point)
            result,state=render(image,p,focus,16,config,point,debug=True);simple,_=matched_simple(state);local,_=matched_simple(state,True)
            support=np.repeat(state['support'][...,None],3,axis=2)
            sheet=np.vstack([np.hstack([panel(image,f'ID{idx}: fixed auto click',point),panel(old,'Existing005'),panel(result,'Connected subject support')]),
                np.hstack([panel(simple,'Equal mean opacity global'),panel(local,'Equal area/opacity local'),panel(support,'Supported extent')])])
            cv2.imwrite(str(folder/f'failure_{idx:04d}.jpg'),cv2.cvtColor(sheet,cv2.COLOR_RGB2BGR))
            cases.append(dict(id=idx,reasons=reasons[idx],point=point,delta=next(r for r in deltas if r['id']==idx),
                metrics={v:by[(idx,v)] for v in ['old005','recommended','matched_simple','matched_local']}))
        finish(folder,meta,dict(cases=cases,limits='GT threshold diagnostics do not identify semantic object or optical preference; image choice not parameter selection'))
        print(json.dumps(dict(completed=a.name,chosen_ids=ids)))
    except Exception:fail(folder,meta);raise


if __name__=='__main__':main()
