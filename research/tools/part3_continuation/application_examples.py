"""RGB-only illustrative clicks and exportable inference fixtures; no GT read."""
from core import *
import argparse
import cv2
from application_render import render,matched_simple,OLD_CONFIG,mapped_values

cv2.setNumThreads(2)
EXAMPLES={145:dict(point=(400,350),object='laptop'),
          353:dict(point=(420,285),object='piano body'),
          623:dict(point=(367,273),object='office chair')}


def panel(rgb,label,point=None):
    q=np.uint8(np.clip(rgb,0,1)*255).copy()
    if point:cv2.drawMarker(q,point,(255,80,30),cv2.MARKER_CROSS,16,2)
    cv2.rectangle(q,(0,0),(q.shape[1],26),(0,0,0),-1)
    cv2.putText(q,label,(8,19),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA)
    return q


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',required=True)
    ap.add_argument('--model',type=Path,required=True);ap.add_argument('--sigma',type=float,default=16.)
    a=ap.parse_args();model=json.loads(a.model.read_text(encoding='utf-8'));cfg=model['config']
    ids=list(EXAMPLES);legacy.assert_development(ids)
    folder,meta=start(a.name,'application',dict(examples=EXAMPLES,model=str(a.model),model_sha256=sha(a.model),sigma=a.sigma,
        selection='three prior documented failure images; clicked object chosen from RGB only; illustrative, not performance selection',
        no_GT_decoded=True,maximum_CPU_threads=2))
    try:
        records=[]
        with previous.h5py.File(legacy.DATA,'r') as source:
            for idx in ids:
                point=EXAMPLES[idx]['point'];rgb=source['images'][idx].transpose(2,1,0).astype(np.float32)/255
                depth=legacy.pred(idx);focus=float(depth[point[1],point[0]])
                base=render(rgb,depth,focus,a.sigma,OLD_CONFIG,point)
                result,state=render(rgb,depth,focus,a.sigma,cfg,point,debug=True)
                simple,_=matched_simple(state);local,_=matched_simple(state,True)
                support=np.repeat(state['support'][...,None],3,axis=2)
                difference=np.clip(abs(result-base)*5,0,1)
                old_alpha=np.repeat(state['old_alpha'][...,None],3,axis=2);new_alpha=np.repeat(state['alpha'][...,None],3,axis=2)
                sheet=np.vstack([np.hstack([panel(rgb,'Input: '+EXAMPLES[idx]['object'],point),panel(base,'Existing005'),panel(result,'Continued application')]),
                    np.hstack([panel(simple,'Equal mean opacity global'),panel(local,'Equal area/opacity local Gaussian'),panel(support,'Connected point support')]),
                    np.hstack([panel(old_alpha,'005 foreground opacity'),panel(new_alpha,'Continued foreground opacity'),panel(difference,'5x absolute difference vs005')])])
                cv2.imwrite(str(folder/f'click_{idx:04d}.jpg'),cv2.cvtColor(sheet,cv2.COLOR_RGB2BGR))
                target=folder/f'input_{idx:04d}';target.mkdir()
                rgb_path=target/'rgb.png';depth_path=target/'depth.npy';expected_path=target/'expected.npy'
                cv2.imwrite(str(rgb_path),cv2.cvtColor(np.uint8(np.rint(rgb*255)),cv2.COLOR_RGB2BGR))
                np.save(depth_path,depth,allow_pickle=False);np.save(expected_path,result,allow_pickle=False)
                rec=dict(id=idx,point=point,object=EXAMPLES[idx]['object'],focus_m=focus,subject=state['info'],
                    input_sha256=dict(rgb=sha(rgb_path),depth=sha(depth_path)),expected_sha256=sha(expected_path))
                dump(target/'case.json',rec);records.append(rec)
        finish(folder,meta,dict(cases=records,scope='illustrative object clicks, no semantic GT or optical-quality score',no_GT_decoded=True))
        print(json.dumps(dict(completed=a.name,cases=len(records))))
    except Exception:fail(folder,meta);raise


if __name__=='__main__':main()
