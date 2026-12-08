"""Fresh full frames and identical spatial crops, including adverse cases."""
from dev_core import *
from focus_blur import render,sigmoid_alpha
import argparse

def labeled(image,title):
    bgr=cv2.cvtColor(np.uint8(np.clip(image,0,1)*255),cv2.COLOR_RGB2BGR)
    z=np.zeros((bgr.shape[0]+30,bgr.shape[1],3),np.uint8);z[30:]=bgr
    cv2.putText(z,title,(5,21),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA);return z
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='visual-002');ap.add_argument('--run',default='application-004');args=ap.parse_args()
    sel=json.loads((OUT/args.run/'selection.json').read_text(encoding='utf-8'));conf=sel['config']
    rr=list(csv.DictReader((OUT/args.run/'per_case.csv').open()));metric={}
    for r in rr:
        if float(r['sigma'])!=16:continue
        metric.setdefault(int(r['id']),{})[r['variant']]=float(r['reference_all_L1'])
    ordered=sorted(metric,key=lambda i:metric[i][sel['selected']]-metric[i]['protected_old'])
    extra=[ordered[0],ordered[len(ordered)//2],ordered[-1]];ids=sorted({145,353,623,1060,163,225,*extra})
    folder,meta=start(args.name,'visual',dict(ids=ids,adverse_previous_ids=[145,353,1060],selection='previous failure + favorable/median/adverse reference change; no effect on metric inclusion',config=conf))
    try:
        examples=[]
        for idx,rgb,g,p in nyu_rows(ids,True):
            image=rgb.astype(np.float32)/255;focus=float(np.quantile(crop(p),.35));old=render(image,p,focus,16,dict(sampling='old'));new=render(image,p,focus,16,conf)
            sheet=np.hstack([labeled(z,title) for title,z in [('RGB',image),('old protection',old),('new separate protection',new)]])
            cv2.imwrite(str(folder/f'application_{idx:04d}_full.jpg'),sheet)
            diff=np.mean(np.abs(new-old),2);smooth=cv2.blur(diff,(96,96));y,x=np.unravel_index(np.argmax(smooth),smooth.shape)
            x0=int(np.clip(x-96,0,p.shape[1]-192));y0=int(np.clip(y-96,0,p.shape[0]-192))
            tiles=[labeled(cv2.resize(z[y0:y0+192,x0:x0+192],(384,384)),name) for name,z in [('RGB',image),('old',old),('new',new)]]
            cv2.imwrite(str(folder/f'application_{idx:04d}_crop.jpg'),np.hstack(tiles))
            alpha=sigmoid_alpha(p,focus);an=sigmoid_alpha(p,focus+conf.get('shift',0))
            if conf.get('matte')=='foreground_boost':an=np.clip(alpha+conf['strength']*alpha**conf['power']*(1-alpha),0,1)
            depthcolor=cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(p/10,0,1)*255),cv2.COLORMAP_INFERNO),cv2.COLOR_BGR2RGB)/255
            maps=[('input depth 0-10m',depthcolor),('old foreground opacity',np.repeat(alpha[...,None],3,2)),('new foreground opacity',np.repeat(an[...,None],3,2))]
            cv2.imwrite(str(folder/f'application_{idx:04d}_maps.jpg'),np.hstack([labeled(z,t) for t,z in maps]))
            examples.append(dict(id=idx,focus=focus,crop_box=[x0,y0,192,192]))
        finish(folder,meta,dict(examples=examples,needs_actual_pixel_inspection=True));print(json.dumps(examples),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
