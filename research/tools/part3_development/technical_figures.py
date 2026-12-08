"""Scientific figures and representative/adverse outputs using matched scales."""
from dev_core import *
from depth_curve import apply_map
from stereo_complete import complete,usable
from stereo_develop import family,metric
from aiaa3201_depth.common import read_pfm,parse_middlebury_calibration
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def label(im,text):
    canvas=np.zeros((im.shape[0]+30,im.shape[1],3),np.uint8);canvas[30:]=im
    cv2.putText(canvas,text,(4,21),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA);return canvas
def color(depth,maximum):return cv2.applyColorMap(np.uint8(np.clip(depth/maximum,0,1)*255),cv2.COLORMAP_INFERNO)
def main():
    folder,meta=start('technical-figures-001','visual',dict(scope='development evidence; favorable, ordinary and adverse examples; same color scale',calibration='outer-fold predictions',stereo='outer-family predictions'))
    try:
        calibrated={int(r['id']):r for r in csv.DictReader((OUT/'calibration-004/recommended.csv').open())}
        base={int(r['id']):r for r in csv.DictReader((OUT/'calibration-002/baseline.csv').open())}
        ordered=sorted(base,key=lambda i:float(calibrated[i]['AbsRel'])-float(base[i]['AbsRel']));selected=[ordered[0],ordered[len(ordered)//2],ordered[-1],451]
        cal=json.loads((OUT/'calibration-004/result.json').read_text(encoding='utf-8'));m=manifest();examples=[]
        for idx,rgb,g,p in nyu_rows(selected,True):
            model=cal['parameters'][str(m['fold_by_id'][str(idx)])]['recommended'];q=apply_map(p,model)
            frames=[label(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),f'ID{idx} RGB'),label(color(g,10),'GT 0-10m'),label(color(p,10),'raw 0-10m'),label(color(q,10),'corrected outer-fold 0-10m')]
            cv2.imwrite(str(folder/f'calibration_{idx:04d}.jpg'),np.hstack(frames))
            examples.append(dict(type='calibration',id=idx,raw_AbsRel=float(base[idx]['AbsRel']),new_AbsRel=float(calibrated[idx]['AbsRel'])))
        x=np.linspace(.001,10,2000,dtype=np.float32)[None,:];fig,ax=plt.subplots(figsize=(7,4.5));ax.plot(x.ravel(),x.ravel(),'k--',label='Identity')
        model=json.loads((OUT/'models/depth_recommended.json').read_text(encoding='utf-8'))['model'];ax.plot(x.ravel(),apply_map(x,model).ravel(),label='Recommended (all795 refit)')
        mm=json.loads((OUT/'models/depth_mean_focused.json').read_text(encoding='utf-8'))['model'];ax.plot(x.ravel(),apply_map(x,mm).ravel(),label='Mean-focused alternative')
        ax.set(xlabel='Raw predicted distance (m)',ylabel='Corrected distance (m)',title='Monotone calibration maps; development fitted');ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(folder/'calibration_curves.png',dpi=160);plt.close(fig)
        stereo=json.loads((OUT/'stereo-006/result.json').read_text(encoding='utf-8'));source=ROOT/'sources/datasets/middlebury-pilot'
        for scene in ['Jadeplant','Piano','Teddy']:
            a=np.load(PILOTS/'stereo-002/arrays'/f'{scene}.npz');d=a['sgbm'];rel=a['relative'];trust=a['trusted'].astype(bool);data=source/'data'/scene;c=parse_middlebury_calibration(data/'calib.txt');gt=read_pfm(source/'gt'/scene/'disp0GT.pfm').squeeze();rgb=cv2.cvtColor(cv2.imread(str(data/'im0.png')),cv2.COLOR_BGR2RGB)
            chosen=stereo['chosen'][family(scene)];field=chosen['field'];cfg=dict(stereo['config']);rc=dict(cfg['residual']);rc['strength']=chosen['amplitude']
            if field.startswith('heat'):rc.update(steps=int(field[4:]));rc.pop('method',None)
            else:rc.update(method='gaussian',sigma=float(field[8:]))
            cfg['residual']=rc;q,info=complete(rgb,d,rel,trust,c,cfg);old=np.where(usable(d,c),d,a['proposed'])
            rows=[label(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),scene+' RGB'),label(color(gt,c['ndisp']),'GT disparity'),label(color(old,c['ndisp']),'old mono fill'),label(color(q,c['ndisp']),'new outer-family fill')]
            cv2.imwrite(str(folder/f'stereo_{scene}.jpg'),np.hstack(rows))
            masks=np.isfinite(gt)&(gt>0)&~usable(d,c);errors=[]
            for title,z in [('old hole error 0-10px',old),('new hole error 0-10px',q)]:
                im=cv2.applyColorMap(np.uint8(np.clip(np.abs(z-gt)/10,0,1)*255),cv2.COLORMAP_MAGMA);im[~masks]=0;errors.append(label(im,title))
            cv2.imwrite(str(folder/f'stereo_{scene}_hole_errors.jpg'),np.hstack(errors))
            examples.append(dict(type='stereo',scene=scene,old=metric(old,gt,c,d),new=metric(q,gt,c,d),config=cfg))
        finish(folder,meta,dict(examples=examples,visual_review_pending=True));print(json.dumps(dict(examples=len(examples))),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
