"""Representative and deliberately adverse examples; selection is for audit only."""
from core import *
import importlib.util

def local(name):
    spec=importlib.util.spec_from_file_location('visual_followup_'+name,Path(__file__).with_name(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def full_label(im,title):
    canvas=np.zeros((im.shape[0]+30,im.shape[1],3),np.uint8);canvas[30:]=im
    cv2.putText(canvas,title,(5,21),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
    return canvas

def main():
    folder,meta=start('visual-audit-001','visual_audit',dict(
        purpose='inspect improvements AND adverse cases; no parameter changes',
        app_ids=[623,1060,353],app_selection='best band / worst band / most foreground change in 136-image expansion at sigma16',
        calibration_selection='best/worst/median per-image AbsRel delta versus dense uniform_far3',
        metrics_do_not_depend_on_selection=True))
    try:
        app=local('application');cal=local('calibration');m=manifest();examples=[]
        for idx,rgb,g,p in nyu_rows([623,1060,353]):
            score=np.load(OLD/'gpu-002/arrays'/f'{idx:04d}.npz')['confidence']
            vv,_,_=app.render(rgb.astype(np.float32)/255,p,score,16,g,True,True)
            tiles=[full_label(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),f'ID{idx} RGB')]
            for key in ['protected_old','soft_g2_score0']:
                tiles.append(full_label(cv2.cvtColor(np.uint8(np.clip(vv[key],0,1)*255),cv2.COLOR_RGB2BGR),key))
            cv2.imwrite(str(folder/f'application_{idx:04d}.jpg'),np.hstack(tiles))
            # Full-sized crop is chosen by maximum change, not by whether the new result looks good.
            diff=np.mean(np.abs(vv['soft_g2_score0']-vv['protected_old']),2)
            scoremap=cv2.blur(diff,(96,96));cy,cx=np.unravel_index(np.argmax(scoremap),diff.shape)
            x0=int(np.clip(cx-96,0,p.shape[1]-192));y0=int(np.clip(cy-96,0,p.shape[0]-192))
            crop_tiles=[]
            images={'RGB':rgb.astype(np.float32)/255,**{k:vv[k] for k in ['protected_old','soft_g2_score0']}}
            for key,z in images.items():
                im=cv2.cvtColor(np.uint8(np.clip(z[y0:y0+192,x0:x0+192],0,1)*255),cv2.COLOR_RGB2BGR)
                crop_tiles.append(full_label(cv2.resize(im,(384,384)),key))
            cv2.imwrite(str(folder/f'application_{idx:04d}_crop.jpg'),np.hstack(crop_tiles))
            examples.append(dict(type='application',id=idx,crop_box=[x0,y0,192,192]))
        cr=json.loads((OUT/'calibration-002/result.json').read_text(encoding='utf-8'))
        def read(name):return {int(r['id']):r for r in csv.DictReader((OUT/'calibration-002'/f'{name}.csv').open())}
        uniform=read('uniform_far3');taper=read('taper_far3')
        order=sorted(uniform,key=lambda i:float(taper[i]['AbsRel'])-float(uniform[i]['AbsRel']))
        selected=[('best',order[0]),('median',order[len(order)//2]),('worst',order[-1])]
        for role,idx in selected:
            for _,rgb,g,p in nyu_rows([idx]):
                params=cr['parameters'][str(m['fold_by_id'][str(idx)])];a=params['scale']
                uu=cal.apply(p,a,params['selections']['uniform_far3']['spec'])
                tt=cal.apply(p,a,params['selections']['taper_far3']['spec'])
                tiles=[full_label(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),f'ID{idx} {role} RGB')]
                for title,z in [('GT',g),('raw',p),('uniform_far3',uu),('taper_far3',tt)]:
                    tiles.append(full_label(color_depth(z),title+' 0-10m'))
                cv2.imwrite(str(folder/f'calibration_{role}_{idx:04d}.jpg'),np.hstack(tiles))
                errors=[]
                for title,z in [('uniform_far3',uu),('taper_far3',tt)]:
                    e=np.abs(np.clip(z,.001,10)-g)/np.maximum(g,.001)
                    im=cv2.applyColorMap(np.uint8(np.clip(e/.5,0,1)*255),cv2.COLORMAP_MAGMA);im[~mask(g)]=0
                    errors.append(full_label(im,title+' AbsRel: 0-.5'))
                cv2.imwrite(str(folder/f'calibration_{role}_{idx:04d}_errors.jpg'),np.hstack(errors))
                examples.append(dict(type='calibration',role=role,id=idx,AbsRel_delta=float(taper[idx]['AbsRel'])-float(uniform[idx]['AbsRel'])))
        finish(folder,meta,dict(examples=examples,visual_observations_to_be_recorded_after_inspection=True))
        print(json.dumps(examples),flush=True)
    except Exception:fail(folder,meta);raise

if __name__=='__main__':main()
