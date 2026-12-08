"""Meaningful input-only invariants and real inference/CLI reproduction checks."""
from core import *
from stereo_runtime import complete_risk
from structure_refine import inference
from video_runtime import fuse,RECOMMENDED
import cv2,subprocess
import argparse

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='root-validation-002');args=ap.parse_args()
    folder,meta=start(args.name,'root',dict(purpose='invariants, deployment CLI reproduction, source immutability, no test image reads'))
    try:
        checks=[]
        def check(name,condition,**details):
            if not bool(condition):raise AssertionError(name)
            checks.append(dict(name=name,passed=True,**details))
        # Bounded changes, stationary sequences and no support are physical
        # interface properties, not replicas of optimizer implementation.
        rng=np.random.default_rng(SEED);h,w=40,60
        current=np.tile(np.linspace(0,1,w,dtype=np.float32),(h,1));prior=np.ones_like(current)
        visible=np.ones_like(current,bool);confidence=np.ones_like(current)
        q=fuse(current,prior,visible,confidence,RECOMMENDED)
        check('temporal max per-frame correction <=.02',np.max(np.abs(q-current))<=.020001)
        step=np.zeros_like(current);step[:,w//2:]=1
        q=fuse(step,prior,visible,confidence,RECOMMENDED)
        grad=np.hypot(cv2.Sobel(step,cv2.CV_32F,1,0)/8,cv2.Sobel(step,cv2.CV_32F,0,1)/8)
        check('temporal edge correction <=.003',np.max(np.abs(q-step)[grad>.03])<=.003001)
        visible[:,::2]=False;q=fuse(current,prior,visible,confidence,RECOMMENDED)
        check('newly exposed or unsupported pixels use current exactly',np.array_equal(q[~visible],current[~visible]))
        q=fuse(current,current,visible,confidence,RECOMMENDED)
        check('stationary depth unchanged',np.array_equal(q,current))
        try:fuse(current,prior,visible,np.full_like(current,np.nan),RECOMMENDED)
        except ValueError:check('invalid temporal confidence rejected',True)
        else:raise AssertionError('invalid temporal confidence accepted')
        # Empty anchor support still has a deterministic legal completion.
        d=np.full((40,60),-1,np.float32);d[:,:8]=5;rel=np.tile(np.arange(60,dtype=np.float32),(40,1));rgb=np.zeros((40,60,3),np.uint8)
        c=dict(field='gaussian40',gate='surrogate_global',self_mix=0,amplitude=2.75);cal=dict(doffs=0,ndisp=64)
        q,info=complete_risk(rgb,d,rel,np.zeros_like(d,bool),cal,c);old=d>0
        check('zero trusted anchors legal fallback and valid stereo invariant',np.isfinite(q).all() and (q>0).all() and np.array_equal(q[old],d[old]))
        q,info=complete_risk(rgb,np.full_like(d,-1),rel,np.zeros_like(d,bool),cal,c)
        check('all invalid stereo still gets explicit finite fallback',np.isfinite(q).all() and (q>0).all())
        # Endpoint transfer must preserve a flat metric map, and relative guide
        # arbitrary positive scale/offset must not inject a metric scale.
        spec=json.loads((OUT/'models/structure_recommended.json').read_text())['config']
        p=np.full((480,640),2,np.float32);rgb=np.zeros((480,640,3),np.uint8);rel=rng.random(p.shape,dtype=np.float32)
        q=inference(rgb,p,rel,spec);check('structure preserves a constant metric field',np.max(np.abs(q-p))<2e-6)
        p=np.tile(np.linspace(1,6,640,dtype=np.float32),(480,1));rgb=np.uint8(rng.random((480,640,3))*255)
        q1=inference(rgb,p,rel,spec);q2=inference(rgb,p,2*rel+5,spec)
        check('structure ignores positive affine relative-guide scale',np.max(np.abs(q1-q2))<2e-4,max_abs=float(np.max(np.abs(q1-q2))))
        check('structure log change bounded',np.max(np.abs(np.log(q1/p)))<=spec['limit']*spec['strength']+2e-6)
        # Real array CLI reproduction, no labels passed to any runtime.
        inputs=folder/'inputs';inputs.mkdir();idx=int(manifest()['local160_ids'][0])
        item=next(nyu_rows([idx],True));_,im,_,depth=item
        rel=np.load(previous.PILOTS/'dav2-001/arrays'/f'{idx:04d}.npy');cv2.imwrite(str(inputs/'image.png'),cv2.cvtColor(im,cv2.COLOR_RGB2BGR));np.save(inputs/'depth.npy',depth);np.save(inputs/'relative.npy',rel)
        output=folder/'structure.npy';cmd=[sys.executable,str(Path(__file__).parent/'run.py'),'structure','--rgb',str(inputs/'image.png'),'--depth',str(inputs/'depth.npy'),'--relative',str(inputs/'relative.npy'),'--output',str(output)]
        run=subprocess.run(cmd,capture_output=True,text=True);(folder/'cli_stdout.txt').write_text(run.stdout+'\n'+run.stderr,encoding='utf-8');check('structure CLI success',run.returncode==0,returncode=run.returncode)
        expected=inference(im,depth,rel,spec);actual=np.load(output);check('structure CLI reproduces API',np.array_equal(actual,expected))
        fingerprint=sha(output);again=subprocess.run(cmd,capture_output=True,text=True)
        check('CLI refuses overwrite without changing bytes',again.returncode!=0 and sha(output)==fingerprint)
        for key in ['current','warped_previous','visible','confidence']:
            value=dict(current=current,warped_previous=prior,visible=visible,confidence=confidence)[key];np.save(inputs/(key+'.npy'),value)
        output=folder/'temporal.npy';cmd=[sys.executable,str(Path(__file__).parent/'run.py'),'temporal-frame','--current',str(inputs/'current.npy'),'--warped-previous',str(inputs/'warped_previous.npy'),'--visible',str(inputs/'visible.npy'),'--confidence',str(inputs/'confidence.npy'),'--output',str(output)]
        run=subprocess.run(cmd,capture_output=True,text=True);check('temporal CLI reproduces API',run.returncode==0 and np.array_equal(np.load(output),fuse(current,prior,visible,confidence,RECOMMENDED)))
        # Retained originals, all795 prediction bytes and old methods.
        m=manifest();unchanged=all(sha(legacy.BASELINE/'raw_predictions'/f'{int(i):04d}.npy')==value for i,value in m['prediction_sha256'].items())
        check('all795 original predictions immutable',unchanged,count=len(m['prediction_sha256']))
        oldmethods=json.loads((OLD/'CURRENT_METHODS.json').read_text(encoding='utf-8'));oldhash=oldmethods['method_source_sha256']
        check('all old scientific implementation hashes immutable',all(sha(ROOT/p)==v for p,v in oldhash.items()),count=len(oldhash))
        control=json.loads((OUT/'protected_test_controls.json').read_text())
        check('test runner and control files unchanged',all(sha(ROOT/p)==v for p,v in control.items()),count=len(control))
        check('NYU795 manifest excludes every nondevelopment ID',set(m['development_ids'])==set(legacy.development_ids()) and 451 in m['development_ids'])
        dump(folder/'checks.json',checks);finish(folder,meta,dict(passed=len(checks),checks=checks,no_test_image_or_GT_access=True))
        print(json.dumps(dict(passed=len(checks)),indent=2),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
