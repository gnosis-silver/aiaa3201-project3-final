"""Registered application CLI reproduction and inference-only contract checks."""
from core import *
import argparse
import subprocess
import cv2
from application_render import render,mapped_values
sys.path.insert(0,str(Path(__file__).resolve().parent))
from application_develop import invariants


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',required=True)
    ap.add_argument('--model',type=Path,required=True);ap.add_argument('--fixtures',type=Path,required=True)
    a=ap.parse_args();cal=OLD/'models/depth_recommended.json'
    model=json.loads(a.model.read_text(encoding='utf-8'));curve=json.loads(cal.read_text(encoding='utf-8'))['model']
    examples=json.loads((a.fixtures/'result.json').read_text(encoding='utf-8'))['cases']
    folder,meta=start(a.name,'application',dict(model=str(a.model),model_sha256=sha(a.model),fixtures=str(a.fixtures),
        calibration_sha256=sha(cal),no_GT_decoded=True,tests='three RGB clicks x raw metric/click and calibrated metric/click, exact uint8 reproduction; overwrite refusal',
        calibration_scope='deployment curve for inference contract only; no evaluation scores'))
    try:
        checks=invariants();records=[];inputs={a.model,cal}
        for e in examples:
            target=a.fixtures/f"input_{e['id']:04d}";inputs.update([target/'rgb.png',target/'depth.npy'])
        before={str(p):sha(p) for p in inputs}
        for e in examples:
            target=a.fixtures/f"input_{e['id']:04d}";rgbpath=target/'rgb.png';depthpath=target/'depth.npy'
            rgb=cv2.cvtColor(cv2.imread(str(rgbpath)),cv2.COLOR_BGR2RGB).astype(np.float32)/255
            raw=np.load(depthpath,allow_pickle=False);point=tuple(e['point']);fixed=float(raw[point[1],point[0]])
            for calibrated in [False,True]:
                depth=mapped_values(raw,curve) if calibrated else raw
                for protocol in ['fixed_metric','same_click']:
                    focus=float(depth[point[1],point[0]]) if protocol=='same_click' else fixed
                    output=folder/f"case_{e['id']:04d}_{'cal' if calibrated else 'raw'}_{protocol}.png"
                    cmd=[sys.executable,'-B',str(Path(__file__).with_name('application_cli.py')),
                        '--rgb',str(rgbpath),'--depth',str(depthpath),'--model',str(a.model),'--sigma','16','--output',str(output)]
                    if protocol=='same_click':cmd+=['--focus-point',*map(str,point)]
                    else:cmd+=['--focus-m',str(fixed),'--anchor',*map(str,point)]
                    if calibrated:cmd+=['--calibration-model',str(cal)]
                    completed=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8')
                    (folder/(output.stem+'.log')).write_text(completed.stdout+completed.stderr,encoding='utf-8')
                    assert completed.returncode==0,completed.stderr
                    expected=render(rgb,depth,focus,16,model['config'],point,curve if calibrated else None)
                    actual=cv2.cvtColor(cv2.imread(str(output)),cv2.COLOR_BGR2RGB)
                    difference=int(np.max(abs(actual.astype(np.int16)-np.uint8(np.clip(expected,0,1)*255).astype(np.int16))))
                    assert difference==0,'CLI differs from direct inference'
                    provenance=json.loads(output.with_suffix('.png.json').read_text(encoding='utf-8'))
                    assert provenance['ground_truth_input'] is False and provenance['finite']
                    records.append(dict(id=e['id'],protocol=protocol,calibrated=calibrated,command=cmd,exit_code=completed.returncode,
                        uint8_max_difference=difference,output_sha256=sha(output),metadata_sha256=sha(output.with_suffix('.png.json'))))
        for control in ['matched_simple','matched_local']:
            cp=a.model.with_name('application_'+control+'_control.json')
            if not cp.exists():continue
            output=folder/f'case_{e["id"]:04d}_{control}.png'
            cmd=[sys.executable,'-B',str(Path(__file__).with_name('application_cli.py')),'--rgb',str(rgbpath),'--depth',str(depthpath),
                '--model',str(cp),'--sigma','16','--focus-point',*map(str,point),'--output',str(output)]
            completed=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8')
            (folder/(output.stem+'.log')).write_text(completed.stdout+completed.stderr,encoding='utf-8')
            assert completed.returncode==0,completed.stderr
            cc=json.loads(cp.read_text(encoding='utf-8'))['config']
            expected=render(rgb,raw,float(raw[point[1],point[0]]),16,cc,point)
            actual=cv2.cvtColor(cv2.imread(str(output)),cv2.COLOR_BGR2RGB)
            difference=int(np.max(abs(actual.astype(np.int16)-np.uint8(np.clip(expected,0,1)*255).astype(np.int16))))
            assert difference==0,'control CLI differs from direct inference'
            records.append(dict(id=e['id'],protocol='same_click',calibrated=False,control=control,command=cmd,exit_code=completed.returncode,
                uint8_max_difference=difference,output_sha256=sha(output),metadata_sha256=sha(output.with_suffix('.png.json'))))
        saved=sha(output);refusal=subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8')
        assert refusal.returncode!=0 and 'Refusing to replace' in refusal.stderr and sha(output)==saved
        checks.update(CLI_reproductions=len(records),CLI_exact=True,overwrite_refused=True,
            inference_fixtures_unchanged=before=={str(p):sha(p) for p in inputs},no_GT_decoded=True)
        assert checks['inference_fixtures_unchanged']
        dump(folder/'checks.json',checks);finish(folder,meta,dict(checks=checks,reproductions=records))
        print(json.dumps(dict(completed=a.name,checks=checks)))
    except Exception:fail(folder,meta);raise


if __name__=='__main__':main()
