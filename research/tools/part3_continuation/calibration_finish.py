"""Recoverable sequential closeout after the active calibration fit completes."""
from __future__ import annotations
from core import *
import argparse,subprocess

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--suffix',required=True)
    ap.add_argument('--name',required=True);a=ap.parse_args();scripts=Path(__file__).resolve().parent
    source=OUT/a.source;config=json.loads((source/'run.json').read_text(encoding='utf-8'))
    assert config['workstream']=='calibration' and config['no_test_access']
    s=a.suffix;final='calibration-final-'+s;risk='calibration-risk-'+s
    validation='calibration-validation-'+s;risk_validation='calibration-risk-validation-'+s
    steps=[
        ('calibration_finalize.py',['--source',a.source,'--name',final]),
        ('calibration_analyze.py',['--source',a.source,'--final',final,'--name','calibration-evidence-'+s]),
        ('calibration_risk.py',['--source',a.source,'--name',risk]),
        ('calibration_analyze.py',['--source',risk,'--name','calibration-risk-evidence-'+s]),
        ('calibration_validate.py',['--source',final,'--name',validation]),
        ('calibration_validate.py',['--source',risk,'--name',risk_validation]),
        ('calibration_report.py',['--source',a.source,'--final',final,'--risk',risk,'--validation',validation,risk_validation,'--name','calibration-report-'+s]),
    ]
    folder,meta=start(a.name,'calibration',dict(source=a.source,sequential_steps=steps,wait_for_source_status='completed',
        scientific_inputs='saved development runs only, followed by registered development validation; no test options'))
    try:
        last=-1
        while True:
            current=json.loads((source/'run.json').read_text(encoding='utf-8'))
            if current['status']=='completed':break
            if current['status']!='running':raise RuntimeError('source fit did not complete: '+current['status'])
            minute=int(time.time()//60)
            if minute!=last:
                print(json.dumps(dict(utc=stamp(),stage='awaiting_development_fit',source=a.source,pid=current['pid'])),flush=True);last=minute
            time.sleep(10)
        results=[]
        for n,(script,args) in enumerate(steps):
            command=[sys.executable,str(scripts/script),*args]
            print(json.dumps(dict(utc=stamp(),stage='closeout_step',step=n+1,command=command)),flush=True)
            with (folder/f'step-{n+1:02d}.stdout.txt').open('w',encoding='utf-8') as output:
                proc=subprocess.run(command,stdout=output,stderr=subprocess.STDOUT)
            results.append(dict(step=n+1,command=command,exit_code=proc.returncode,stdout=f'step-{n+1:02d}.stdout.txt'))
            dump(folder/'steps_partial.json',results)
            if proc.returncode:raise RuntimeError(f'{script} exited {proc.returncode}; see step-{n+1:02d}.stdout.txt')
        finish(folder,meta,dict(source=a.source,source_result_sha256=sha(source/'result.json'),steps=results,report='calibration-report-'+s+'/REPORT.html',no_test_access=True))
        print(json.dumps(dict(utc=stamp(),stage='calibration_closeout_complete',report='calibration-report-'+s+'/REPORT.html')),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
