"""Bind tested deployable calibration models, runtime code, and evidence."""
from __future__ import annotations
from core import *
import argparse

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--runs',nargs='+',required=True);ap.add_argument('--validation',nargs='+',required=True)
    ap.add_argument('--report',required=True);ap.add_argument('--name',required=True);ap.add_argument('--recommended-model',type=Path,required=True)
    ap.add_argument('--note',required=True);a=ap.parse_args()
    folder,meta=start(a.name,'calibration',dict(runs=a.runs,validation=a.validation,report=a.report,recommended_model=str(a.recommended_model),
        recommendation_note=a.note,binding_only=True))
    try:
        models={};evidence={};tested=[];validated_results={};validated_methods={}
        for name in a.validation:
            path=OUT/name/'result.json';r=json.loads(path.read_text(encoding='utf-8'));assert r['passed']
            vm=json.loads((OUT/name/'run.json').read_text(encoding='utf-8'))
            for relative in ['tools/part3_continuation/calibration_cli.py','tools/part3_continuation/calibration_models.py']:
                assert vm['source_sha256'][relative.replace('/',chr(92)) if relative.replace('/',chr(92)) in vm['source_sha256'] else relative]==sha(ROOT/relative), 'rerun validation after runtime code changes'
            validation_source=vm['config']['source'];validated_results[validation_source]=r['source_result_sha256']
            replays=r['checks']['CLI_replays'];validated_methods[validation_source]=set(replays)
            for replay in replays.values():
                assert replay['exact_array_match'] and replay['overwrite_rejected'] and replay['hash_sidecar_matches']
                for runtime_name,expected in replay['runtime']['runtime_sha256'].items():
                    assert sha(ROOT/'tools/part3_continuation'/runtime_name)==expected, 'CLI-recorded runtime must match the bound runtime'
            tested.append(dict(run=name,result_sha256=sha(path),source_run=validation_source,
                source_result_sha256=r['source_result_sha256'],passed=True,validated_runtime_matches_current=True))
        for name in a.runs:
            path=OUT/name/'result.json';r=json.loads(path.read_text(encoding='utf-8'));assert r['no_test_access']
            assert validated_results.get(name)==sha(path), 'each exported run requires validation bound to its exact result'
            assert set(r['model_paths'])<=validated_methods[name], 'every exported method requires an exact CLI replay'
            evidence[name]=dict(result_sha256=sha(path),run_sha256=sha(OUT/name/'run.json'))
            for method,relative in r['model_paths'].items():
                mp=ROOT/relative;cfg=json.loads(mp.read_text(encoding='utf-8'))
                assert cfg['model']==r['deployment'][method]['model']
                models[name+'/'+method]=dict(path=relative,sha256=sha(mp),kind=cfg['model']['kind'],family=cfg['model']['family'],
                    feature_set=cfg['model'].get('feature_set'),requires_rgb=cfg['model'].get('requires_rgb',False),
                    coefficient_shrink=cfg['model'].get('coefficient_shrink',1.),scope='all795 deployment refit; not outer evaluation')
        recommended=a.recommended_model.resolve();assert any((ROOT/v['path']).resolve()==recommended for v in models.values())
        runtime={str(p.relative_to(ROOT)):sha(p) for p in [ROOT/'tools/part3_continuation/calibration_cli.py',ROOT/'tools/part3_continuation/calibration_models.py']}
        report=OUT/a.report;assert (report/'REPORT.md').exists() and (report/'REPORT.html').exists()
        report_result=json.loads((report/'result.json').read_text(encoding='utf-8'))
        report_inputs=report_result['source_results_sha256']
        assert all(value['result_sha256'] in report_inputs.values() for value in evidence.values()), 'report must use the exact exported results'
        assert (ROOT/report_result['recommended_model']).resolve()==recommended, 'report and binding must recommend the same exact model'
        binding=dict(models=models,evidence=evidence,validation=tested,runtime_sha256=runtime,
            report=dict(path=a.report,markdown_sha256=sha(report/'REPORT.md'),html_sha256=sha(report/'REPORT.html')),
            recommended=dict(path=str(recommended.relative_to(ROOT)),sha256=sha(recommended),reason=a.note,
                status='current development recommendation, not team final or independent test selection'),
            inputs='480x640 original metric positive finite depth; aligned RGB where required; never double-apply004',
            no_test_access=True,ID451_included=True)
        dump(folder/'DEPLOYMENT_BINDING.json',binding);finish(folder,meta,dict(binding='DEPLOYMENT_BINDING.json',models=len(models),no_test_access=True))
        print(str(folder/'DEPLOYMENT_BINDING.json'),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
