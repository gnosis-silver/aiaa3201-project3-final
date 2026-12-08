"""Byte-hash audit of original development predictions and prior methods."""
from core import *


def main():
    m=manifest();first=OUT/'application-subject-001/run.json'
    baseline_meta=json.loads(first.read_text(encoding='utf-8'))
    folder,meta=start('application-integrity-002','application',dict(reference=str(first),supersedes_incomplete_audit='application-integrity-001 source_files0 on Windows separators; prediction/model checks valid',
        no_array_decode=True,checks=['all795 original prediction byte hashes','previous science code hashes vs first application run','previous005/004 model bytes']))
    try:
        predictions={str(i):sha(legacy.BASELINE/'raw_predictions'/f'{i:04d}.npy') for i in m['development_ids']}
        previous_paths=[p for p in baseline_meta['source_sha256'] if p.replace('\\','/').startswith('tools/part3_development/') or p.replace('\\','/') in ['tools/part3/common.py','tools/part2/evaluate_nyu.py']]
        assert len(previous_paths)>=3,'empty prior source audit rejected'
        source={p:sha(ROOT/p)==baseline_meta['source_sha256'][p] for p in previous_paths}
        models={'application005':sha(OLD/'models/application_recommended.json')==baseline_meta['config']['old005_model_sha256'],
                'calibration004':sha(OLD/'calibration-004/result.json')==baseline_meta['config']['calibration_sha256']}
        checks=dict(original795_prediction_hashes_unchanged=predictions==m['prediction_sha256'],ID451_included='451' in predictions,
            prior_science_code_unchanged=all(source.values()),prior_method_model_unchanged=all(models.values()),
            no_array_decode=True,no_test_row_decode=True,cache_files=len(predictions),source_files=len(source))
        assert all(checks[k] for k in ['original795_prediction_hashes_unchanged','ID451_included','prior_science_code_unchanged','prior_method_model_unchanged'])
        finish(folder,meta,dict(checks=checks,source_checks=source,model_checks=models,prediction_sha256=predictions,
            limits='HDF5 GT/data bytes not rehashed by this child; shared root final audit owns that check. No claim of test evaluation.'))
        print(json.dumps(dict(completed=meta['name'],checks=checks)))
    except Exception:fail(folder,meta);raise


if __name__=='__main__':main()
