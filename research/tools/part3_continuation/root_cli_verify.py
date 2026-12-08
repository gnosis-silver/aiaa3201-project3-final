"""Real stereo CLI and development data/version safeguards, without refitting."""
from core import *
from stereo_runtime import complete_risk
from stereo_develop import family
from aiaa3201_depth.common import parse_middlebury_calibration
import cv2,subprocess,argparse

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='root-cli-001');args=ap.parse_args()
    folder,meta=start(args.name,'root',dict(purpose='real stereo CLI reproduction; immutable dataset and input-inference guards'))
    try:
        inputs=folder/'inputs';inputs.mkdir();scene='Piano';ds=ROOT/'sources/datasets/middlebury-pilot'
        with np.load(previous.PILOTS/'stereo-002/arrays'/f'{scene}.npz') as a:d=a['sgbm'];rel=a['relative'];trust=a['trusted']
        rgb=cv2.cvtColor(cv2.imread(str(ds/'data'/scene/'im0.png')),cv2.COLOR_BGR2RGB);calib=parse_middlebury_calibration(ds/'data'/scene/'calib.txt')
        for name,value in [('disparity',d),('relative',rel),('trusted',trust)]:np.save(inputs/(name+'.npy'),value)
        cv2.imwrite(str(inputs/'image.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR));dump(inputs/'calibration.json',calib)
        output=folder/'stereo.npy';cmd=[sys.executable,str(Path(__file__).parent/'run.py'),'stereo','--rgb',str(inputs/'image.png'),'--disparity',str(inputs/'disparity.npy'),'--relative',str(inputs/'relative.npy'),'--trusted',str(inputs/'trusted.npy'),'--calibration',str(inputs/'calibration.json'),'--output',str(output)]
        t=time.perf_counter();run=subprocess.run(cmd,capture_output=True,text=True);(folder/'cli_log.txt').write_text(run.stdout+'\n'+run.stderr,encoding='utf-8');assert run.returncode==0
        config=json.loads((OUT/'models/stereo_risk_recommended.json').read_text(encoding='utf-8'))['config'];expected,info=complete_risk(rgb,d,rel,trust.astype(bool),calib,config)
        assert np.array_equal(expected,np.load(output));assert not json.loads(output.with_suffix('.npy.json').read_text(encoding='utf-8')).get('GT_input')
        inputs_only_seconds=time.perf_counter()-t
        datahash=sha(legacy.DATA);assert datahash==manifest()['data_sha256']
        assert sha(legacy.SPLITS)==manifest()['split_sha256']
        dev=set(manifest()['development_ids']);inference=[]
        for name in ['structure-infer-dav2-001','structure-infer-multires-001']:
            r=json.loads((OUT/name/'run.json').read_text(encoding='utf-8'));assert set(r['config']['ids'])<=dev and r['config']['ground_truth_read'] is False
            assert json.loads((OUT/name/'result.json').read_text(encoding='utf-8'))['no_GT_read']
            inference.append(dict(run=name,ids=len(r['config']['ids']),all_development=True,no_GT_read=True))
        equal=0
        for idx in dev:
            low=np.load(OUT/'structure-infer-multires-001/level2'/f'{idx:04d}.npy');raw=legacy.pred(idx)
            equal+=int(np.array_equal(low,raw))
        finish(folder,meta,dict(stereo_CLI_exact=True,CLI_and_API_seconds=inputs_only_seconds,NYU_HDF5_sha256=datahash,
              original_dataset_and_splits_unchanged=True,additional_inference_scope=inference,
              resolution2_identical_to_baseline_images=equal,total_development=len(dev),no_test_image_or_GT_read=True))
        print(json.dumps(dict(stereo_CLI_exact=True,resolution2_equal=equal)),flush=True)
    except Exception:fail(folder,meta);raise
if __name__=='__main__':main()
