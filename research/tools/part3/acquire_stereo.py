"""Official quarter-resolution training data for an independent five-scene screen."""
from common import *
import urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
SCENES=['Adirondack','Jadeplant','Motorcycle','PianoL','Playtable']
ASSETS=[('MiddEval3-data-Q.zip','a1411f283b523541e0d2e8b3a1dd6618974a0e539aea0122490791a041fffc09','data'),('MiddEval3-GT0-Q.zip','489b6a4015951a3c865aa54c0f37dcb648b5d0efad8019264e22499cef35ca45','gt')]
DEST=ROOT/'sources/datasets/middlebury-pilot'
def one(asset):
    filename,expected,kind=asset;target=DEST/filename;DEST.mkdir(parents=True,exist_ok=True)
    if not target.exists():
        part=target.with_suffix('.zip.part');started=time.monotonic()
        request=urllib.request.Request('https://vision.middlebury.edu/stereo/submit3/zip/'+filename,headers={'User-Agent':'Mozilla/5.0','Referer':'https://vision.middlebury.edu/stereo/eval3/','Range':'bytes=0-'})
        with urllib.request.urlopen(request,timeout=30) as response,part.open('wb') as f:
            length=int(response.headers.get('Content-Length',0))
            if length>220000000:raise ValueError(f'archive exceeds current bounded acquisition: {length}')
            while True:
                if time.monotonic()-started>150:raise TimeoutError('bounded archive download exceeded 150 seconds')
                chunk=response.read(1048576)
                if not chunk:break
                f.write(chunk)
        assert sha(part)==expected,'archive checksum differs from teammate pinned downloader'
        part.rename(target)
    assert sha(target)==expected
    selected=[]
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for item in z.infolist():
            pieces=Path(item.filename).parts
            if len(pieces)!=4 or pieces[0]!='MiddEval3' or pieces[1]!='trainingQ' or pieces[2] not in SCENES:continue
            if pieces[-1] not in ['im0.png','im1.png','calib.txt','disp0GT.pfm','mask0nocc.png']:continue
            output=DEST/kind/pieces[2]/pieces[-1];output.parent.mkdir(parents=True,exist_ok=True)
            if not output.exists():output.write_bytes(z.read(item))
            selected.append({'path':str(output.relative_to(ROOT)),'sha256':sha(output)})
    return {'archive':filename,'bytes':target.stat().st_size,'sha256':expected,'kind':kind,'selected':selected}
def main():
    results=list(ThreadPoolExecutor(max_workers=2).map(one,ASSETS))
    for scene in SCENES:
        assert (DEST/'data'/scene/'im0.png').exists();assert (DEST/'gt'/scene/'disp0GT.pfm').exists()
    result={'status':'ready','scenes':SCENES,'scope':'independent mechanism screen; not teammate original run; nonrandom scenes include known difficult cases','checksum_provenance':'teammate downloader at local repository commit 91dfedc461382e40598ae4be7becc4823c4ba318','assets':results,'completed_utc':stamp()}
    dump(OUT/'stereo-assets.json',result);event('stereo_assets_ready',scenes=SCENES);print(json.dumps({'status':'ready','bytes':[x['bytes'] for x in results],'selected_files':[len(x['selected']) for x in results]}),flush=True)
if __name__=='__main__':main()
