"""Acquire official pinned DAv2 resources with bounded network calls and hashes."""
from common import *
import os, subprocess, urllib.request, traceback
REF='a561b849ebae10a6f5ef49e26c83cbbcd36c71bf'
REPO=ROOT/'sources/repositories/depth-anything-v2-pilot'
CKPT=ROOT/'sources/checkpoints/depth-anything-v2-small-pilot'
def get_json(url):
    with urllib.request.urlopen(url,timeout=30) as f:return json.load(f)
def main():
    meta={'scope':'official assets for B3 exploratory pilot','github_owner':'DepthAnything','github_repo':'Depth-Anything-V2','code_ref':REF,'started_utc':stamp(),'status':'acquiring'}
    dump(OUT/'dav2-assets.json',meta)
    try:
        if not REPO.exists():
            REPO.mkdir()
            for args in [['init'],['remote','add','origin','https://github.com/DepthAnything/Depth-Anything-V2.git'],['sparse-checkout','init','--cone'],['sparse-checkout','set','depth_anything_v2']]:
                subprocess.run(['git','-C',str(REPO),*args],check=True,timeout=30)
            subprocess.run(['git','-C',str(REPO),'-c','http.lowSpeedLimit=1024','-c','http.lowSpeedTime=30','fetch','--depth=1','--filter=blob:none','origin',REF],check=True,timeout=120)
            subprocess.run(['git','-C',str(REPO),'checkout','--detach','FETCH_HEAD'],check=True,timeout=120)
        actual=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
        assert actual==REF,(actual,REF)
        info=get_json('https://huggingface.co/api/models/depth-anything/Depth-Anything-V2-Small?blobs=true')
        rev=info['sha'];file='depth_anything_v2_vits.pth';entry=next(x for x in info['siblings'] if x['rfilename']==file)
        lfs=entry.get('lfs',{});expected=lfs.get('sha256') or lfs.get('oid');size=lfs.get('size') or entry.get('size')
        meta.update(huggingface_revision=rev,expected_sha256=expected,expected_bytes=size)
        dump(OUT/'dav2-assets.json',meta);CKPT.mkdir(parents=True,exist_ok=True)
        target=CKPT/file
        if not target.exists():
            part=target.with_suffix('.pth.part');n=part.stat().st_size if part.exists() else 0
            url=f'https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/{rev}/{file}?download=true'
            request=urllib.request.Request(url,headers={'Range':f'bytes={n}-'} if n else {})
            with urllib.request.urlopen(request,timeout=45) as response:
                if n and response.status!=206:raise ValueError('resume requires 206')
                with part.open('ab' if n else 'wb') as f:
                    while True:
                        block=response.read(1048576)
                        if not block:break
                        f.write(block)
            if size:assert part.stat().st_size==size,(part.stat().st_size,size)
            if expected:assert sha(part)==expected
            part.rename(target)
        if expected:assert sha(target)==expected
        meta.update(status='ready',checkpoint=str(target.relative_to(ROOT)),checkpoint_sha256=sha(target),checkpoint_bytes=target.stat().st_size,completed_utc=stamp())
        dump(OUT/'dav2-assets.json',meta);event('dav2_assets_ready',revision=rev,sha256=meta['checkpoint_sha256']);print(json.dumps(meta),flush=True)
    except Exception:
        meta.update(status='resource_error',error=traceback.format_exc(),ended_utc=stamp());dump(OUT/'dav2-assets.json',meta);event('dav2_resource_error',error=meta['error']);raise
if __name__=='__main__':main()
