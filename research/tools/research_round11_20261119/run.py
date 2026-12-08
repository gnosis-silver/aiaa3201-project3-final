"""Run a second-view box-visibility experiment in separate stages."""
from __future__ import annotations

import argparse
from importlib.util import module_from_spec,spec_from_file_location
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
import traceback

HERE=Path(__file__).resolve().parent
TOOLS=HERE.parent
sys.path[:0]=[str(HERE),str(TOOLS/"research_20261118"),str(TOOLS/"research_round10_20261119")]
from protocol import ROOT,dev_core,event,fingerprints


def load_owned(name):
    spec=spec_from_file_location(name,HERE/f"{name}.py")
    module=module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


asset_module=load_owned("assets")
query_module=load_owned("queries")
stereo_module=load_owned("stereo")
synthetic_module=load_owned("synthetic")

OUTPUT=ROOT/"outputs/part3/round11-20261119"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("synthetic","queries","assets","score"))
    parser.add_argument("--attempt",type=int,required=True)
    parser.add_argument("--queries-attempt",type=int,default=1)
    parser.add_argument("--assets-attempt",type=int,default=1)
    parser.add_argument("--synthetic-attempt",type=int,default=1)
    args=parser.parse_args()
    if min(args.attempt,args.queries_attempt,args.assets_attempt,args.synthetic_attempt)<1:
        parser.error("attempt numbers must be positive")
    folder=OUTPUT/f"{args.stage}-{args.attempt:03}"
    folder.mkdir(parents=True)
    record=dict(status="running",stage=args.stage,pid=os.getpid(),started_utc=dev_core.stamp(),python=sys.executable,command=sys.argv)
    dev_core.dump(folder/"run.json",record)
    start=perf_counter()
    try:
        paths=[HERE/name for name in ("run.py","assets.py","queries.py","stereo.py","synthetic.py","PROTOCOL.md")]
        paths += [TOOLS/"research_round10_20261119"/"geometry.py",TOOLS/"research_20261118"/"protocol.py",
                  TOOLS/"research_20261118"/"stereo_experiment.py",TOOLS/"part3_development"/"dev_core.py",
                  TOOLS/"part3_development"/"stereo_develop.py"]
        for source in paths:
            target=folder/"source_snapshot"/source.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,target)
        record["source_sha256"]=fingerprints(paths)
        if args.stage=="synthetic":
            result=synthetic_module.evaluate(folder)
        elif args.stage=="queries":
            result=query_module.freeze(folder)
        elif args.stage=="assets":
            result=asset_module.acquire(folder)
        else:
            result=stereo_module.score(folder,OUTPUT/f"queries-{args.queries_attempt:03}",OUTPUT/f"assets-{args.assets_attempt:03}",
                                       OUTPUT/f"synthetic-{args.synthetic_attempt:03}")
        dev_core.dump(folder/"result.json",result)
        record["output_sha256"]=fingerprints(sorted(p for p in folder.iterdir() if p.is_file() and p.name!="run.json"))
        record["status"]="completed"
    except BaseException:
        record.update(status="failed",error=traceback.format_exc())
        raise
    finally:
        record.update(ended_utc=dev_core.stamp(),elapsed_s=perf_counter()-start)
        dev_core.dump(folder/"run.json",record)
        event(args.stage,status=record["status"],elapsed_s=record["elapsed_s"])


if __name__=="__main__":
    main()
