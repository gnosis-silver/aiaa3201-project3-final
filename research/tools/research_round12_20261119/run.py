"""Run a sealed synthetic candidate-view selection experiment."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
import traceback

HERE=Path(__file__).resolve().parent
TOOLS=HERE.parent
sys.path[:0]=[str(HERE),str(TOOLS/"research_20261118"),str(TOOLS/"research_round11_20261119"),str(TOOLS/"research_round10_20261119")]
from protocol import ROOT,dev_core,event,fingerprints
from importlib.util import module_from_spec,spec_from_file_location

OUTPUT=ROOT/"outputs/part3/round12-20261119"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt",type=int,required=True)
    args=parser.parse_args()
    if args.attempt<1:parser.error("attempt number must be positive")
    folder=OUTPUT/f"synthetic-{args.attempt:03}"
    folder.mkdir(parents=True)
    record=dict(status="running",stage="synthetic",pid=os.getpid(),started_utc=dev_core.stamp(),python=sys.executable,command=sys.argv)
    dev_core.dump(folder/"run.json",record)
    start=perf_counter()
    try:
        sources=[HERE/name for name in ("run.py","geometry.py","synthetic.py","PROTOCOL.md")]
        sources.extend(TOOLS/path for path in (
            Path("research_20261118/protocol.py"),
            Path("part3_development/dev_core.py"),
            Path("part3/common.py"),
            Path("part3_continuation/calibration_models.py"),
        ))
        for source in sources:
            target=folder/"source_snapshot"/source.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,target)
        record["source_sha256"]=fingerprints(sources)
        spec=spec_from_file_location("round12_synthetic",HERE/"synthetic.py")
        module=module_from_spec(spec)
        spec.loader.exec_module(module)
        result=module.evaluate(folder)
        dev_core.dump(folder/"result.json",result)
        record["output_sha256"]=fingerprints(sorted(p for p in folder.iterdir() if p.is_file() and p.name!="run.json"))
        record["status"]="completed"
    except BaseException:
        record.update(status="failed",error=traceback.format_exc())
        raise
    finally:
        record.update(ended_utc=dev_core.stamp(),elapsed_s=perf_counter()-start)
        dev_core.dump(folder/"run.json",record)
        event("round12_synthetic",status=record["status"],elapsed_s=record["elapsed_s"])


if __name__=="__main__":
    main()
