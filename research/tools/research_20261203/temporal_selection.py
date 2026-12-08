"""Choose shrinkage using training recordings exclusively, with an inner held-recording check."""
from collections import defaultdict
import numpy as np
from evidence import read,save,table
from temporal_fit import DEST,SOURCE,collect,summaries,N,constrained_prediction,average,frame_eval


def estimates(stats,train):
    def equal(k):
        return tuple(np.mean([stats[k][s][j] for s in train],axis=0) for j in (0,1))
    g,y=equal("frame")
    d,z=equal("aligned")
    candidates={"raw":np.zeros(N)}
    for weight in (0,4,16,64):
        full=np.linalg.solve(g+weight*d+.01*np.eye(N),y+weight*z)
        for amount in (.25,.5,1.):
            candidates[f"w{weight}-a{amount:g}"]=full*amount
    return candidates


def means(data,coef):
    clips=defaultdict(list)
    for e in data:
        f=constrained_prediction(e["z0"],e["x0"],coef)
        t=constrained_prediction(e["z1"],e["x1"],coef)
        absrel=(abs(f/e["gt0"]-1).mean()+abs(t/e["gt1"]-1).mean())/2
        change=abs(t-f-e["pose"]).mean()
        clips[e["clip"]].append([absrel,change])
    return np.mean([np.mean(v,axis=0) for v in clips.values()],axis=0)


def main():
    roster=read(SOURCE/"roster.json")
    examples=collect(roster)
    grouped={s:[e for e in examples if e["sequence"]==s] for s in sorted({e["sequence"] for e in examples})}
    stats={k:summaries(examples,k) for k in ("frame","aligned")}
    betas,choices,rows={}, {}, []
    for held in grouped:
        train=sorted(set(grouped)-{held})
        validation=defaultdict(list)
        for inner in train:
            fits=estimates(stats,[s for s in train if s!=inner])
            old=means(grouped[inner],fits["raw"])
            for name,beta in fits.items():
                validation[name].append(means(grouped[inner],beta)/old-1)
        losses={name:np.mean(v,axis=0) for name,v in validation.items()}
        # Equal relative importance of frame accuracy and true motion. Require
        # both to be at least as good as identity across the inner recordings.
        eligible=[k for k,v in losses.items() if max(v)<=1e-10]
        chosen=min(eligible,key=lambda k:losses[k].mean())
        fits=estimates(stats,train)
        betas[held]={"raw":fits["raw"],"selected":fits[chosen]}
        choices[held]=dict(train=train,chosen=chosen,inner_relative={k:v.tolist() for k,v in losses.items()},
                            held_track={k:means(grouped[held],v).tolist() for k,v in betas[held].items()})
    dense=frame_eval(roster,betas)
    table(DEST/"nested-frames.csv",dense)
    for held,r in choices.items():
        r["held_dense"]={m:average([row for row in dense if row["sequence"]==held and row["method"]==m],["absrel"])["absrel"] for m in ("raw","selected")}
    save(DEST/"nested-selection.json",choices)


if __name__=="__main__":
    main()

