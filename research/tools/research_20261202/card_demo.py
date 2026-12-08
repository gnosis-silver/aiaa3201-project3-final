"""Apply a metric card with 16 optional readings and render pixel-aligned before and after views."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def query_grid(shape):
    if min(shape)<4:
        raise ValueError("The card footprint needs at least four rows and four columns.")
    ys,xs=[np.floor((np.arange(4)+.5)*n/4).astype(int) for n in shape]
    return (ys[:,None]*shape[1]+xs).ravel()


def interpolate(rgb, pred, at, readings, mode):
    valid=np.isfinite(readings)
    if not valid.any():
        return pred.copy(),np.zeros(pred.shape,bool)
    y,x=np.unravel_index(at[valid],pred.shape)
    residual=readings[valid]-pred[y,x]
    if mode=="global_residual":
        return pred+np.median(residual),np.ones(pred.shape,bool)
    yy,xx=np.indices(pred.shape)
    squared=(yy[...,None]-y)**2+(xx[...,None]-x)**2
    weights=1./np.maximum(squared,1.)
    values=residual
    if mode=="guided_idw":
        color_gap=np.abs(rgb[...,None,:].astype(float)-rgb[y,x]).mean(axis=-1)
        depth_gap=np.abs(np.log(pred[...,None]/pred[y,x]))
        weights*=np.exp(-np.minimum(35.,color_gap/24.+depth_gap/.08))
    if mode=="depth_idw":
        values=readings[valid]
    update=np.sum(weights*values,axis=-1)/weights.sum(axis=-1)
    if mode!="depth_idw":
        update+=pred
    update[y,x]=readings[valid]
    return update,np.ones(pred.shape,bool)


def composite(rgb,box,depth,z):
    x0,y0,x1,y1=box
    output=rgb.copy()
    patch=output[y0:y1,x0:x1]
    y,x=np.indices(depth.shape)
    card=np.zeros_like(patch)
    card[:]=[35,151,205]
    card[(x%12<2)|(y%12<2)]=[169,230,246]
    card[(x==0)|(x==depth.shape[1]-1)|(y==0)|(y==depth.shape[0]-1)]=[246,245,210]
    show=depth>=z
    patch[show]=np.uint8(.85*card[show]+.15*patch[show])
    return output


def apply_case(rgb,depth,case):
    box=case["box_xyxy"]
    x0,y0,x1,y1=box
    if rgb.shape[:2]!=depth.shape or not (0<=x0<x1<=depth.shape[1] and 0<=y0<y1<=depth.shape[0]):
        raise ValueError("RGB, depth and card rectangle must share a valid pixel grid.")
    z=float(case["meters"])
    tile=depth[y0:y1,x0:x1].astype(np.float32)
    if not np.isfinite(tile).all() or tile.min()<=0 or not np.isfinite(z) or z<=0:
        raise ValueError("Metric depth and card distance must be finite and positive.")
    coords=query_grid(tile.shape)
    readings=np.asarray([np.nan if v is None else float(v) for v in case["readings_m"]])
    if readings.shape!=(16,) or np.isinf(readings).any() or (readings[np.isfinite(readings)]<=0).any():
        raise ValueError("Supply 16 positive readings in metres or null, in row-major order.")
    refined,_=interpolate(rgb[y0:y1,x0:x1],tile,coords,readings,"guided_idw")
    return (composite(rgb,box,tile,z),composite(rgb,box,refined,z),tile<z,refined<z)


def render(rgb,depth,case):
    before,after,_,_=apply_case(rgb,depth,case)
    x0,y0,x1,y1=case["box_xyxy"]
    def frame(im,label):
        out=cv2.copyMakeBorder(im,30,0,0,0,cv2.BORDER_CONSTANT,value=(249,249,247))
        cv2.putText(out,label,(12,21),cv2.FONT_HERSHEY_SIMPLEX,.55,(25,31,36),1,cv2.LINE_AA)
        return out
    lower=[]
    for im,label in ((before,"Before"),(after,"After")):
        bbox=im[max(0,y0-12):y1+12,max(0,x0-12):x1+12]
        zoom=cv2.resize(bbox,(im.shape[1],round(im.shape[1]*bbox.shape[0]/bbox.shape[1])),interpolation=cv2.INTER_NEAREST)
        lower.append(frame(zoom,label+" | card detail"))
    grid=np.vstack((np.hstack((frame(before,"Monocular prediction"),frame(after,"Same RGB + sparse readings"))),np.hstack(lower)))
    return cv2.cvtColor(grid,cv2.COLOR_RGB2BGR)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input",type=Path,help="JSON with rgb, depth, box_xyxy, meters and readings_m; paths relative to the JSON")
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    case=json.loads(args.input.read_text(encoding="utf-8-sig"))
    home=args.input.parent
    rgb=cv2.cvtColor(cv2.imread(str(home/case["rgb"])),cv2.COLOR_BGR2RGB)
    depth=np.load(home/case["depth"],allow_pickle=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(args.output),render(rgb,depth,case)):
        raise IOError(args.output)


if __name__=="__main__":
    main()
