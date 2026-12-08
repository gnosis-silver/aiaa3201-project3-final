"""Render matched hidden-space cases for two rectified camera centers."""
from __future__ import annotations

from itertools import product
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from nyu import dev_core
from geometry import Box,Camera,evidence,footprint,overlap_volume

CAMERA=Camera(265.,265.,319.5,119.5,640,240)
BASELINES=(.2,.4,.68,1.,1.5)
QUERY=Box.centered((0.,0.,2.25),(.64,.46,.50))
FRONT=Box((-.21,-.30,1.18),(.21,.30,1.22))
HIDDEN=Box((.19,-.15,2.10),(.29,.15,2.40))
SCENES={"occluded_empty":(FRONT,),"occluded_collision":(FRONT,HIDDEN)}


def first_face(box,directions):
    low,high=np.array(box.low),np.array(box.high)
    nearest=np.full(directions.shape[:2],np.inf)
    for axis in range(3):
        other=[k for k in range(3) if k!=axis]
        for wall in (low[axis],high[axis]):
            direction=directions[...,axis]
            t=np.divide(wall,direction,out=np.full(direction.shape,-1.),where=direction!=0.)
            point=directions[...,other]*t[...,None]
            hits=(t>0)&np.all((point>=low[other])&(point<=high[other]),axis=-1)
            nearest=np.minimum(nearest,np.where(hits,t,np.inf))
    return nearest


def render(camera_offset,obstacles):
    y,x=np.indices((CAMERA.height,CAMERA.width))
    rays=np.stack(((x-CAMERA.cx)/CAMERA.fx,(y-CAMERA.cy)/CAMERA.fy,np.ones_like(x)),axis=-1)
    z=np.full(x.shape,3.6,dtype=np.float64)
    pattern=((x//22+y//19)%2)*7
    rgb=np.stack((237-pattern,240-pattern,236-pattern),axis=-1).astype(np.uint8)
    camera_boxes=[Box((b.low[0]-camera_offset,b.low[1],b.low[2]),
                      (b.high[0]-camera_offset,b.high[1],b.high[2])) for b in obstacles]
    colors=((56,78,91),(204,75,43))[:len(camera_boxes)]
    for box,color in zip(camera_boxes,colors,strict=True):
        surface=first_face(box,rays)
        visible=surface<z
        rgb[visible]=np.asarray(color,dtype=np.uint8)+(pattern[visible,None]//2).astype(np.uint8)
        z[visible]=surface[visible]
    return rgb,z,camera_boxes


def write_example(folder):
    cameras=(CAMERA,Camera(CAMERA.fx,CAMERA.fy,CAMERA.cx,CAMERA.cy,CAMERA.width,CAMERA.height))
    fig,axes=plt.subplots(2,2,figsize=(9.4,5.4),layout="constrained")
    images={}
    for row,(name,obstacles) in enumerate(SCENES.items()):
        for col,baseline in enumerate((.4,1.5)):
            offset=0. if col==0 else baseline
            camera_box=Box((QUERY.low[0]-offset,QUERY.low[1],QUERY.low[2]),
                           (QUERY.high[0]-offset,QUERY.high[1],QUERY.high[2]))
            area=footprint(cameras[col],camera_box)
            rgb,depth,_=render(offset,obstacles)
            status,_,_=evidence(depth,area)
            overlay=rgb.copy()
            view=overlay[area.region]
            _,hits,_=evidence(depth,area)
            view[hits]=(.35*view[hits]+.65*np.asarray((204,75,43))).astype(np.uint8)
            poly=CAMERA.project(camera_box.corners)
            hull=cv2.convexHull(poly.astype(np.float32)).reshape(-1,2)
            ax=axes[row,col]
            ax.imshow(overlay)
            ax.plot(*np.vstack((hull,hull[:1])).T,color="#0d766a",lw=1.8)
            ax.set_title(f"{name.replace('_',' ')} | second baseline {baseline:.1f} m | {status['state']}",
                         loc="left",fontsize=10)
            ax.set_axis_off()
            if baseline in (.4,1.5):
                images[f"{name}_b{baseline:.1f}_rgb"]=rgb
                images[f"{name}_b{baseline:.1f}_depth"]=depth
    fig.savefig(folder/"synthetic_second_view.png",dpi=160,facecolor="white")
    plt.close(fig)
    np.savez_compressed(folder/"synthetic_views.npz",**images)


def evaluate(folder):
    rows=[]
    for baseline,name in product(BASELINES,SCENES):
        true=overlap_volume(QUERY,HIDDEN)>0 and name.endswith("collision")
        statuses={}
        rgb_hashes={}
        for view in ("left","right"):
            offset=0. if view=="left" else baseline
            camera=Camera(CAMERA.fx,CAMERA.fy,CAMERA.cx,CAMERA.cy,CAMERA.width,CAMERA.height)
            box=Box((QUERY.low[0]-offset,QUERY.low[1],QUERY.low[2]),
                    (QUERY.high[0]-offset,QUERY.high[1],QUERY.high[2]))
            objects=SCENES[name]
            rgb,depth,_=render(offset,objects)
            area=footprint(camera,box)
            assert area.fully_visible
            stats,_,_=evidence(depth,area)
            statuses[view]=stats
            import hashlib
            rgb_hashes[view]=hashlib.sha256(rgb.tobytes()).hexdigest()
        combined="hit" if "hit" in (statuses["left"]["state"],statuses["right"]["state"]) else (
                 "clear" if "clear" in (statuses["left"]["state"],statuses["right"]["state"]) else "unknown")
        rows.append(dict(scene=name,baseline_m=baseline,exact_collision=true,
                         left_state=statuses["left"]["state"],right_state=statuses["right"]["state"],
                         two_view_state=combined,left_rays=statuses["left"]["rays"],right_rays=statuses["right"]["rays"],
                         left_hit=statuses["left"]["hit_pixels"],right_hit=statuses["right"]["hit_pixels"],
                         left_clear=statuses["left"]["clear_pixels"],right_clear=statuses["right"]["clear_pixels"],
                         left_rgb_sha256=rgb_hashes["left"],right_rgb_sha256=rgb_hashes["right"]))
    for baseline in BASELINES:
        a,b=[r for r in rows if r["baseline_m"]==baseline]
        assert a["left_rgb_sha256"]==b["left_rgb_sha256"] and a["left_state"]==b["left_state"]=="unknown"
        assert (a["right_state"],b["right_state"])==("clear","hit") if baseline==1.5 else True
    dev_core.csvout(folder/"synthetic.csv",rows)
    write_example(folder)
    return dict(cases=len(rows),baselines=list(BASELINES),paired_left_images_identical=True,
                hidden_scene_collision_volume_m3=overlap_volume(QUERY,HIDDEN))
