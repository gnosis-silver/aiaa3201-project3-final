"""Controlled stereo scale, sampling, timing and hidden-background observations."""

from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pilot_io import dev_core, run


STAGE = "stereo-view-controls"
SPEC = Path(__file__).with_name("stereo_view_controls_spec.json")


def texture(height, width, rng, base):
    channels = rng.normal(0, 1, (height, width, 3)).astype(np.float32)
    large = cv2.GaussianBlur(channels, (19,19), 3.0)
    return np.clip(np.asarray(base) + 28 * channels + 180 * large, 2, 253).astype(np.uint8)


def scene(layout, cfg):
    height, width = cfg["shape"]
    rng = np.random.default_rng(cfg["seed"]+layout)
    y, x = np.indices((height,width), dtype=np.float32)
    layers = (texture(height, width, rng, (132,155,146)), texture(height,width,rng,(193,122,89)))
    centers = np.array([.43*width, .59*width]) + rng.uniform(-3,3,2)
    sizes = (5.+layout%3, 25.+layout%2)
    return x, y, layers, centers, sizes


def render(state, cfg, baseline, time_ms):
    x, y, layers, centers, sizes = state
    far, near = cfg["z_m"]
    focal = cfg["focal_px"]
    far_x = x + focal*baseline/far
    near_x = x + focal*(baseline - cfg["velocity_m_s"]*time_ms/1000)/near
    rods = abs(near_x[None] - centers[:,None,None]) < np.asarray(sizes)[:,None,None]/2
    foreground = rods.any(axis=0)
    background_rgb = cv2.remap(layers[0],far_x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
    foreground_rgb = cv2.remap(layers[1],near_x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT101)
    return np.where(foreground[...,None],foreground_rgb, background_rgb), foreground, rods


def match(left, right, locations, cfg, factor):
    out = []
    factor_limit = int(np.ceil(cfg["search_px"]/factor/16)*16)
    matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=factor_limit, blockSize=5,
            P1=8*25, P2=32*25, uniquenessRatio=8, speckleWindowSize=0, disp12MaxDiff=1)
    for image in (left,right):
        out.append(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
    disparities = matcher.compute(*out).astype(np.float32)/16
    target_x, target_y = locations
    return disparities[target_y,target_x]*factor


def stereo_score(estimate, truth, region, cfg):
    valid = (estimate > 0) & region
    err = abs(estimate-truth)
    scale = cfg["focal_px"]*cfg["baseline_m"]
    hits = valid & (abs(scale/np.maximum(estimate,1e-6) - scale/truth) <= .05)
    return dict(points=int(region.sum()), output=int(valid.sum()), within1=int((valid & (err <= 1)).sum()),
                within5cm=int(hits.sum()), median_signed_disparity=float(np.median((estimate-truth)[valid])) if valid.any() else None)


def calibration_rows(cfg):
    f, b, depth = cfg["focal_px"], cfg["baseline_m"], 3.
    disparity = f*b/depth
    u = 100.
    expected_x = u * depth / f
    interventions = (("nominal", f,b,0.,0.), ("disparity_plus_1px",f,b,1.,0.),
                     ("uncorrected_right_crop",f,b,1.,0.), ("left_principal_plus_5px",f,b,0.,5.),
                     ("focal_plus_2pct",f*1.02,b,0.,0.), ("baseline_plus_2pct",f,b*1.02,0.,0.))
    rows = []
    for name, focal, baseline, d_error, principal in interventions:
        z = focal*baseline/(disparity+d_error)
        x = (u-principal)*z/focal
        rows.append(dict(arm=name, true_z=depth, true_x=expected_x, output_z=z, output_x=x,
                         z_error_cm=100*(z-depth), x_error_cm=100*(x-expected_x)))
    return rows


def colors(state, cfg, left, foreground):
    x, y, layers, _, _ = state
    h, w = x.shape
    b = cfg["baseline_m"]
    far = cfg["z_m"][0]
    views = [(offset, *render(state,cfg,offset,0)[:2]) for offset in (b,-b)]
    in_frame = (x > 20) & (x < w-21) & (y > 9) & (y < h-10)
    hidden = foreground & in_frame
    hole = hidden.astype(np.uint8)
    blind = cv2.inpaint(left, hole, 5, cv2.INPAINT_TELEA)
    rows = []
    for name, view_count in (("inpaint",0), ("repeated_target",0), ("one_view",1), ("two_views",2)):
        fused = blind.copy()
        seen = np.zeros_like(hidden)
        for offset, frame, local_mask in views[:view_count]:
            shift = cfg["focal_px"]*offset/far
            assert abs(shift-round(shift)) < 1e-5
            proj = np.rint(x-shift).astype(int)
            valid = (proj >= 0) & (proj < w)
            px = np.clip(proj,0,w-1)
            indices = y.astype(int), px
            support = hidden & valid & ~local_mask[indices] & ~seen
            fused[support] = frame[indices][support]
            seen |= support
        absolute = np.abs(fused.astype(float)-layers[0].astype(float))
        assert np.max(absolute[seen], initial=0) == 0.
        rows.append(dict(arm=name, hidden=int(hidden.sum()), recovered=int(seen.sum()),
                         mae_color=float(absolute[hidden].mean())))
    return rows


def main():
    with run(STAGE, Path(__file__), [], [], SPEC) as (out,cfg):
        f,b = cfg["focal_px"],cfg["baseline_m"]
        far,near = cfg["z_m"]
        all_rows, color_rows = [], []
        for layout in range(cfg["layouts"]):
            state = scene(layout,cfg)
            x,y,*_ = state
            left, foreground, rods = render(state,cfg,0,0)
            right, right_rod, _ = render(state,cfg,b,0)
            truth = np.where(foreground, f*b/near, f*b/far).astype(np.float32)
            height,width = x.shape
            xin = np.clip(np.rint(x-truth).astype(int),0,width-1)
            visible = right_rod[y.astype(int),xin] == foreground
            visible &= (x >= 80) & (x < width-12) & (y > 10) & (y < height-11)
            domains = dict(thin=rods[0]&visible, wide=rods[1]&visible, background=~foreground&visible)
            native = match(left,right,(x.astype(int),y.astype(int)),cfg,1)
            definitions = [("native",0,native),
                           ("native_rounded_to_coarse_step",0,np.rint(native*4)/4)]
            for phase_x in range(4):
                for phase_y in (0,2):
                    offset = np.array((phase_x,phase_y),np.float32)
                    size = (width//4,height//4)
                    transform = np.array([[4,0,phase_x+1.5],[0,4,phase_y+1.5]],np.float32)
                    filtered = [cv2.blur(image,(4,4)) for image in (left,right)]
                    low = [cv2.warpAffine(image, transform, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                          borderMode=cv2.BORDER_REFLECT101) for image in filtered]
                    ix = np.clip(np.rint((x-offset[0]-1.5)/4).astype(int),0,size[0]-1)
                    iy = np.clip(np.rint((y-offset[1]-1.5)/4).astype(int),0,size[1]-1)
                    definitions.append(("quarter_sampling",f"{phase_x},{phase_y}",match(*low,(ix,iy),cfg,4)))
            for dt in cfg["timing_ms"]:
                late,_,_ = render(state,cfg,b,dt)
                output = match(left,late,(x.astype(int),y.astype(int)),cfg,1)
                definitions.append(("right_view_delayed_ms",dt,output))
            for treatment, condition, estimate in definitions:
                for name, region in domains.items():
                    all_rows.append(dict(layout=layout, treatment=treatment, condition=condition, region=name,
                                         **stereo_score(estimate,truth,region,cfg)))
            color_rows.extend(dict(layout=layout,**row) for row in colors(state,cfg,left,foreground))
        calibration = calibration_rows(cfg)
        for name, rows in (("stereo",all_rows),("hidden-colors",color_rows),("calibration",calibration)):
            dev_core.csvout(out / f"{name}.csv",rows)
        selected = [row for row in all_rows if row["region"] == "thin" and row["treatment"] == "quarter_sampling"]
        summary = {}
        for treatment, _, _ in definitions:
            if treatment not in summary:
                summary[treatment] = [row for row in all_rows if row["treatment"] == treatment]
        fig, axes = plt.subplots(1,2,figsize=(9.2,4.2),layout="constrained")
        phases = sorted({r["condition"] for r in selected})
        def rate(rows):
            return 100*sum(r["within1"] for r in rows)/sum(r["points"] for r in rows)
        axes[0].bar(phases,[rate([r for r in selected if r["condition"] == phase]) for phase in phases])
        axes[0].axhline(rate([r for r in summary["native"] if r["region"] == "thin"]),color="darkorange",label="Native")
        axes[0].set(xlabel="Quarter sampling origin x,y",ylabel="Thin-rod sites within 1 px (%)",ylim=(0,100))
        axes[0].legend()
        for name in ("thin","wide","background"):
            axes[1].plot(cfg["timing_ms"],[rate([r for r in summary["right_view_delayed_ms"]
                         if r["region"] == name and r["condition"] == dt]) for dt in cfg["timing_ms"]],label=name,marker="o")
        axes[1].set(xlabel="Right image delay (ms)",ylabel="Sites within 1 px (%)",ylim=(0,100))
        axes[1].legend()
        fig.savefig(out/"stereo-controls.png",dpi=150)
        plt.close(fig)
        dev_core.dump(out / "result.json",dict(layouts=cfg["layouts"], calibration=calibration,
                      phase_rates={phase:rate([r for r in selected if r["condition"] == phase]) for phase in phases},
                      native_thin_rate=rate([r for r in summary["native"] if r["region"]=="thin"]),
                      coarse_quantized_native_thin_rate=rate([r for r in summary["native_rounded_to_coarse_step"] if r["region"]=="thin"]),
                      right_delay={str(dt):{name:rate([r for r in summary["right_view_delayed_ms"] if
                         r["region"] == name and r["condition"] == dt]) for name in ("thin","wide","background")} for dt in cfg["timing_ms"]},
                      color_observations={name:dict(hidden=sum(r["hidden"] for r in color_rows if r["arm"]==name),
                                                   observed=sum(r["recovered"] for r in color_rows if r["arm"]==name),
                                                   color_mae=float(np.mean([r["mae_color"] for r in color_rows if r["arm"]==name])))
                                          for name in ("inpaint","repeated_target","one_view","two_views")},
                      scope="Synthetic constant-depth Lambertian planes with known correspondences and a moving front layer. Hidden color recovery uses known projection and exact visibility."))


if __name__ == "__main__":
    main()
