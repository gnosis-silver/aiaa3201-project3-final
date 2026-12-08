"""Score causal visibility decisions on known events and inspect the course clip."""
from __future__ import annotations

import cv2
import numpy as np

from nyu_experiments import panel
from protocol import ROOT, SEED, dev_core, event, mean_by
from video_runtime import fuse

FRAMES = 96
SPLITS = {"development": range(12), "held_out": range(12, 24)}
ALPHAS = (.35, .55, .70, .85)
DWELLS = (2, 3, 4)


def sequence(case, kind):
    rng = np.random.default_rng(SEED+1000+case)
    height, width = 96, 128
    x, y = 66, 48
    start = 22 + case % 7
    duration = (6, 10, 16, 22)[case % 4]
    stop = start + duration
    hidden = np.zeros(FRAMES, dtype=bool)
    if kind != "static":
        hidden[start:stop] = True

    base = .41 + .06*rng.random()
    noise = rng.normal(0, .006, FRAMES)
    d = base + noise + hidden*.105
    strength = (.045, .055, .070, .088)[case % 4]
    # False short interruptions and delayed responses have known provenance.
    for t in (11+case%4, stop+10, stop+24):
        sign = (-1 if rng.random() < .24 else 1)
        d[t:t+1+case%3] += sign*strength
    if kind != "static":
        d[start:start+case%3] -= .093
        d[stop:stop+case%2] += .085
        if case % 3 == 0:
            d[start+duration//2] -= .095
    d[59:77] += np.linspace(0, strength*.65, 18)
    background = rng.integers(55, 155, size=(height, width, 3), dtype=np.uint8)
    background = cv2.blur(background, (5, 5))
    feature = rng.integers(25, 230, size=(9, 9, 3), dtype=np.uint8)
    background[y-4:y+5, x-4:x+5] = feature
    foreground = np.full_like(background, (202, 109, 72))
    if kind == "camouflage":
        foreground = np.roll(background, 2, axis=1)
        foreground[y-4:y+5, x-4:x+5] = feature
    template = background[y-4:y+5, x-4:x+5]
    images, depths, rgb = [], [], []
    for t, hidden_now in enumerate(hidden):
        frame = background.copy()
        if hidden_now:
            frame[y-10:y+11,x-12:x+13] = foreground[y-10:y+11,x-12:x+13]
        jitter = rng.integers(-3,4)
        frame = np.clip(frame.astype(np.int16)+jitter,0,255).astype(np.uint8)
        if t == 62 and kind == "camouflage":
            frame[y-4:y+5,x-4:x+5] = (255-template)
        depth = np.full((height,width),base,np.float32)
        depth[y-7:y+8,x-8:x+9] = d[t]
        rgb.append(1-float(np.abs(frame[y-4:y+5,x-4:x+5].astype(float)-template).mean())/255)
        images.append(frame)
        depths.append(depth)
    return np.stack(depths), np.asarray(rgb), hidden, images, (x,y), base


def classify(depths, rgb, base, point):
    x, y = point
    signal = np.median(depths[:,y-2:y+3,x-2:x+3],axis=(1,2))-base
    results = {"raw_depth": signal > .035, "rgb_template": rgb < .92}
    prev = depths[0]
    values = []
    for t, depth in enumerate(depths):
        stable = rgb[t] > .92
        allowed = np.full_like(depth, stable, dtype=bool)
        confidence = np.ones_like(depth)
        prev = fuse(depth, prev, allowed, confidence, dict(weight=.75, cap=.02, edge_cap=.003, edges=True))
        values.append(float(np.median(prev[y-2:y+3,x-2:x+3])-base))
    results["existing_fusion"] = np.asarray(values) > .035
    for alpha in ALPHAS:
        smooth = float(signal[0])
        states = []
        for value in signal:
            smooth = alpha*smooth + (1-alpha)*value
            states.append(smooth > .035)
        results[f"ema_{alpha:.2f}"] = np.asarray(states)
    for dwell in DWELLS:
        result = []
        state = False
        votes = 0
        for t, value in enumerate(signal):
            estimate = value > (.019 if state else .042)
            if estimate == state:
                votes = 0
            else:
                votes += 1
                corroborated = (rgb[t] < .88) if estimate else (rgb[t] > .96 and value < .008)
                if votes >= dwell or corroborated:
                    state = estimate
                    votes = 0
            result.append(state)
        results[f"event_hysteresis_{dwell}"] = np.asarray(result)
    results["always_visible"] = np.zeros(len(signal), dtype=bool)
    return results


def outcome(estimate, truth):
    start = np.flatnonzero(truth[1:] != truth[:-1])+1
    stop = np.r_[start[1:],len(truth)] if len(start) else start
    switches = np.flatnonzero(estimate[1:] != estimate[:-1])+1
    accepted, delays = [], []
    for a,b in zip(start, stop, strict=True):
        matches = switches[(switches >= a)&(switches < b)&(estimate[switches] == truth[a])]
        if len(matches):
            accepted.append(int(matches[0]))
            delays.append(int(matches[0])-int(a))
    return dict(truth_events=int(len(start)), missed_events=len(start)-len(delays),
                mean_detected_delay=float(np.mean(delays)) if delays else None,
                delay_or_penalty=float((sum(delays)+8*(len(start)-len(delays)))/len(start)) if len(start) else None,
                false_switches=len(switches)-len(accepted),
                false_hide_frames=int(np.count_nonzero(estimate & ~truth)),
                missed_hide_frames=int(np.count_nonzero(~estimate & truth)),
                correct_state=float(np.mean(estimate == truth)))


def check_outcome():
    truth = np.r_[[False]*5,[True]*4,[False]*5]
    assert outcome(truth,truth)["false_switches"] == 0
    assert outcome(np.zeros_like(truth),truth)["missed_events"] == 2
    assert outcome(truth & False, truth & False)["truth_events"] == 0
    lag = np.r_[False,truth[:-1]]
    assert outcome(lag,truth)["mean_detected_delay"] == 1.


def qualitative_clip(path):
    home = ROOT/"outputs/part2/part2b_video"
    src = home/"baseline-001/rgb.mp4"
    cap = cv2.VideoCapture(str(src))
    frames = []
    while True:
        ok,bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(cv2.resize(bgr,(320,180)),cv2.COLOR_BGR2RGB))
    cap.release()
    assert len(frames) == 70
    times = (15,25,35,45,55,65)
    panel(path/"course_clip_contact.png", [frames[t] for t in times], [f"Frame {t:02d}" for t in times])
    return dict(frames=len(frames), reviewed_frames=times, hash=dev_core.legacy.sha(src))


def evaluate(path,args):
    check_outcome()
    rows, example = [], []
    for split, cases in SPLITS.items():
        for case in cases:
            for kind in ("static","textured_occluder","camouflage"):
                depth, rgb, truth, images, point, base = sequence(case,kind)
                predictions = classify(depth,rgb,base,point)
                for method, choices in predictions.items():
                    rows.append(dict(split=split,case=case,kind=kind,method=method,**outcome(choices,truth)))
                if case == 16 and kind == "camouflage":
                    event_start = int(np.flatnonzero(truth)[0])
                    event_end = int(np.flatnonzero(truth)[-1])+1
                    for t in (event_start-1,event_start,event_start+2,event_end-1,event_end,event_end+2):
                        picture = images[t].copy()
                        if not truth[t]:
                            cv2.circle(picture,point,3,(244,207,83),-1)
                        example.append(picture)
                    panel(path/"synthetic_event.png",example,
                          ["Before","Entry","Entry +2","Still hidden","Exit","Exit +2"])
    dev_core.csvout(path/"per_sequence.csv",rows)
    keys = ["missed_events","mean_detected_delay","delay_or_penalty","false_switches",
            "false_hide_frames","missed_hide_frames","correct_state"]
    summaries = {split:mean_by([r for r in rows if r["split"] == split],"method",keys) for split in SPLITS}
    dev = summaries["development"]
    # Match detection latency and penalty on development; carry the chosen
    # pair unchanged to the held-out sequences.
    choices = [(h,s) for h in dev if h.startswith("event_hysteresis") for s in dev if s.startswith("ema")]
    pair = min(choices,key=lambda hs: (
        abs(dev[hs[0]]["delay_or_penalty"]-dev[hs[1]]["delay_or_penalty"]),
        dev[hs[0]]["false_switches"]+dev[hs[1]]["false_switches"]))
    clip = qualitative_clip(path)
    return dict(synthetic_sequences=len(rows)//len(dev), matched_development_methods=list(pair),
                summaries=summaries, qualitative_course_clip=clip,
                scope="Fixed point isolates stop/show decisions. Synthetic prediction residuals and RGB occlusion cases are supplied by the generator. No claim that the event rule tracks drifting real objects or improves real video without independently scored event labels.")
