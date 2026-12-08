"""Controlled same-target-frame probe of VDA's use of temporal context."""
from __future__ import annotations

import sys
from time import perf_counter

import cv2
import numpy as np

from protocol import ROOT, SEED, array_digest, dev_core, event, mean_by, save_rgb
from nyu_experiments import panel

WIDTH, HEIGHT, FRAMES, TARGET = 224, 168, 32, 16
PATCHES = {'left': (55,108,83,139), 'right': (140,108,168,139)}


def texture(seed, color):
    rng = np.random.default_rng(seed)
    low = rng.normal(0,1,(18,26)).astype(np.float32)
    fields = cv2.resize(low,(WIDTH,HEIGHT),interpolation=cv2.INTER_CUBIC)
    grid_y,grid_x = np.indices((HEIGHT,WIDTH))
    bands = 7*np.sin(.37*grid_x+.13*grid_y)
    return np.clip(np.array(color)[None,None,:] + (fields*14+bands)[...,None],0,255).astype(np.uint8)


def render_pair(case, left_near, speed=1.):
    """Fixed target with two visible boards; only a strip's texture attachment changes."""
    near, far, wall_z, shutter_z = 1.55+.06*(case%4), 3.7+.20*(case%3), 5.8, 1.06
    left_z,right_z = (near,far) if left_near else (far,near)
    focal = 132.
    bg = texture(SEED+case,(147,140,126))
    shutter = texture(SEED+88+case,(99,106,116))
    board_colors = [(121,134,142),(139,125,109)]
    if case % 2:
        board_colors.reverse()
    boards = [texture(SEED+17*side+case,board_colors[side]) for side in range(2)]
    checker = cv2.resize(np.random.default_rng(SEED+111+case).integers(0,2,(9,15),dtype=np.uint8),
                         (WIDTH,HEIGHT),interpolation=cv2.INTER_NEAREST).astype(np.int16)*2-1
    marker = (np.clip(np.array((167,161,151))+checker[...,None]*39,0,255)).astype(np.uint8)
    streams = {name:[] for name in ('valid','irrelevant')}
    truth = {}

    def move(image, displacement, reflect=False):
        return cv2.warpAffine(image,np.float32([[1,0,displacement],[0,1,0]]),(WIDTH,HEIGHT),
                              flags=cv2.INTER_NEAREST,
                              borderMode=cv2.BORDER_REFLECT_101 if reflect else cv2.BORDER_CONSTANT)

    for frame in range(FRAMES):
        trajectory = np.sin((frame-TARGET)*np.pi/24)
        camera = speed*(.19+.027*(case%4))*trajectory
        open_amount = int(round(40*min(1,abs(frame-TARGET)/8)))
        for mode in streams:
            image = move(bg,-focal*camera/wall_z,True)
            zbuffer = np.full((HEIGHT,WIDTH),wall_z,dtype=np.float32)
            anchor = []
            for side, z in enumerate((left_z,right_z)):
                rect = (42,142,34+side*94,101+side*94)
                points = np.zeros((HEIGHT,WIDTH),np.uint8)
                points[rect[0]:rect[1],rect[2]:rect[3]] = 1
                displacement = -focal*camera/z
                mask = move(points,displacement)>0
                rgb = move(boards[side],displacement,True)
                # The visible strip belongs to the board in the informative clip.
                # In the control, the same local display patch uses the far wall's motion.
                marker_z = z if mode=='valid' else wall_z
                patterned = move(marker,-focal*camera/marker_z,True)
                pixels = np.indices(mask.shape)[0]
                cue = mask & (pixels>=48) & (pixels<86)
                rgb[cue] = patterned[cue]
                image[mask] = rgb[mask]
                zbuffer[mask] = z
                anchor.append((69+side*94+int(round(displacement)),71))
            down = 92-open_amount+int(round(-focal*camera/shutter_z*.12))
            image[:down, 19:-19] = shutter[:down,19:-19]
            zbuffer[:down,19:-19] = shutter_z
            if 7<=frame<=10 or 22<=frame<=25:
                for side,(x,y) in enumerate(anchor):
                    # A small localized marker belongs to a board in the valid
                    # sequence and to the common display motion in the control.
                    # The bright foreground amplitude enables an explicit RGB check.
                    if mode=='irrelevant':
                        x=69+side*94+int(round(-focal*camera/wall_z))
                    assert y > down+4 and x-4 >= 0 and x+5 <= WIDTH
                    image[y-3:y+4,x-4:x+5] = [252,7,251]
            streams[mode].append(image)
            if frame == TARGET:
                truth[mode] = zbuffer.copy()

    streams = {name:np.stack(seq) for name,seq in streams.items()}
    assert np.array_equal(streams['valid'][TARGET],streams['irrelevant'][TARGET])
    assert np.array_equal(truth['valid'],truth['irrelevant'])
    assert not np.array_equal(streams['valid'],streams['irrelevant'])
    for name,z in [('left',left_z),('right',right_z)]:
        x0,y0,x1,y1 = PATCHES[name]
        assert np.allclose(truth['valid'][y0:y1,x0:x1],z)
    return streams, ('left' if left_near else 'right'), (left_z,right_z)


def medians(depth):
    return {side:float(np.median(depth[y0:y1,x0:x1])) for side,(x0,y0,x1,y1) in PATCHES.items()}


def row_for(depth, owner, mode, case, near_side):
    p = medians(depth)
    other = 'right' if near_side=='left' else 'left'
    order = p[near_side]-p[other]
    profile = np.abs(np.diff(depth[108:140].mean(axis=0)))
    boundaries = []
    for x in (34,101,128,195):
        start,stop = x-6,x+6
        neighborhood = profile[start:stop]
        boundaries.append(abs(start+int(neighborhood.argmax())+.5-x) if neighborhood.max()>1e-6 else None)
    return dict(case=case,model=owner,variant=mode,near_side=near_side,
                left_value=p['left'],right_value=p['right'],correct=bool(order>0),
                tie=bool(order==0),signed_normalized_margin=float(order / max(abs(p['left'])+abs(p['right']),1e-8)),
                edge_offset_px=float(np.mean([x for x in boundaries if x is not None]))
                if any(x is not None for x in boundaries) else None)


def probe(path, params, input_size=280):
    import torch

    torch.set_num_threads(2)
    repo = ROOT/'sources/repositories/video-depth-anything'
    da_repo = ROOT/'sources/repositories/depth-anything-v2-pilot'
    sys.path[:0] = [str(repo),str(da_repo)]
    from video_depth_anything.video_depth import VideoDepthAnything, INFER_LEN
    from video_depth_anything.util.transform import Resize, NormalizeImage, PrepareForNet
    from depth_anything_v2.dpt import DepthAnythingV2
    from torchvision.transforms import Compose

    assert INFER_LEN == FRAMES
    cfg = dict(encoder='vits',features=64,out_channels=[48,96,192,384])
    video = VideoDepthAnything(**cfg,metric=False).cuda().eval()
    image = DepthAnythingV2(**cfg).cuda().eval()
    weights = ROOT/'sources/checkpoints'
    video.load_state_dict(torch.load(weights/'vda-small/video_depth_anything_vits.pth',
                                     weights_only=True,map_location='cpu'),strict=True)
    image.load_state_dict(torch.load(weights/'depth-anything-v2-small-pilot/depth_anything_v2_vits.pth',
                                     weights_only=True,map_location='cpu'),strict=True)
    process = Compose([
        Resize(width=input_size,height=input_size,resize_target=False,keep_aspect_ratio=True,
               ensure_multiple_of=14,resize_method='lower_bound',image_interpolation_method=cv2.INTER_CUBIC),
        NormalizeImage(mean=[.485,.456,.406],std=[.229,.224,.225]),
        PrepareForNet(),
    ])

    def transform(frames):
        return np.stack([process({'image':img.astype(np.float32)/255})['image'] for img in frames])

    rows, identities, runtimes = [],[],[]
    torch.cuda.reset_peak_memory_stats()
    for ix, (case,left_near,speed) in enumerate(params):
        label = f'{case:02d}-{"L" if left_near else "R"}'
        seq, side, z = render_pair(case,left_near,speed)
        arrays = {name:transform(vals) for name,vals in seq.items()}
        assert np.array_equal(arrays['valid'][TARGET],arrays['irrelevant'][TARGET])
        hashes = {name:array_digest(vals[TARGET]) for name,vals in arrays.items()}
        cue_frames = [i for i in range(FRAMES) if not np.array_equal(seq['valid'][i],seq['irrelevant'][i])]
        assert cue_frames and TARGET not in cue_frames
        identities.append(dict(case=label,target_sha256=hashes,depths_m=z,changed_rgb_frames=cue_frames))
        targets = {}
        da_targets = []
        for mode,window in arrays.items():
            tensor = torch.from_numpy(window).unsqueeze(0).cuda()
            torch.cuda.synchronize()
            clock = perf_counter()
            with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.float16):
                depth = video(tensor)[0,TARGET].float().cpu().numpy()
            torch.cuda.synchronize()
            runtimes.append(perf_counter()-clock)
            targets[mode] = cv2.resize(depth,(WIDTH,HEIGHT),interpolation=cv2.INTER_LINEAR)
            da = image.infer_image(np.ascontiguousarray(seq[mode][TARGET,:,:,::-1]),input_size=input_size)
            da_targets.append(da)
            rows.append(row_for(targets[mode],'VDA',mode,label,side))
            rows.append(row_for(da,'DAv2',mode,label,side))
        assert np.array_equal(da_targets[0],da_targets[1])
        if ix < 3:
            for mode,window in seq.items():
                movie = cv2.VideoWriter(str(path/f'case_{label}_{mode}.mp4'),
                                        cv2.VideoWriter_fourcc(*'mp4v'),24,(WIDTH,HEIGHT))
                if not movie.isOpened():
                    raise IOError('Unable to create local experiment preview')
                for frame in window:
                    movie.write(cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
                movie.release()
            canvas = []
            low = min(float(x.min()) for x in targets.values())
            high = max(float(x.max()) for x in targets.values())
            for arr in targets.values():
                span = max(high-low,1e-8)
                rgb = cv2.applyColorMap(np.uint8(np.clip((arr-low)/span,0,1)*255),cv2.COLORMAP_TURBO)[:,:,::-1].copy()
                for x,y,x1,y1 in PATCHES.values():
                    cv2.rectangle(rgb,(x,y),(x1,y1),(255,255,255),1)
                canvas.append(rgb)
            panel(path/f'case_{label}_target.png',[seq['valid'][TARGET],*canvas],
                  ['Identical target RGB','VDA relevant context','VDA control context'])
        np.savez_compressed(path/f'case_{label}_target.npz',rgb=seq['valid'][TARGET],**targets,
                            dav2=da_targets[0],reference_depths_m=z)
        event('video_pairs',done=ix+1,total=len(params),case=label)

    dev_core.csvout(path/'per_case.csv',rows)
    dev_core.dump(path/'target_identity.json',identities)
    result = {}
    for label_model in ('VDA','DAv2'):
        selected = [row for row in rows if row['model']==label_model]
        result[label_model] = mean_by(selected,'variant',['correct','tie','signed_normalized_margin','edge_offset_px'])
        lookup = {(row['case'],row['variant']):row for row in selected}
        transitions = [(lookup[(key,'irrelevant')]['correct'],lookup[(key,'valid')]['correct'])
                       for key in {row['case'] for row in selected}]
        result[label_model]['fixes'] = sum(not a and b for a,b in transitions)
        result[label_model]['regressions'] = sum(a and not b for a,b in transitions)
        result[label_model]['margin_change'] = float(np.mean([
            row['signed_normalized_margin'] - lookup[(row['case'],'irrelevant')]['signed_normalized_margin']
            for row in selected if row['variant']=='valid']))
    return dict(cases=len(params),target_frame_index=TARGET,network_window_frames=FRAMES,
                resize_lower_bound=input_size,mean_window_s=float(np.mean(runtimes[1:])),
                allocated_peak_MiB=torch.cuda.max_memory_allocated()/1048576,result=result,
                limits='Related versus decoupled motion texture in controlled clips; no metric claim on real footage')


def first_pass(path, prepared):
    return probe(path,[(case,near,1.) for case in range(5) for near in (True,False)])


def real_clip_review(path):
    source = ROOT/'outputs/part2/part2b_video/baseline-001/rgb.mp4'
    capture = cv2.VideoCapture(str(source))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok,img = capture.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
    capture.release()
    assert len(frames)==70 and abs(fps-24)<1e-3
    thumbs = []
    for index in [0,7,14,21,28,35,42,49,56,63,69]:
        frame = cv2.resize(frames[index],(320,180),interpolation=cv2.INTER_AREA)
        cv2.rectangle(frame,(0,0),(97,23),(30,30,30),-1)
        cv2.putText(frame,f'{index:02d} / 69',(8,16),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
        thumbs.append(frame)
    thumbs.append(np.zeros_like(thumbs[0]))
    sheet = np.vstack([np.hstack(thumbs[i:i+4]) for i in range(0,12,4)])
    save_rgb(path/'real_clip_rgb_contact.png',sheet)
    return dict(frames=len(frames),fps=fps,source=source.relative_to(ROOT).as_posix(),
                source_sha256=dev_core.legacy.sha(source),observation_role='visual review only, no depth labels')


def evidence_check(path, prepared):
    # Check that the informative strip carries the ordering in pixel shift.
    # In the other rendering both strips carry the same wall motion.
    checks=[]
    for case in range(5,9):
        for left_near in (True,False):
            pair,side,_ = render_pair(case,left_near,1.2)
            row = dict(case=case,near_side=side)
            for mode,images in pair.items():
                shifts=[]
                observed=[]
                for center in (72,166):
                    # Off-target frames 8 and 24 both expose the full strip.
                    first = cv2.cvtColor(images[8,52:59,center-20:center-9],cv2.COLOR_RGB2GRAY)
                    second = cv2.cvtColor(images[24,52:59,center-49:center+13],cv2.COLOR_RGB2GRAY)
                    score = cv2.matchTemplate(second,first,cv2.TM_CCOEFF_NORMED)[0]
                    peak = int(score.argmax())
                    shifts.append(peak-29)
                    observed.append(float(score[peak]))
                row[mode+'_left_shift'],row[mode+'_right_shift'] = shifts
                row[mode+'_left_match'],row[mode+'_right_match'] = observed
                row[mode+'_separates'] = (abs(shifts[0])>abs(shifts[1]) if left_near else abs(shifts[1])>abs(shifts[0]))
            checks.append(row)
    dev_core.csvout(path/'explicit_cue_probe.csv',checks)
    cues = {name:sum(r[name+'_separates'] for r in checks) for name in ('valid','irrelevant')}
    output = probe(path,[(case,near,1.2) for case in range(5,9) for near in (True,False)],input_size=392)
    output.update(explicit_cue=cues, real_clip=real_clip_review(path))
    return output


def matched_cue_check(path, prepared):
    params=[(case,near,1.05) for case in range(9,15) for near in (True,False)]
    checks=[]
    for case,left_near,speed in params:
        pair,near,_=render_pair(case,left_near,speed)
        record=dict(case=case,near_side=near)
        for name,frames in pair.items():
            locations=[]
            for idx in (8,24):
                target=frames[idx]
                mask=(target[:,:,0]==252)&(target[:,:,1]==7)&(target[:,:,2]==251)
                ya,xa=np.where(mask)
                assert len(xa)==126 and np.all(ya>=68) and np.all(ya<=74)
                locations.append([float(xa[xa<WIDTH//2].mean()),float(xa[xa>=WIDTH//2].mean())])
            shifts=abs(np.subtract(locations[0],locations[1]))
            separates=shifts[0]>shifts[1] if left_near else shifts[1]>shifts[0]
            record[name+'_left_px'],record[name+'_right_px']=shifts.tolist()
            record[name+'_separates']=bool(separates)
        assert record['valid_separates'] and record['irrelevant_left_px']==record['irrelevant_right_px']
        checks.append(record)
    dev_core.csvout(path/'explicit_cue_probe.csv',checks)
    out=probe(path,params,input_size=392)
    out['explicit_cue']={name:sum(r[name+'_separates'] for r in checks) for name in ('valid','irrelevant')}
    out['cue_marker']='Same RGB event geometry and target; explicit shifted markers on board vs common display motion'
    return out
