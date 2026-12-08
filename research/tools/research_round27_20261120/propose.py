"""Freeze photographed queries and produce RGB-only review sheets."""
import argparse
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from junction import detect, half_rgb
from records import ASSETS, HERE, SCENES, dump, running, stage_folder, write_csv

LIMIT = 30


def review_sheet(entries, images):
    cell_w, cell_h = 426, 225
    sheet = Image.new('RGB', (3 * cell_w, 4 * cell_h), '#f5f6f8')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 16)
    for i, entry in enumerate(entries):
        ox, oy = (i % 3) * cell_w + 11, (i // 3) * cell_h + 7
        j = entry
        x, y = round(j['x']), round(j['y'])
        rgb = images[j['scene']]
        radius = min(45, x, y, rgb.shape[1] - 1 - x, rgb.shape[0] - 1 - y)
        patch = Image.fromarray(rgb[y-radius:y+radius+1, x-radius:x+radius+1])
        patch = patch.resize((195, 190), Image.Resampling.LANCZOS)
        sheet.paste(patch, (ox, oy + 23))
        sheet.paste(patch, (ox + 200, oy + 23))
        draw.text((ox, oy), f"{j['id']} · full crop / detected arms", font=font, fill='#243746')
        cx, cy = ox + 297.5, oy + 118.
        pixel_scale = 190. / (radius * 2 + 1)
        t = np.asarray((j['tx'], j['ty'])) * pixel_scale
        n = np.asarray((j['nx'], j['ny'])) * pixel_scale
        p = np.asarray((cx, cy))
        draw.line((*tuple(p - 17 * t), *tuple(p - 3 * t)), fill='#49edf2', width=3)
        draw.line((*tuple(p + 3 * t), *tuple(p + 17 * t)), fill='#49edf2', width=3)
        draw.line((*tuple(p + 4 * n), *tuple(p + 13 * n)), fill='#ffbc59', width=3)
        draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), outline='white', width=1)
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    folder = stage_folder('rgb', args.attempt)
    frames = [ASSETS / scene / 'im0.png' for scene in SCENES]
    config = dict(scenes=SCENES, input='im0.png', detection_scale=.5, max_junctions=LIMIT)
    with running(folder, (Path(__file__), HERE / 'junction.py'), frames, config):
        items, reviews, images = [], [], {}
        summary = {}
        for scene, path in zip(SCENES, frames, strict=True):
            image = half_rgb(path)
            proposals, controls = detect(image, max_junctions=LIMIT)
            images[scene] = image
            candidates = []
            for number, (shape, control) in enumerate(zip(proposals, controls, strict=True), 1):
                key = f'{scene}-T{number:02}'
                candidates.append(dict(id=key, scene=scene, kind='tee', pair=key, **asdict(shape)))
                if control is not None:
                    items.append(dict(id=f'{scene}-E{number:02}', scene=scene, kind='edge', pair=key, **asdict(control)))
            items.extend(candidates)
            indices = sorted({len(candidates) * k // 6 for k in (1, 3, 5)}) if candidates else []
            reviews.extend(candidates[i] for i in indices)
            summary[scene] = dict(t=len(candidates), controls=sum(c is not None for c in controls),
                                  reviewed_candidates=len(indices))
        write_csv(folder / 'queries.csv', items)
        write_csv(folder / 'review_roster.csv', reviews)
        for start in range(0, len(reviews), 12):
            sheet = review_sheet(reviews[start:start+12], images)
            sheet.save(folder / f'review-{start//12+1}.png')
        dump(folder / 'summary.json', summary)
    print(summary, flush=True)


if __name__ == '__main__':
    main()
