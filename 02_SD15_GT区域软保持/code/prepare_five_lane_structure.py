"""Prepare source-only structure controls for five reviewed development examples."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from generation_run import GenerationRun


IDS = ['hg1685', 'hg1716', 'hg1571', 'hg1452', 'hg1258']
PRIOR = Path('/root/autodl-tmp/lane_generation_runs/20261121_19_hglane_matched_author_rain_3500_r01')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    args = parser.parse_args()
    run = GenerationRun.resume(args.root)
    assert not run.path('protocol.json').exists(), 'Preserve previously prepared batch'
    manifest = PRIOR / 'records/paired_input_manifest.json'
    paired = {row['id']: row for row in json.loads(manifest.read_text())}
    run.write_json('protocol.json', dict(
        stage='CPU_MATERIAL_PREPARATION_ONLY', ids=IDS, source_manifest=str(manifest),
        source_manifest_sha256=sha(manifest), source_only_control=True, source_size=[1640, 590],
        proposed_generation_size=[1600, 576], gt_line_width=2, gt_band_width=16,
        canny_thresholds=[100, 200], canny_input='Original BGR, following previous adapted HG control',
        white_hsv_lower=[0, 0, 200], white_hsv_upper=[180, 255, 255],
        yellow_hsv_lower=[20, 100, 100], yellow_hsv_upper=[30, 255, 255],
        mask_meaning='GT band is a coordinate reference, not segmentation truth or proof of visible markings.',
        variants=dict(canny='Original image edges',
                      hg_reference='Canny OR original white/yellow pixels within fillPoly(GT), old adapted algorithm',
                      gt_band='Canny OR original white/yellow pixels within a 16px GT band, new candidate'),
        warning='Do not feed lane_band as a clean Canny lane image; it would introduce unsupported continuous marks.',
        inference_jobs_started=0, training_jobs_started=0, manual_certification=False))
    records = []
    overview = Image.new('RGB', (1640, len(IDS) * 317), '#151b23')
    overview_draw = ImageDraw.Draw(overview)
    for rank, key in enumerate(IDS):
        row = paired[key]
        source_path, label_path, rain_path = map(Path, [row['normal'], row['label'], row['author_rain']])
        assert sha(label_path) == row['label_sha256']
        rain_record = json.loads((rain_path.parent / 'record.json').read_text())
        assert sha(rain_path) == rain_record['image_sha256']
        source = cv2.imread(str(source_path))
        assert source is not None and source.shape[:2] == (590, 1640)
        lanes = []
        for line in label_path.read_text().splitlines():
            values = list(map(float, line.split()))
            assert len(values) % 2 == 0
            if len(values) >= 4:
                lanes.append(np.asarray(values).reshape(-1, 2).astype(np.int32))
        edge = cv2.Canny(source, 100, 200)
        centerline, band, polygon = [np.zeros(source.shape[:2], np.uint8) for _ in range(3)]
        for points in lanes:
            cv2.polylines(centerline, [points], False, 255, 2)
            cv2.polylines(band, [points], False, 255, 16)
            cv2.fillPoly(polygon, [points], 255)
        hsv = cv2.cvtColor(source, cv2.COLOR_BGR2HSV)
        colors = cv2.bitwise_or(cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 255, 255])),
                               cv2.inRange(hsv, np.array([20, 100, 100]), np.array([30, 255, 255])))
        visible = cv2.bitwise_and(colors, band)
        reference = cv2.bitwise_or(edge, cv2.bitwise_and(colors, polygon))
        candidate = cv2.bitwise_or(edge, visible)
        images = dict(source=Image.open(source_path).convert('RGB'),
                      historical_rain=Image.open(rain_path).convert('RGB'),
                      gt_line=Image.fromarray(centerline), lane_band=Image.fromarray(band),
                      canny=Image.fromarray(edge), visible_lane_color=Image.fromarray(visible),
                      hg_reference=Image.fromarray(reference), gt_band_control=Image.fromarray(candidate))
        saved = []
        for name, image in images.items():
            relative = key + '/' + name + '.png'
            path = run.save_image(image, relative, source=key, weather='rain', variant=name,
                                  seed=42, kind='historical_reference' if name == 'historical_rain' else 'source_control')
            saved.append(dict(path=str(path.relative_to(run.root)), sha256=sha(path)))
        overlay = images['source'].copy()
        draw = ImageDraw.Draw(overlay)
        for points in lanes:
            draw.line([tuple(point) for point in points.tolist()], fill=(255, 50, 30), width=3)
        cells = [('source + GT', overlay), ('historical rain', images['historical_rain']),
                 ('GT coordinate band', images['lane_band'].convert('RGB')),
                 ('candidate source control', images['gt_band_control'].convert('RGB'))]
        for column, (name, image) in enumerate(cells):
            xposition, yposition = column * 410, rank * 317
            overview.paste(image.resize((410, 148), Image.Resampling.BILINEAR), (xposition, yposition + 22))
            overview_draw.text((xposition + 4, yposition + 4), key + ' ' + name, fill='white')
        for column, name in enumerate(['canny', 'visible_lane_color', 'hg_reference', 'gt_band_control']):
            xposition, yposition = column * 410, rank * 317 + 170
            overview.paste(images[name].convert('RGB').resize((410, 148), Image.Resampling.BILINEAR), (xposition, yposition))
        record = dict(id=key, source=str(source_path), source_sha256=sha(source_path),
                      label=str(label_path), label_sha256=sha(label_path), historical_rain=str(rain_path),
                      historical_rain_sha256=sha(rain_path), source_lanes=len(lanes),
                      gt_band_pixels=int(np.count_nonzero(band)), visible_color_pixels=int(np.count_nonzero(visible)),
                      added_to_canny_pixels=int(np.count_nonzero((candidate > 0) & (edge == 0))),
                      changed_vs_hg_reference_pixels=int(np.count_nonzero(candidate != reference)),
                      files=saved, review_status='needs_visual_review')
        records.append(record)
    run.write_json('inputs.json', records)
    run.save_image(overview, 'controls.jpg', source='five_reviewed_development_examples', weather='rain',
                   variant='material_overview', seed=42, kind='review', section='review', quality=95)
    run.write_json('completion.json', dict(material_pairs=5, derived_or_reference_images=40,
                   new_model_images=0, gpu_used=False, training_started=False,
                   hashes_verified=all(sha(run.root / item['path']) == item['sha256']
                                       for record in records for item in record['files'])))
    print(json.dumps(dict(root=str(run.root), ids=IDS, added_pixels=[row['added_to_canny_pixels'] for row in records])))


if __name__ == '__main__':
    main()
