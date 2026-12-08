"""Audit existing GT coordinate bands without generating images or changing labels."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tint(source, mask, color):
    values = np.asarray(source).copy()
    selected = mask > 0
    values[selected] = (.55 * values[selected] + .45 * np.asarray(color)).astype(np.uint8)
    return Image.fromarray(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    destination = root / 'review/gt_region_mask'
    destination.mkdir(exist_ok=False)
    rows = json.loads((root / 'records/inputs.json').read_text())
    cell_width, cell_height = 820, 295
    sheet = Image.new('RGB', (cell_width * 3, (cell_height + 28) * len(rows)), '#151b23')
    sheet_draw = ImageDraw.Draw(sheet)
    audit = []
    for row_index, row in enumerate(rows):
        assert sha(row['label']) == row['label_sha256']
        assert sha(row['source']) == row['source_sha256']
        folder = root / 'images' / row['id']
        for entry in row['files']:
            assert sha(root / entry['path']) == entry['sha256']
        source = Image.open(folder / 'source.png').convert('RGB')
        band = np.zeros((source.height, source.width), dtype=np.uint8)
        center = np.zeros_like(band)
        points_by_lane = []
        for line in Path(row['label']).read_text().splitlines():
            values = list(map(float, line.split()))
            assert len(values) % 2 == 0
            if len(values) < 4:
                continue
            points = np.asarray(values).reshape(-1, 2).astype(np.int32)
            points_by_lane.append(points)
            cv2.polylines(band, [points], False, 255, 16)
            cv2.polylines(center, [points], False, 255, 2)
        existing = np.asarray(Image.open(folder / 'lane_band.png').convert('L'))
        assert np.array_equal(band, existing), 'Reconstruction differs from frozen GT band'
        assert np.all(band[center > 0] == 255), 'GT center outside band'
        colors = np.asarray(Image.open(folder / 'visible_lane_color.png').convert('L'))
        assert not np.any((colors > 0) & (band == 0))
        model_mask = cv2.resize(band, (1600, 576), interpolation=cv2.INTER_NEAREST)
        assert set(np.unique(model_mask)).issubset({0, 255})
        overlay = tint(source, band, (0, 220, 255))
        overlay_draw = ImageDraw.Draw(overlay)
        source_gt = source.copy()
        source_draw = ImageDraw.Draw(source_gt)
        for points in points_by_lane:
            coordinates = [tuple(map(int, point)) for point in points]
            overlay_draw.line(coordinates, fill=(255, 40, 40), width=2)
            source_draw.line(coordinates, fill=(255, 40, 40), width=2)
        color_overlay = tint(source, colors, (255, 220, 0))
        case = destination / row['id']
        case.mkdir()
        source_gt.save(case / 'source_gt.png')
        overlay.save(case / 'region_overlay.png')
        color_overlay.save(case / 'color_candidate_overlay.png')
        Image.fromarray(band).save(case / 'region_mask.png')
        Image.fromarray(model_mask).save(case / 'region_mask_model.png')
        for column, (name, image) in enumerate([
            ('Original + GT (red)', source_gt),
            ('Full GT band16 (cyan) + GT (red)', overlay),
            ('Color candidates only (yellow)', color_overlay),
        ]):
            position = (column * cell_width, row_index * (cell_height + 28))
            sheet_draw.text((position[0] + 8, position[1] + 8), row['id'] + ' ' + name, fill='white')
            sheet.paste(image.resize((cell_width, cell_height), Image.Resampling.BILINEAR),
                        (position[0], position[1] + 28))
        audit.append(dict(id=row['id'], source_size=list(source.size), model_size=[1600, 576],
                          source_band_width=16, full_band_pixels=int(np.count_nonzero(band)),
                          color_candidate_pixels=int(np.count_nonzero(colors)),
                          matches_existing_band=True, center_covered=True,
                          label_sha256=sha(row['label']),
                          files=[dict(path=str(path.relative_to(root)), sha256=sha(path)) for path in sorted(case.iterdir())]))
    sheet.save(destination / 'comparison.jpg', quality=94)
    report = dict(stage='CPU_MASK_REVIEW_ONLY', new_model_images=0, gt_unchanged=True,
                  meaning='White mask means GT coordinate neighborhood to constrain; not visible paint segmentation.',
                  resizing='Whole 1640x590 image to1600x576 without crop; binary region mask uses nearest neighbor.',
                  limitation='16px is a candidate region width, not calibrated marking width; annotated occlusions remain inside mask.',
                  generation_usage='Existing completed run used Canny OR color candidates, not this full region as a protection mechanism.',
                  implementation_pending='A generator must consume this region through an explicit spatial editing or loss mechanism; feeding it as Canny is not pixel protection.',
                  review='Check GT alignment, band coverage and overreach; judge occlusions separately. Color overlay is only a heuristic.',
                  cases=audit)
    (destination / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(review=str(destination), cases=len(audit), all_band_matches=True, gpu_used=False)))


if __name__ == '__main__':
    main()
