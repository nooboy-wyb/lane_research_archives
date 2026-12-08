"""Isolated rain-only paired pilot; never trains or approves inherited labels."""
import argparse
import csv
import fcntl
import gc
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
JOB = ROOT.parent
SOURCE_IDS = ('scene0000', 'scene0003', 'scene0004', 'scene0007')
SEED = 65029
STEPS = 20
ARMS = {
    'baseline': dict(text=6.0, image=1.5, irradiance=False, schedule=False),
    'fixed': dict(text=3.0, image=2.0, irradiance=False, schedule=False),
    'scheduled': dict(text=3.0, image=2.0, irradiance=False, schedule=True),
    'irradiance': dict(text=6.0, image=1.5, irradiance=True, schedule=False),
}
PROMPTS = {
    'default': 'A rainy day.',
    'light': 'Light rain with sparse falling rain streaks and a slightly wet road.',
    'moderate': 'Moderate rain with visible falling rain streaks and a wet road.',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def state(stage, **kw):
    obj = dict(stage=stage, pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat(),
               detector_training_started=False, training_approved=False, **kw)
    save(ROOT / 'status.json', obj)
    print(json.dumps(obj), flush=True)


def schedule_at(index, count):
    # Index follows sampling order (large noise -> small noise), not increasing t.
    fraction = index / max(1, count - 1)
    return (3.0, 2.0) if fraction < .6 else (5.0, 1.5)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sources():
    rows = json.loads((JOB / 'sources.json').read_text())['samples']
    result = [next(r for r in rows if r['id'] == name) for name in SOURCE_IDS]
    for row in result:
        if sha(row['image']) != row['image_sha256']:
            raise ValueError('Source changed: ' + row['id'])
        if row['split'] != 'CULane_train':
            raise ValueError('Only existing training sources are allowed')
    return result


def generate(phase, base_arm):
    import numpy as np
    import torch
    from PIL import Image
    sys.path.insert(0, str(JOB))
    gen = module('rain_pilot_generate', JOB / 'generate.py')
    gen.JOB = ROOT  # build_pipe load diagnostics stay in this experiment directory.
    rows = sources()
    if phase == 'fidelity':
        variants = [(a, c, 'default') for a, c in ARMS.items()]
    else:
        variants = [(base_arm + '_' + p, ARMS[base_arm], p) for p in ('light', 'moderate')]
    protocol = dict(phase=phase, source_ids=list(SOURCE_IDS), sources_sha256=sha(JOB / 'sources.json'),
                    generator_sha256=sha(JOB / 'generate.py'),
                    pipeline_sha256=sha(gen.UPSTREAM / 'forward_renderer_pipeline.py'),
                    runner_sha256=sha(__file__), seed=SEED, steps=STEPS, size=512,
                    variants=[dict(name=a, **c, prompt=PROMPTS[p]) for a, c, p in variants],
                    schedule=dict(early_fraction=.6, early=[3.0, 2.0], late=[5.0, 1.5]),
                    strength_passed=False, intensity='requested appearance only; not measured rain rate',
                    sampling='four diagnostic pilot sources; not a population estimate',
                    intended_use='image_evaluation_only')
    proto_path = ROOT / ('protocol_' + phase + '.json')
    if proto_path.exists() and json.loads(proto_path.read_text()) != protocol:
        raise RuntimeError('Protocol changed; create a new experiment version')
    save(proto_path, protocol)
    state('LOADING_RENDERER', phase=phase)
    pipe = gen.build_pipe('forward', 'model')
    allowed = inspect.signature(pipe.__call__).parameters
    if 'strength' in allowed:
        raise RuntimeError('Pipeline API changed; recheck its semantics')
    results = []
    for row in rows:
        srcdir = JOB / 'images' / row['id']
        maps = {key: torch.from_numpy(np.load(srcdir / (key + '.npy'))).permute(2, 0, 1)
                .unsqueeze(0).cuda().half() * 2 - 1 for key in gen.AOVS}
        attr_hash = {k: sha(srcdir / (k + '.npy')) for k in gen.AOVS}
        for name, cfg, prompt_key in variants:
            folder = ROOT / 'images' / row['id'] / name
            folder.mkdir(parents=True, exist_ok=True)
            meta_path = folder / 'record.json'
            if meta_path.exists():
                record = json.loads(meta_path.read_text())
                if sha(record['image']) != record['image_sha256']:
                    raise RuntimeError('Generated file changed: ' + name)
                results.append(record)
                continue
            started = time.time()
            trace = []
            if name == 'baseline':
                old = json.loads((srcdir / 'forward_done.json').read_text())
                if old['guidance'] != 6.0 or old['image_guidance'] != 1.5 or old['seed'] != SEED:
                    raise ValueError('Existing baseline does not match the paired protocol')
                baseline_record = next(r for r in old['records'] if r['weather'] == 'rain')
                if baseline_record['sha256'] != sha(srcdir / 'rain.jpg'):
                    raise ValueError('Baseline checksum mismatch')
                shutil.copy2(srcdir / 'rain.jpg', folder / 'rain.jpg')
                origin = 'existing_baseline_reused'
            else:
                def callback(current_pipe, step, timestep, tensors):
                    trace.append(dict(step=step, timestep=float(timestep),
                                      text=float(current_pipe.guidance_scale),
                                      image=float(current_pipe.image_guidance_scale)))
                    if cfg['schedule']:
                        text, image = schedule_at(step + 1, STEPS)
                        current_pipe._guidance_scale = text
                        current_pipe._image_guidance_scale = image
                    state('RENDERING', phase=phase, source=row['id'], variant=name,
                          step=step + 1, steps=STEPS, completed=len(results),
                          seconds=round(time.time() - started, 1))
                    return tensors
                inputs = {k: maps[k] for k in gen.AOVS[:-1]}
                inputs.update(irradiance=maps['irradiance'] if cfg['irradiance'] else None,
                              prompt=[PROMPTS[prompt_key]], height=512, width=512,
                              guidance_scale=cfg['text'], image_guidance_scale=cfg['image'],
                              num_inference_steps=STEPS, output_type='np', required_aovs=gen.AOVS,
                              generator=torch.Generator(device='cuda').manual_seed(SEED),
                              callback_on_step_end=callback, callback_on_step_end_tensor_inputs=['latents'])
                unknown = set(inputs) - set(allowed)
                if unknown:
                    raise ValueError('Unknown pipeline inputs: ' + repr(unknown))
                with torch.inference_mode():
                    result = pipe(**inputs)
                array = gen.checked_array(result.images[0], (512, 512, 3))
                im = Image.fromarray(np.rint(array * 255).astype('uint8'))
                im.save(folder / 'rain_512.png')
                left, top = row['padding']
                rw, rh = row['resized_size']
                im = im.crop((left, top, left + rw, top + rh)).resize(tuple(row['original_size']), Image.Resampling.BILINEAR)
                im.save(folder / 'rain.jpg', quality=95)
                if len(trace) != STEPS:
                    raise RuntimeError('Missing callback steps')
                if cfg['schedule'] and len({(t['text'], t['image']) for t in trace}) != 2:
                    raise RuntimeError('Scheduled guidance did not change')
                origin = 'new_generation'
            record = dict(source_id=row['id'], variant=name, phase=phase, source=row['image'],
                          roundtrip=str(srcdir / 'roundtrip.jpg'), label=row['label'],
                          video_id=str(Path(row['source']).parent), source_sha256=row['image_sha256'],
                          attribute_sha256=attr_hash, prompt=PROMPTS[prompt_key], requested_intensity=prompt_key,
                          physical_rain_rate=None, image=str(folder / 'rain.jpg'),
                          image_sha256=sha(folder / 'rain.jpg'), settings=cfg, trace=trace,
                          seed=SEED, steps=STEPS, seconds=round(time.time() - started, 2),
                          origin=origin, supervision_status='unverified', scope='evaluation_only')
            save(meta_path, record)
            results.append(record)
            save(ROOT / ('records_' + phase + '.json'), results)
            state('IMAGE_SAVED', phase=phase, source=row['id'], variant=name, completed=len(results))
        del maps
    save(ROOT / ('records_' + phase + '.json'), results)
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    return results


def evaluate(records, phase):
    metrics_dir = JOB / 'image_evaluation_20261117'
    metric = module('rain_pilot_metrics', metrics_dir / 'evaluate.py')
    dest = ROOT / ('metrics_' + phase)
    dest.mkdir(exist_ok=True)
    metric.OUT_ROOT = dest
    items = []
    for r in records:
        # Existing implementation has a fixed rain/fog API. Both refer to the same
        # rain image here; only the rain results are exported or counted.
        items.append(dict(id=r['source_id'] + '__' + r['variant'], paths=dict(
            source=r['source'], roundtrip=r['roundtrip'], rain=r['image'], fog=r['image'])))
    checks = {}
    clips, cmem = metric.clip_scores(items, checks)
    dinos, shapes, dmem = metric.dino_scores(items, checks)
    output = []
    for r, item in zip(records, items):
        ident = item['id']
        c = clips[ident]
        output.append(dict(source_id=r['source_id'], variant=r['variant'],
                           clip_rain=c['rain']['rain'], clip_wet_only=c['rain']['wet_only'],
                           clip_clear=c['rain']['clear'], clip_delta_rain=c['rain']['rain']-c['roundtrip']['rain'],
                           **dinos[ident]['rain'], seconds=r['seconds']))
    metric.write_csv(dest / 'image_scores.csv', output)
    save(dest / 'checks.json', dict(checks=checks, clip_memory=cmem, dino_memory=dmem,
                                   duplicate_api_slot='fog aliases rain; excluded from all reporting', shapes=shapes))
    summary = []
    for variant in sorted({r['variant'] for r in output}):
        subset = [r for r in output if r['variant'] == variant]
        summary.append(dict(variant=variant, n=len(subset), **{
            k: sum(r[k] for r in subset)/len(subset) for k in ('clip_rain', 'clip_wet_only',
            'clip_delta_rain', 'dino_roundtrip_generated_mse')}))
    save(dest / 'summary.json', summary)
    return output


def review_sheets(records, phase):
    from PIL import Image, ImageDraw
    for source_id in SOURCE_IDS:
        subset = [r for r in records if r['source_id'] == source_id]
        paths = [('SOURCE', subset[0]['source']), ('ROUNDTRIP', subset[0]['roundtrip'])]
        paths += [(r['variant'], r['image']) for r in subset]
        tile_w, tile_h = 640, 260
        sheet = Image.new('RGB', (tile_w*2, tile_h*((len(paths)+1)//2)), '#eeeeee')
        draw = ImageDraw.Draw(sheet)
        for index, (label, path) in enumerate(paths):
            x, y = (index % 2)*tile_w, (index//2)*tile_h
            draw.text((x+8, y+4), label, fill='black')
            with Image.open(path) as im:
                im = im.convert('RGB')
                im.thumbnail((tile_w, tile_h-28))
                sheet.paste(im, (x+(tile_w-im.width)//2, y+24))
        sheet.save(ROOT / (source_id + '_' + phase + '_comparison.jpg'), quality=93)
        for r in subset:
            with Image.open(r['image']) as im:
                im = im.convert('RGB')
                overlay = ImageDraw.Draw(im)
                for line in Path(r['label']).read_text().splitlines():
                    values = list(map(float, line.split()))
                    if len(values) >= 4:
                        overlay.line(list(zip(values[::2], values[1::2])), fill='#00ff33', width=3)
                im.save(Path(r['image']).with_name('inherited_gt_UNVERIFIED.jpg'), quality=93)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('fidelity', 'intensity'), default='fidelity')
    parser.add_argument('--base-arm', choices=('fixed', 'scheduled', 'irradiance'), default='fixed')
    args = parser.parse_args()
    with (ROOT / 'pilot.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            results = generate(args.phase, args.base_arm)
            review_sheets(results, args.phase)
            state('EVALUATING', phase=args.phase, images=len(results))
            evaluate(results, args.phase)
            state('COMPLETED', phase=args.phase, images=len(results),
                  new_images=sum(r['origin']=='new_generation' for r in results), manual_review='pending')
        except Exception as exc:
            state('FAILED', phase=args.phase, error=repr(exc))
            raise


if __name__ == '__main__':
    main()
