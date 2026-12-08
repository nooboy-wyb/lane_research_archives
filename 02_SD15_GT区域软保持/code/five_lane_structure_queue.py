"""Bounded RGB/ControlNet comparison, dispatched after the frozen CLR E10 queue."""
import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback


RUNTIME = '/root/autodl-tmp/IntrinsicWeather_download_20261116/autopilot_20261117/env/bin/python'
MODELS = Path('/root/autodl-tmp/IntrinsicWeather_download_20261116/hybrid_control_models')
IDS = ['hg1685', 'hg1716', 'hg1571', 'hg1452', 'hg1258']
ARMS = ['hg_reference', 'gt_band_control']
SIZE = (1600, 576)
RESERVE = 8 * 1024 ** 3


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def state(root, stage, **details):
    value = dict(stage=stage, pid=os.getpid(), epoch_time=time.time(), **details)
    save(root / 'records/generation_status.json', value)
    print(json.dumps(value), flush=True)


def identity(pid):
    try:
        fields = Path('/proc/' + str(pid) + '/stat').read_text().split(') ', 1)[1].split()
        return fields[19] if fields[0] != 'Z' else None
    except FileNotFoundError:
        return None


def parent_ready(stage, alive):
    assert stage not in ['FAILED', 'HELD', 'CANCELLED'], 'Parent failed; generation held'
    if alive:
        return False
    assert stage == 'COMPLETED', 'Parent stopped without completion; generation held'
    return True


def environment(cpu=False):
    result = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
                  TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
    if cpu:
        result['CUDA_VISIBLE_DEVICES'] = ''
    else:
        result.pop('CUDA_VISIBLE_DEVICES', None)
    return result


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def control_tensor(root, source_id, arm):
    import torch
    from diffusers.image_processor import VaeImageProcessor
    from PIL import Image

    image = Image.open(root / 'images' / source_id / (arm + '.png')).convert('RGB')
    image = image.resize(SIZE, Image.Resampling.BILINEAR)
    processor = VaeImageProcessor(vae_scale_factor=8, do_convert_rgb=True, do_normalize=False)
    tensor = processor.preprocess(image, height=SIZE[1], width=SIZE[0]).to(dtype=torch.float16)
    return torch.cat([tensor, tensor]), image


def verify_inputs(root, protocol):
    assert sha(__file__) == protocol['code_sha256'], 'Worker changed'
    for relative, digest in protocol['input_manifests'].items():
        assert sha(root / relative) == digest, relative
    rows = read(root / 'records/inputs.json')
    assert [row['id'] for row in rows] == IDS
    for row in rows:
        for key in ['source', 'label', 'historical_rain']:
            assert sha(row[key]) == row[key + '_sha256'], row[key]
        for entry in row['files']:
            assert sha(root / entry['path']) == entry['sha256'], entry['path']
    for asset in protocol['models']:
        assert sha(asset['path']) == asset['sha256'], asset['path']
    return rows


def prepare(root, parent):
    import torch
    from diffusers import StableDiffusionControlNetImg2ImgPipeline
    import inspect

    target = root / 'records/protocol_generation.json'
    assert not target.exists(), 'Frozen generation protocol exists'
    assert not torch.cuda.is_initialized(), 'CPU preparation only'
    assert 'callback_on_step_end' in inspect.signature(StableDiffusionControlNetImg2ImgPipeline.__call__).parameters
    assets_path = root.parent / '20261130_22_hglane_weather_hybrid_r01/records/control_assets.json'
    parent_service = read(parent / 'records/service.json')
    start_ticks = identity(parent_service['pid'])
    assert start_ticks is not None, 'Expected active predecessor'
    controls = []
    for source_id in IDS:
        tensors = [control_tensor(root, source_id, arm)[0] for arm in ARMS]
        controls.append(dict(id=source_id, hashes={arm: tensor_sha(tensor) for arm, tensor in zip(ARMS, tensors)},
                             shape=list(tensors[0].shape), identical=bool(torch.equal(*tensors))))
    protocol = dict(size=SIZE, seed=42, steps=30, cfg=6., control_scale=1., strength=.45,
                    scheduler='EulerDiscreteScheduler Karras', prompt='falling rain, daytime',
                    negative='Low-quality, distorted, unrealistic proportions, dull colors, out of focus, messy background, duplicate characters, foggy.',
                    ids=IDS, arms=ARMS, controls=controls, maximum_new_rgb=10,
                    expected_new_rgb=sum(1 if row['identical'] else 2 for row in controls),
                    code_sha256=sha(__file__), python=RUNTIME,
                    versions={name: importlib.metadata.version(name) for name in ['torch', 'diffusers', 'transformers', 'numpy', 'Pillow']},
                    models=read(assets_path), input_manifests={relative: sha(root / relative) for relative in ['records/inputs.json', 'records/protocol.json']},
                    parent=dict(root=str(parent), pid=parent_service['pid'], start_ticks=start_ticks,
                                boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                                protocol_sha256=sha(parent / 'records/protocol.json')),
                    disk_floor_gib=8, output_allowance_mib=256,
                    scope='SD1.5 RGB img2img bypass; not an IntrinsicWeather inverse-network repair or exact HG-Lane reproduction.',
                    training_approved=False, labels='Read-only original GT; no paste-back, relabeling or automatic dataset admission.',
                    review='Weather visibility, scene preservation, lane visibility and GT alignment separately; invisible does not imply invalid.',
                    budget='One paired seed per source, identical controls deduplicated; no automatic resampling or parameter search.')
    verify_inputs(root, protocol)
    save(target, protocol)
    assert not torch.cuda.is_initialized()
    save(root / 'records/generation_cpu_check.json', dict(passed=True, cuda_initialized=False,
         protocol_sha256=sha(target), control_shapes_checked=True, model_hashes_verified=True,
         expected_new_rgb=protocol['expected_new_rgb']))
    print(json.dumps(dict(prepared=True, expected_new_rgb=protocol['expected_new_rgb'], controls=controls)), flush=True)


def verify_parent(root, protocol):
    parent = Path(protocol['parent']['root'])
    assert sha(parent / 'records/protocol.json') == protocol['parent']['protocol_sha256']
    complete = read(parent / 'records/completed.json')
    assert complete['runs'] == 6 and complete['epochs'] == 10
    assert complete['steps_per_run'] == 28860 and complete['official_groups'] == 36
    files = []
    for model in ['clrnet', 'clrernet']:
        for arm in ['normal', 'hglane_rain', 'author_rain']:
            run_id = model + '_' + arm
            final = parent / 'checkpoints' / run_id / 'final.pth'
            receipt = read(final.parent / 'completed.json')
            assert receipt['steps'] == 28860 and receipt['epochs'] == 10 and receipt['run'] == run_id
            assert receipt['protocol_sha256'] == protocol['parent']['protocol_sha256']
            assert sha(final) == receipt['checkpoint_sha256']
            files.append(dict(run=run_id, checkpoint_sha256=receipt['checkpoint_sha256']))
            for split, count in [('val', 500), ('test', 1000)]:
                for condition in ['normal', 'hglane_rain', 'author_rain']:
                    metrics = read(parent / 'metrics' / (run_id + '_' + split + '_' + condition + '.json'))
                    official = [row for row in metrics if row['scope'] == 'HG_OFFICIAL_FRAME_HELDOUT']
                    assert len(official) == 1 and official[0]['images'] == count
                    assert official[0]['model'] == model and official[0]['training_arm'] == arm
                    assert official[0]['split'] == split and official[0]['evaluation_arm'] == condition
    summary = read(parent / 'metrics/summary.json')
    assert sum(row['scope'] == 'HG_OFFICIAL_FRAME_HELDOUT' for row in summary) == 36
    save(root / 'records/generation_parent_verified.json', dict(passed=True, runs=6, groups=36, checkpoints=files, epoch_time=time.time()))


def resources(root, allowance=True):
    assert shutil.disk_usage(root).free > RESERVE + (256 * 1024 ** 2 if allowance else 0), 'Disk reserve reached; generation held'


def queue(root):
    with (root / 'records/generation_queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = read(root / 'records/protocol_generation.json')
        assert sha(__file__) == protocol['code_sha256']
        check = read(root / 'records/generation_cpu_check.json')
        assert check['passed'] and check['protocol_sha256'] == sha(root / 'records/protocol_generation.json')
        parent = protocol['parent']
        assert Path('/proc/sys/kernel/random/boot_id').read_text().strip() == parent['boot_id'], 'Server restarted; predecessor identity invalid'
        state(root, 'WAITING_FOR_PARENT', parent=parent['root'], maximum_new_rgb=10, generation_started=False)
        while True:
            stage = read(Path(parent['root']) / 'records/status.json')['stage']
            if parent_ready(stage, identity(parent['pid']) == parent['start_ticks']):
                break
            time.sleep(30)
        state(root, 'WAITING_FOR_GPU', generation_started=False)
        with (root.parent / '.hglane_e10_gpu.lock').open('a') as gpu_lock:
            fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            verify_parent(root, protocol)
            resources(root)
            assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip(), 'GPU occupied; generation held'
            command = [protocol['python'], '-u', '-B', str(Path(__file__).resolve()), '--root', str(root), '--mode', 'generate']
            with (root / 'logs/generation.log').open('ab') as stream:
                child = subprocess.Popen(command, cwd=root / 'code', env=environment(), stdin=subprocess.DEVNULL,
                                         stdout=stream, stderr=subprocess.STDOUT, pass_fds=(gpu_lock.fileno(),))
            save(root / 'records/generation_process.json', dict(pid=child.pid, start_ticks=identity(child.pid), command=command))
            assert child.wait() == 0, 'Generation failed; preserve partial outputs'
            complete = read(root / 'records/completion_generation.json')
            assert complete['new_rgb'] == protocol['expected_new_rgb'] <= 10
            state(root, 'COMPLETED', new_rgb=complete['new_rgb'], review_status='needs_visual_review', training_approved=False)


def generate(root):
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, StableDiffusionControlNetImg2ImgPipeline, EulerDiscreteScheduler

    protocol = read(root / 'records/protocol_generation.json')
    rows = verify_inputs(root, protocol)
    assert {name: importlib.metadata.version(name) for name in protocol['versions']} == protocol['versions']
    assert not (root / 'records/completion_generation.json').exists(), 'Already generated'
    assert not any((root / 'images').glob('*/*/rain_native.png')), 'Existing partial outputs; manual audit needed'
    resources(root)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    state(root, 'LOADING_GENERATOR', generation_started=True)
    controlnet = ControlNetModel.from_pretrained(str(MODELS / 'canny'), variant='fp16', torch_dtype=torch.float16, local_files_only=True)
    base = StableDiffusionControlNetPipeline.from_pretrained(str(MODELS / 'sd15'), controlnet=controlnet,
        variant='fp16', torch_dtype=torch.float16, local_files_only=True, safety_checker=None,
        feature_extractor=None, requires_safety_checker=False).to('cuda')
    base.enable_vae_slicing()
    pipe = StableDiffusionControlNetImg2ImgPipeline(**base.components)
    pipe.set_progress_bar_config(disable=True)
    entries, pairs = [], []
    for row, control_record in zip(rows, protocol['controls']):
        source_id = row['id']
        source = Image.open(root / 'images' / source_id / 'source.png').convert('RGB')
        initial = source.resize(SIZE, Image.Resampling.BILINEAR)
        results = {}
        for arm in ARMS:
            if arm == ARMS[1] and control_record['identical']:
                results[arm] = results[ARMS[0]]
                continue
            resources(root, allowance=False)
            state(root, 'GENERATING', source_id=source_id, arm=arm, generated=len(entries))
            expected, control = control_tensor(root, source_id, arm)
            trace = dict(steps=[], control_calls=0, residual_norms=[], source_init_sha256=hashlib.sha256(initial.tobytes()).hexdigest())
            def before(module, args, kwargs):
                trace['control_calls'] += 1
                if 'control_sha256' not in trace:
                    tensor = kwargs['controlnet_cond']
                    trace.update(control_sha256=tensor_sha(tensor), control_shape=list(tensor.shape),
                                 conditioning_scale=float(kwargs['conditioning_scale']))
            def after(module, args, result):
                if not trace['residual_norms']:
                    trace['residual_norms'] = [float(value.float().norm()) for value in (*result[0], result[1])]
            def callback(pipeline, index, timestep, kwargs):
                trace['steps'].append(float(timestep))
                return kwargs
            pipe.scheduler = EulerDiscreteScheduler.from_config(base.scheduler.config, use_karras_sigmas=True)
            original_noise = pipe.scheduler.add_noise
            def add_noise(latents, noise, timesteps):
                assert 'noise_sha256' not in trace, 'Unexpected repeated initial noise injection'
                trace.update(noise_sha256=tensor_sha(noise), noise_shape=list(noise.shape), latent_sha256=tensor_sha(latents))
                return original_noise(latents, noise, timesteps)
            before_handle = controlnet.register_forward_pre_hook(before, with_kwargs=True)
            after_handle = controlnet.register_forward_hook(after)
            pipe.scheduler.add_noise = add_noise
            try:
                with torch.inference_mode():
                    values = pipe(prompt=protocol['prompt'], negative_prompt=protocol['negative'], image=initial,
                        control_image=control, strength=protocol['strength'], num_inference_steps=protocol['steps'],
                        guidance_scale=protocol['cfg'], controlnet_conditioning_scale=protocol['control_scale'],
                        generator=torch.Generator('cuda').manual_seed(protocol['seed']), output_type='np',
                        callback_on_step_end=callback).images[0]
            finally:
                before_handle.remove()
                after_handle.remove()
                pipe.scheduler.add_noise = original_noise
            assert np.isfinite(values).all() and values.shape == (SIZE[1], SIZE[0], 3)
            assert trace['control_calls'] == len(trace['steps']) > 0
            assert trace['control_sha256'] == tensor_sha(expected) == control_record['hashes'][arm]
            assert trace['control_shape'] == list(expected.shape) and trace['conditioning_scale'] == 1.
            assert trace['residual_norms'] and all(np.isfinite(trace['residual_norms'])) and max(trace['residual_norms']) > 0
            assert 'noise_sha256' in trace
            folder = root / 'images' / source_id / arm
            folder.mkdir()
            np.save(folder / 'rain.npy', values)
            image = Image.fromarray((values * 255).clip(0, 255).astype(np.uint8))
            image.save(folder / 'rain_native.png')
            image.resize(source.size, Image.Resampling.BILINEAR).save(folder / 'rain.png')
            overlay = Image.open(folder / 'rain.png').convert('RGB')
            draw = ImageDraw.Draw(overlay)
            for line in Path(row['label']).read_text().splitlines():
                coords = list(map(float, line.split()))
                if len(coords) >= 4:
                    draw.line(list(zip(coords[::2], coords[1::2])), fill=(255, 40, 40), width=3)
            overlay.save(folder / 'gt_overlay.png')
            save(folder / 'trace.json', trace)
            entry = dict(id=source_id, arm=arm, review_status='needs_visual_review',
                         files=[dict(path=str(path.relative_to(root)), sha256=sha(path)) for path in sorted(folder.iterdir())])
            entries.append(entry)
            results[arm] = dict(folder=str(folder), trace=trace)
            save(root / 'records/generated_images.json', entries)
        first, second = [results[arm]['trace'] for arm in ARMS]
        assert all(first[key] == second[key] for key in ['noise_sha256', 'noise_shape', 'latent_sha256', 'source_init_sha256', 'steps'])
        assert (first['control_sha256'] == second['control_sha256']) == control_record['identical']
        pairs.append(dict(id=source_id, identical_controls=control_record['identical'], paired_noise=True, results=results))
    cell = (820, 295)
    sheet = Image.new('RGB', (cell[0] * 4, (cell[1] + 28) * len(rows)), '#151b23')
    draw = ImageDraw.Draw(sheet)
    for row_index, (row, pair) in enumerate(zip(rows, pairs)):
        paths = [root / 'images' / row['id'] / name for name in ['source.png', 'historical_rain.png']]
        paths += [Path(pair['results'][arm]['folder']) / 'rain.png' for arm in ARMS]
        for column, (name, path) in enumerate(zip(['source', 'historical Weather', *ARMS], paths)):
            position = (column * cell[0], row_index * (cell[1] + 28))
            draw.text((position[0] + 8, position[1] + 8), row['id'] + ' ' + name, fill='white')
            sheet.paste(Image.open(path).convert('RGB').resize(cell, Image.Resampling.BILINEAR), (position[0], position[1] + 28))
    sheet.save(root / 'review/generation_comparison.jpg', quality=92)
    verify_inputs(root, protocol)
    assert len(entries) == protocol['expected_new_rgb'] <= 10
    save(root / 'records/paired_generation.json', pairs)
    save(root / 'records/completion_generation.json', dict(new_rgb=len(entries), pairs=5, paired_noise_verified=True,
         protocol_sha256=sha(root / 'records/protocol_generation.json'), original_gt_unchanged=True,
         review_status='needs_visual_review', training_approved=False, finished=time.time()))


def guard_check():
    assert not parent_ready('TRAINING', True)
    assert not parent_ready('COMPLETED', True)
    assert parent_ready('COMPLETED', False)
    for stage, alive in [('FAILED', True), ('FAILED', False), ('TRAINING', False)]:
        try:
            parent_ready(stage, alive)
        except AssertionError:
            continue
        raise AssertionError('Unsafe parent guard: ' + stage)
    print('PARENT_GUARD_CHECK_PASSED', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--mode', required=True, choices=['prepare', 'guard-check', 'queue', 'generate'])
    parser.add_argument('--parent')
    args = parser.parse_args()
    root = Path(args.root).resolve()
    try:
        if args.mode == 'prepare':
            prepare(root, Path(args.parent).resolve())
        elif args.mode == 'guard-check':
            guard_check()
        elif args.mode == 'queue':
            queue(root)
        else:
            generate(root)
    except BaseException as error:
        state(root, 'HELD' if args.mode == 'queue' else 'FAILED', error=repr(error), automatic_retry=False)
        traceback.print_exc()
        raise


if __name__ == '__main__':
    main()
