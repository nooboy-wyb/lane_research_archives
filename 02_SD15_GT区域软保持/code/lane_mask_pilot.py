"""Paired GT-region latent anchoring pilot on the existing SD1.5 bypass."""
import argparse
import fcntl
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import time

import five_lane_structure_queue as prior


ARMS = {'unprotected': 0.0, 'soft_mask': 0.5}


def region_tensor(image, latent_size, device, dtype):
    import numpy as np
    import torch
    import torch.nn.functional as functional

    values = np.asarray(image.convert('L'), dtype=np.float32).copy() / 255.0
    assert set(np.unique(values)).issubset({0.0, 1.0})
    tensor = torch.from_numpy(values)[None, None].to(device=device, dtype=dtype)
    return functional.interpolate(tensor, size=latent_size, mode='area')


def anchor(latents, reference, region, coefficient):
    import torch

    assert 0 <= coefficient <= 1
    assert latents.shape == reference.shape
    assert region.shape == (1, 1, *latents.shape[-2:])
    assert bool(torch.isfinite(reference).all())
    if coefficient == 0:
        return latents
    weight = coefficient * region
    return torch.where(region > 0, (1 - weight) * latents + weight * reference, latents)


def check_math():
    import numpy as np
    import torch
    from PIL import Image
    from diffusers import EulerDiscreteScheduler

    source = torch.arange(48, dtype=torch.float32).reshape(1, 4, 3, 4) / 48
    noise = torch.full_like(source, 0.25)
    proposed = source + 0.75
    values = np.zeros((24, 32), dtype=np.uint8)
    values[:, 8:16] = 255
    region = region_tensor(Image.fromarray(values), (3, 4), 'cpu', torch.float32)
    assert torch.equal(anchor(proposed, source, region, 0), proposed)
    selected = (region > 0).expand_as(source)
    blended = anchor(proposed, source, region, .5)
    assert torch.equal(blended[~selected], proposed[~selected])
    assert torch.allclose(blended[selected], (source + proposed)[selected] / 2)
    assert torch.equal(anchor(proposed, source, torch.ones_like(region), 1), source)
    scheduler = EulerDiscreteScheduler(use_karras_sigmas=True)
    scheduler.set_timesteps(30)
    begin = 17
    scheduler.set_begin_index(begin)
    current = scheduler.add_noise(source, noise, scheduler.timesteps[begin:begin + 1])
    for timestep in scheduler.timesteps[begin:]:
        scheduler.scale_model_input(current, timestep)
        current = scheduler.step(torch.zeros_like(current), timestep, current).prev_sample
        next_index = scheduler.step_index
        reference = source + scheduler.sigmas[next_index] * noise
        if next_index < len(scheduler.timesteps):
            actual = scheduler.add_noise(source, noise, scheduler.timesteps[next_index:next_index + 1])
            assert torch.equal(reference, actual)
        else:
            assert scheduler.sigmas[next_index] == 0 and torch.equal(reference, source)
    return dict(passed=True, zero_weight_identity=True, outside_region_unchanged=True,
                next_sigma_matches_scheduler=True, terminal_sigma_zero=True)


def verify(root):
    protocol = prior.read(root / 'records/protocol.json')
    assert prior.sha(__file__) == protocol['code_sha256']
    assert prior.sha(prior.__file__) == protocol['helper_sha256']
    old = Path(protocol['reference'])
    assert prior.sha(old / 'records/protocol_generation.json') == protocol['reference_protocol_sha256']
    for entry in protocol['inputs']:
        assert prior.sha(entry['source']) == entry['source_sha256']
        assert prior.sha(entry['label']) == entry['label_sha256']
        for item in entry['files']:
            assert prior.sha(root / item['path']) == item['sha256']
    for asset in protocol['models']:
        assert prior.sha(asset['path']) == asset['sha256']
    return protocol


def prepare(root, reference):
    import numpy as np
    import torch
    from PIL import Image
    from diffusers import StableDiffusionControlNetImg2ImgPipeline

    target = root / 'records/protocol.json'
    assert not target.exists()
    assert not torch.cuda.is_initialized()
    assert 'callback_on_step_end' in inspect.signature(StableDiffusionControlNetImg2ImgPipeline.__call__).parameters
    previous = prior.read(reference / 'records/protocol_generation.json')
    rows = prior.verify_inputs(reference, previous)
    assert prior.read(reference / 'records/completion_generation.json')['new_rgb'] == 10
    inputs = []
    for row in rows:
        folder = root / 'images' / row['id']
        folder.mkdir(exist_ok=True)
        for filename in ['source.png', 'lane_band.png', 'gt_band_control.png']:
            shutil.copyfile(reference / 'images' / row['id'] / filename, folder / filename)
        mask = Image.open(folder / 'lane_band.png').convert('L')
        assert mask.size == (1640, 590)
        model_mask = mask.resize(prior.SIZE, Image.Resampling.NEAREST)
        model_mask.save(folder / 'region_mask_model.png')
        tensor = region_tensor(model_mask, (72, 200), 'cpu', torch.float32)
        assert tensor.min() == 0 and tensor.max() > 0 and tensor.max() <= 1
        entry = dict(id=row['id'], source=row['source'], label=row['label'],
                     source_sha256=row['source_sha256'], label_sha256=row['label_sha256'],
                     source_band_pixels=int(np.count_nonzero(np.asarray(mask))),
                     latent_region_shape=list(tensor.shape), latent_region_sha256=prior.tensor_sha(tensor),
                     latent_nonzero=int(torch.count_nonzero(tensor)),
                     files=[dict(path=str(path.relative_to(root)), sha256=prior.sha(path))
                            for path in sorted(folder.iterdir())])
        inputs.append(entry)
    protocol = dict(reference=str(reference), reference_protocol_sha256=prior.sha(reference / 'records/protocol_generation.json'),
                    code_sha256=prior.sha(__file__), helper_sha256=prior.sha(prior.__file__),
                    inputs=inputs, models=previous['models'], versions=previous['versions'],
                    size=prior.SIZE, seed=previous['seed'], steps=previous['steps'], cfg=previous['cfg'],
                    control_scale=previous['control_scale'], strength=previous['strength'],
                    prompt=previous['prompt'], negative=previous['negative'], arms=ARMS,
                    control='Same gt_band_control in both arms; full band is a separate callback input.',
                    mechanism='After each Euler step: z <- z + alpha*M*(z_source + sigma_next*epsilon - z).',
                    mask='16px original GT band; nearest resize to model size; area resize to latent grid.',
                    scope='Source-latent soft anchoring, not pure geometry protection, exact HG-Lane reproduction or IntrinsicWeather repair.',
                    occlusions='Preserve observed source evidence softly, including occluders; no white-line painting or visibility segmentation.',
                    limitations='Latent mask has 8px spatial resolution; decoder influence can cross its boundary. Band weather may be weakened.',
                    budget='5 fixed sources, one paired seed, two arms, 10 images; no training or parameter search.',
                    maximum_new_rgb=10, training_approved=False)
    prior.save(target, protocol)
    verify(root)
    result = check_math()
    assert not torch.cuda.is_initialized()
    prior.save(root / 'records/cpu_check.json', dict(**result, cuda_initialized=False,
               protocol_sha256=prior.sha(target), masks_verified=5))


def run(root):
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, StableDiffusionControlNetImg2ImgPipeline, EulerDiscreteScheduler

    with (root / 'records/queue.lock').open('a') as lock, (root.parent / '.hglane_e10_gpu.lock').open('a') as gpu_lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = verify(root)
        check = prior.read(root / 'records/cpu_check.json')
        assert check['passed'] and check['protocol_sha256'] == prior.sha(root / 'records/protocol.json')
        assert not (root / 'records/completed.json').exists()
        assert not list((root / 'images').glob('*/*/rain_native.png'))
        assert not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
        prior.resources(root)
        assert {name: prior.importlib.metadata.version(name) for name in protocol['versions']} == protocol['versions']
        torch.set_num_threads(4)
        torch.manual_seed(42)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        prior.state(root, 'LOADING_GENERATOR')
        controlnet = ControlNetModel.from_pretrained(str(prior.MODELS / 'canny'), variant='fp16', torch_dtype=torch.float16, local_files_only=True)
        base = StableDiffusionControlNetPipeline.from_pretrained(str(prior.MODELS / 'sd15'), controlnet=controlnet,
            variant='fp16', torch_dtype=torch.float16, local_files_only=True, safety_checker=None,
            feature_extractor=None, requires_safety_checker=False).to('cuda')
        base.enable_vae_slicing()
        pipe = StableDiffusionControlNetImg2ImgPipeline(**base.components)
        pipe.set_progress_bar_config(disable=True)
        pairs = []
        metrics = []
        for row in protocol['inputs']:
            folder = root / 'images' / row['id']
            source = Image.open(folder / 'source.png').convert('RGB')
            initial = source.resize(prior.SIZE, Image.Resampling.BILINEAR)
            expected, control = prior.control_tensor(root, row['id'], 'gt_band_control')
            region = region_tensor(Image.open(folder / 'region_mask_model.png'), (72, 200), 'cuda', torch.float16)
            traces = {}
            outputs = {}
            for arm, coefficient in ARMS.items():
                prior.resources(root, allowance=False)
                prior.state(root, 'GENERATING', source_id=row['id'], arm=arm, images=len(metrics))
                trace = dict(alpha=coefficient, steps=[], control_calls=0, mask_sha256=prior.tensor_sha(region),
                             mask_shape=list(region.shape), source_init_sha256=hashlib.sha256(initial.tobytes()).hexdigest())
                captured = {}
                pipe.scheduler = EulerDiscreteScheduler.from_config(base.scheduler.config, use_karras_sigmas=True)
                original_add = pipe.scheduler.add_noise

                def capture_noise(latents, noise, timesteps):
                    assert not captured
                    captured.update(source=latents.detach().clone(), noise=noise.detach().clone())
                    trace.update(noise_sha256=prior.tensor_sha(noise), latent_sha256=prior.tensor_sha(latents))
                    return original_add(latents, noise, timesteps)

                def before(module, args, kwargs):
                    trace['control_calls'] += 1
                    if 'control_sha256' not in trace:
                        trace['control_sha256'] = prior.tensor_sha(kwargs['controlnet_cond'])

                def callback(pipeline, index, timestep, kwargs):
                    latents = kwargs['latents']
                    next_index = pipeline.scheduler.step_index
                    sigma = pipeline.scheduler.sigmas[next_index].to(device=latents.device, dtype=latents.dtype)
                    reference = captured['source'] + sigma * captured['noise']
                    updated = anchor(latents, reference, region, coefficient)
                    outside = (region == 0).expand_as(latents)
                    assert torch.equal(updated[outside], latents[outside])
                    correction = (updated - latents).float()
                    selected = (region > 0).expand_as(latents)
                    trace['steps'].append(dict(index=index, timestep=float(timestep), next_sigma=float(sigma),
                        latent_before_sha256=prior.tensor_sha(latents), latent_after_sha256=prior.tensor_sha(updated),
                        band_correction_mean=float(correction[selected].abs().mean()),
                        outside_correction_max=float(correction[outside].abs().max())))
                    kwargs['latents'] = updated
                    return kwargs

                handle = controlnet.register_forward_pre_hook(before, with_kwargs=True)
                pipe.scheduler.add_noise = capture_noise
                try:
                    with torch.inference_mode():
                        values = pipe(prompt=protocol['prompt'], negative_prompt=protocol['negative'], image=initial,
                            control_image=control, strength=protocol['strength'], num_inference_steps=protocol['steps'],
                            guidance_scale=protocol['cfg'], controlnet_conditioning_scale=protocol['control_scale'],
                            generator=torch.Generator('cuda').manual_seed(protocol['seed']), output_type='np',
                            callback_on_step_end=callback, callback_on_step_end_tensor_inputs=['latents']).images[0]
                finally:
                    handle.remove()
                    pipe.scheduler.add_noise = original_add
                assert values.shape == (576, 1600, 3) and np.isfinite(values).all()
                assert trace['control_calls'] == len(trace['steps']) > 0
                assert trace['control_sha256'] == prior.tensor_sha(expected)
                assert trace['steps'][-1]['next_sigma'] == 0
                assert all(step['outside_correction_max'] == 0 for step in trace['steps'])
                if coefficient:
                    assert all(step['band_correction_mean'] > 0 for step in trace['steps'])
                else:
                    assert all(step['band_correction_mean'] == 0 for step in trace['steps'])
                    historical = Path(protocol['reference']) / 'images' / row['id'] / 'gt_band_control/rain.npy'
                    assert np.array_equal(values, np.load(historical)), 'Unprotected arm differs from frozen reference'
                    trace['historical_baseline_exact_match'] = True
                destination = folder / arm
                destination.mkdir()
                generated = Image.fromarray((values * 255).clip(0, 255).astype(np.uint8))
                generated.save(destination / 'rain_native.png')
                generated = generated.resize(source.size, Image.Resampling.BILINEAR)
                generated.save(destination / 'rain.png')
                overlay = generated.copy()
                draw = ImageDraw.Draw(overlay)
                for line in Path(row['label']).read_text().splitlines():
                    coords = list(map(float, line.split()))
                    if len(coords) >= 4:
                        draw.line(list(zip(coords[::2], coords[1::2])), fill=(255, 40, 40), width=3)
                overlay.save(destination / 'gt_overlay.png')
                trace['files'] = [dict(path=str(path.relative_to(root)), sha256=prior.sha(path)) for path in sorted(destination.iterdir())]
                prior.save(destination / 'trace.json', trace)
                traces[arm] = trace
                outputs[arm] = np.asarray(generated).astype(np.float32) / 255
                source_values = np.asarray(source).astype(np.float32) / 255
                full_band = np.asarray(Image.open(folder / 'lane_band.png')) > 0
                difference = np.abs(outputs[arm] - source_values).mean(axis=2)
                metrics.append(dict(id=row['id'], arm=arm, band_rgb_mae=float(difference[full_band].mean()),
                                    outside_rgb_mae=float(difference[~full_band].mean()),
                                    interpretation='Appearance retention diagnostic only; not geometry error, GT validity or weather score.'))
            for key in ['noise_sha256', 'latent_sha256', 'control_sha256', 'mask_sha256', 'source_init_sha256']:
                assert traces['unprotected'][key] == traces['soft_mask'][key], key
            first = [traces[arm]['steps'][0] for arm in ARMS]
            assert first[0]['latent_before_sha256'] == first[1]['latent_before_sha256']
            assert first[0]['latent_after_sha256'] != first[1]['latent_after_sha256']
            assert not np.array_equal(outputs['unprotected'], outputs['soft_mask'])
            pairs.append(dict(id=row['id'], paired_inputs_verified=True, first_step_mask_effect=True, traces=traces))
            prior.save(root / 'records/pairs.json', pairs)
            prior.save(root / 'metrics/diagnostics.json', metrics)
        cell = (820, 295)
        sheet = Image.new('RGB', (cell[0] * 3, (cell[1] + 28) * 5), '#151b23')
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(protocol['inputs']):
            for column, name in enumerate(['source', *ARMS]):
                path = root / 'images' / row['id'] / ('source.png' if name == 'source' else name + '/rain.png')
                position = (column * cell[0], index * (cell[1] + 28))
                draw.text((position[0] + 8, position[1] + 8), row['id'] + ' ' + name, fill='white')
                sheet.paste(Image.open(path).resize(cell, Image.Resampling.BILINEAR), (position[0], position[1] + 28))
        sheet.save(root / 'review/comparison.jpg', quality=94)
        verify(root)
        assert len(metrics) == 10 and len(pairs) == 5
        prior.save(root / 'records/completed.json', dict(pairs=5, new_rgb=10, mask_effect_verified=True,
            baseline_exact_matches=5, original_gt_unchanged=True, training_approved=False,
            review_status='needs_visual_review', protocol_sha256=prior.sha(root / 'records/protocol.json'), finished=time.time()))
        prior.state(root, 'COMPLETED', new_rgb=10, training_approved=False, review_status='needs_visual_review')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True)
    parser.add_argument('--mode', required=True, choices=['prepare', 'run'])
    parser.add_argument('--reference')
    args = parser.parse_args()
    root = Path(args.root).resolve()
    try:
        if args.mode == 'prepare':
            prepare(root, Path(args.reference).resolve())
        else:
            run(root)
    except BaseException as error:
        prior.state(root, 'FAILED', error=repr(error), automatic_retry=False)
        raise


if __name__ == '__main__':
    main()
