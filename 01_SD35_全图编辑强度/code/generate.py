"""Use released models unchanged; isolate the reversible image-coordinate adapter."""
import argparse
import gc
import random
import sys
import time
import numpy as np
from PIL import Image, ImageDraw
from common import *

sys.path.insert(0, str(UPSTREAM))
PROMPTS = dict(albedo='Albedo (diffuse basecolor)', normal='Camera-space Normal',
               roughness='Roughness', metallic='Metallicness', irradiance='Irradiance (lighting)')
WEATHER = dict(rain='A rainy day.', fog='A foggy day.')


def checked_array(value, shape=None, allow_constant=False):
    value = np.asarray(value)
    assert value.ndim == 3 and value.shape[2] == 3, str(value.shape)
    assert np.isfinite(value).all(), 'Nonfinite generated pixels'
    if shape is not None:
        assert value.shape == shape, str(value.shape)
    assert value.min() >= -0.001 and value.max() <= 1.001
    if not allow_constant:
        assert value.std() > 0.005, 'Nearly constant RGB output'
    return value.astype(np.float32)


def image01(path):
    return np.asarray(Image.open(path).convert('RGB'), dtype=np.float32) / 255


def tensor01(path):
    import torch
    return torch.from_numpy(image01(path)).permute(2, 0, 1).unsqueeze(0)


def sample_rows(partition):
    rows = manifest()
    return rows[:9] if partition == 'pilot' else rows[9:]


def prepare():
    if (JOB / 'sources.json').exists():
        assert len(manifest()) == SOURCE_COUNT + 1
        return
    train = [s.split()[0].lstrip('/') for s in (CULANE / 'list/train_gt.txt').read_text().splitlines() if s.strip()]
    held = [s.split()[0].lstrip('/') for name in ('val.txt', 'test.txt')
            for s in (CULANE / 'list' / name).read_text().splitlines() if s.strip()]
    assert len(set(train)) == 88880 and not set(train).intersection(held)
    forbidden_clips = {str(Path(s).parent) for s in held}
    groups = {}
    for name in train:
        clip = str(Path(name).parent)
        if clip not in forbidden_clips:
            groups.setdefault(clip, []).append(name)
    rng = random.Random(SEED)
    clips = sorted(groups)
    rng.shuffle(clips)
    selected = []
    for clip in clips:
        options = sorted(groups[clip])
        rng.shuffle(options)
        for name in options:
            p = CULANE / name
            label = p.with_suffix('.lines.txt')
            if not p.is_file() or not label.is_file() or not label.read_text().strip():
                continue
            # Require parseable supervision, not an automatic validity verdict.
            points = [list(map(float, line.split())) for line in label.read_text().splitlines() if line.strip()]
            if not all(len(v) >= 6 and len(v) % 2 == 0 and np.isfinite(v).all() for v in points):
                continue
            selected.append(dict(id='scene%04d' % len(selected), source=name,
                                 image=str(p), label=str(label), split='CULane_train'))
            break
        if len(selected) == SOURCE_COUNT:
            break
    assert len(selected) == SOURCE_COUNT
    official = dict(id='official_image1', image=str(UPSTREAM / 'assets/examples/image/1.png'),
                    label=None, source=None, split='upstream_example')
    rows = [official] + selected
    for row in rows:
        folder = JOB / 'images' / row['id']
        folder.mkdir(parents=True, exist_ok=True)
        im = Image.open(row['image']).convert('RGB')
        w, h = im.size
        factor = min(SIZE / w, SIZE / h)
        rw, rh = round(w * factor), round(h * factor)
        left, top = (SIZE - rw) // 2, (SIZE - rh) // 2
        canvas = Image.new('RGB', (SIZE, SIZE), (128, 128, 128))
        canvas.paste(im.resize((rw, rh), Image.Resampling.BILINEAR), (left, top))
        canvas.save(folder / 'input512.png')
        control = canvas.crop((left, top, left + rw, top + rh)).resize((w, h), Image.Resampling.BILINEAR)
        control.save(folder / 'roundtrip.jpg', quality=95)
        row.update(original_size=[w, h], resized_size=[rw, rh], padding=[left, top],
                   image_sha256=digest(row['image']), gt_status='inherited_unverified')
    atomic(JOB / 'sources.json', dict(samples=rows, seed=SEED, unique_clips=SOURCE_COUNT,
           adapter='Aspect-preserving bilinear fit into neutral-gray 512 square; crop exact padding then restore original dimensions.',
           dino_input='RGB [0,1] as documented by upstream feature helper; inverse RGB [-1,1].',
           no_claim='No assertion of clear source weather or retained generated lane geometry.'))


def features(rows):
    import torch
    from transformers import AutoImageProcessor, AutoModel
    from extract_dino_feature import extract_patch_tokens_min_windows
    processor = AutoImageProcessor.from_pretrained(str(DOWNLOAD / 'dinov2_base'), local_files_only=True)
    model = AutoModel.from_pretrained(str(DOWNLOAD / 'dinov2_base'), local_files_only=True).cuda().eval()
    for row in rows:
        folder = JOB / 'images' / row['id']
        path = folder / 'dino.pt'
        if path.exists():
            continue
        with torch.inference_mode():
            feats = extract_patch_tokens_min_windows(tensor01(folder / 'input512.png').cuda(), model,
                                                     processor, window_size=224, device='cuda')
        assert torch.isfinite(feats).all()
        torch.save(feats.cpu(), path)
        print('FEATURE', row['id'], list(feats.shape), flush=True)


def build_pipe(kind, offload):
    import torch
    from accelerate import init_empty_weights
    if kind == 'inverse':
        from custom_model.transformer import SD3Transformer2DModel as Transformer
        from inverse_renderer_pipeline import StableDiffusion3InstructPix2PixPipeline as Pipeline
        paths = sorted((DOWNLOAD / 'checkpoints/InverseRenderer-512').glob('pytorch_model-*-of-*.bin'))
        channels = 32
    else:
        from diffusers import SD3Transformer2DModel as Transformer
        from forward_renderer_pipeline import StableDiffusion3InstructPix2PixPipeline as Pipeline
        paths = [DOWNLOAD / 'checkpoints/ForwardRenderer/pytorch_model.bin']
        channels = 96
    config = read(BASE / 'transformer/config.json')
    config['in_channels'] = channels
    with init_empty_weights():
        model = Transformer.from_config(config)
    expected, found = set(model.state_dict()), set()
    for path in paths:
        # PyTorch 2.1 requires an actual str filename for mmap (Path is rejected).
        weights = torch.load(str(path), map_location='cpu', weights_only=True, mmap=True)
        assert not found.intersection(weights), 'Duplicate checkpoint keys'
        found.update(weights)
        converted = {k: v.to(torch.float16) if v.is_floating_point() else v for k, v in weights.items()}
        incompatible = model.load_state_dict(converted, strict=False, assign=True)
        assert not incompatible.unexpected_keys, incompatible.unexpected_keys
        del weights, converted
        gc.collect()
    assert expected == found, str((expected - found, found - expected))
    assert not any(p.is_meta for p in model.parameters())
    model.eval().requires_grad_(False)
    pipe = Pipeline.from_pretrained(str(BASE), transformer=model, torch_dtype=torch.float16,
                                   use_safetensors=True, local_files_only=True)
    if kind == 'forward':
        pipe.load_lora_weights(str(DOWNLOAD / 'checkpoints/ForwardRenderer'),
                               weight_name='pytorch_lora_weights.safetensors', local_files_only=True)
    pipe.vae.enable_slicing()
    if offload == 'sequential':
        pipe.enable_sequential_cpu_offload(gpu_id=0)
    else:
        pipe.enable_model_cpu_offload(gpu_id=0)
    pipe.set_progress_bar_config(disable=True)
    atomic(JOB / (kind + '_load.json'), dict(loaded=now(), offload=offload, keys=len(found),
           transformer_in_channels=channels, torch_dtype='float16', source_weights_unchanged=True))
    return pipe


def inverse(rows, offload):
    import torch
    from IMAA import IMAA, build_attn_mask
    pipe = build_pipe('inverse', offload)
    imaa = IMAA(dino_model=None, processor=None, num_maps=5, map_embedding_dim=256, common_dim=128).cuda().eval()
    imaa.load_state_dict(torch.load(DOWNLOAD / 'checkpoints/InverseRenderer-512/imaa.pth',
                                   map_location='cpu', weights_only=True)['model_state_dict'], strict=True)
    embeddings = {}
    with torch.inference_mode():
        for aov in AOVS:
            pe, _, pp, _ = pipe.encode_prompt(prompt=PROMPTS[aov], prompt_2=None, prompt_3=None,
                                             do_classifier_free_guidance=False, device=torch.device('cuda'))
            assert torch.isfinite(pe).all() and torch.isfinite(pp).all()
            embeddings[aov] = (pe.cpu(), pp.cpu())
    pipe.maybe_free_model_hooks()
    for row in rows:
        folder = JOB / 'images' / row['id']
        feats = torch.load(folder / 'dino.pt', map_location='cuda', weights_only=True)
        x = tensor01(folder / 'input512.png').cuda().half() * 2 - 1
        for i, aov in enumerate(AOVS):
            dest = folder / (aov + '.npy')
            if dest.exists():
                checked_array(np.load(dest), (SIZE, SIZE, 3), allow_constant=True)
                continue
            pe, pp = [v.cuda() for v in embeddings[aov]]
            with torch.inference_mode():
                gating = imaa(patch_tokens=feats, output_size=(SIZE // 16, SIZE // 16),
                              map_ids=torch.tensor([i], device='cuda'))
                mask = build_attn_mask(gating, pe.shape[1], (SIZE // 16)**2, 0.7).half()
                result = pipe(image=x, height=SIZE, width=SIZE, prompt_embeds=pe, pooled_prompt_embeds=pp,
                              guidance_scale=0, image_guidance_scale=0, num_inference_steps=20,
                              strength=1.0, output_type='np', aov=[aov], map_aware_mask=mask,
                              generator=torch.Generator(device='cuda').manual_seed(SEED + i))
            arr = checked_array(result.images[0], (SIZE, SIZE, 3), allow_constant=True)
            np.save(dest, arr)
            Image.fromarray(np.rint(arr * 255).astype('uint8')).save(folder / (aov + '.png'))
            print('INVERSE', row['id'], aov, flush=True)
        atomic(folder / 'inverse_done.json', dict(finished=now(), steps=20, seed=SEED))


def render_one(pipe, maps, seed):
    import torch
    out = {}
    for i, (weather, prompt) in enumerate(WEATHER.items()):
        with torch.inference_mode():
            result = pipe(**maps, irradiance=None, prompt=[prompt], height=SIZE, width=SIZE,
                          guidance_scale=6.0, image_guidance_scale=1.5, num_inference_steps=20,
                          strength=1.0, output_type='np', required_aovs=AOVS,
                          generator=torch.Generator(device='cuda').manual_seed(seed + i))
        out[weather] = checked_array(result.images[0], (SIZE, SIZE, 3))
    return out


def forward(rows, offload, partition):
    import torch
    pipe = build_pipe('forward', offload)
    if partition == 'pilot' and not (JOB / 'official_forward.json').exists():
        folder = UPSTREAM / 'assets/examples/intrinsic_maps'
        maps = {k: tensor01(folder / ('image_11_' + k + '.png')).cuda().half() * 2 - 1 for k in AOVS[:-1]}
        # Official intrinsic-map example bypasses inverse decomposition for diagnosis.
        maps = {k: torch.nn.functional.interpolate(v, (SIZE, SIZE), mode='bilinear', align_corners=False)
                for k, v in maps.items()}
        for w, arr in render_one(pipe, maps, SEED).items():
            Image.fromarray(np.rint(arr * 255).astype('uint8')).save(JOB / ('official_forward_' + w + '.png'))
        atomic(JOB / 'official_forward.json', dict(finished=now(), steps=20))
    for row in rows:
        folder = JOB / 'images' / row['id']
        if (folder / 'forward_done.json').exists():
            continue
        maps = {k: torch.from_numpy(np.load(folder / (k + '.npy'))).permute(2, 0, 1).unsqueeze(0).cuda().half() * 2 - 1
                for k in AOVS[:-1]}
        outputs = render_one(pipe, maps, SEED)
        w, h = row['original_size']
        rw, rh = row['resized_size']
        left, top = row['padding']
        records = []
        for weather, arr in outputs.items():
            image = Image.fromarray(np.rint(arr * 255).astype('uint8'))
            image.save(folder / (weather + '_512.png'))
            image = image.crop((left, top, left + rw, top + rh)).resize((w, h), Image.Resampling.BILINEAR)
            dest = folder / (weather + '.jpg')
            image.save(dest, quality=95)
            records.append(dict(weather=weather, file=str(dest), sha256=digest(dest),
                                inherited_gt='not_verified', prompt=WEATHER[weather]))
        atomic(folder / 'forward_done.json', dict(records=records, finished=now(), steps=20,
               seed=SEED, guidance=6.0, image_guidance=1.5, irradiance='None, as upstream forward demo'))
        print('FORWARD', row['id'], flush=True)


def check(rows, partition):
    metrics = []
    review = JOB / 'review'
    review.mkdir(exist_ok=True)
    for row in rows:
        folder = JOB / 'images' / row['id']
        assert (folder / 'inverse_done.json').exists() and (folder / 'forward_done.json').exists()
        for weather in WEATHER:
            arr = checked_array(image01(folder / (weather + '.jpg')),
                                (row['original_size'][1], row['original_size'][0], 3))
            metrics.append(dict(id=row['id'], weather=weather, pixel_std=float(arr.std()),
                                mae_to_source=float(np.abs(arr - image01(row['image'])).mean()),
                                label_validity='unverified'))
        if partition == 'pilot' or int(row['id'].replace('scene', '')) % 32 == 0:
            sheet = Image.new('RGB', (1640, 1236), 'white')
            for ci, name in enumerate(('source', 'roundtrip', 'rain', 'fog')):
                path = row['image'] if name == 'source' else folder / (name + '.jpg')
                thumb = Image.open(path).convert('RGB').resize((820, 295))
                x, y = (ci % 2) * 820, (ci // 2) * 618
                sheet.paste(thumb, (x, y + 24))
                overlay = thumb.copy()
                draw = ImageDraw.Draw(overlay)
                if row['label']:
                    for line in Path(row['label']).read_text().splitlines():
                        v = list(map(float, line.split()))
                        pts = [(a * 820 / row['original_size'][0], b * 295 / row['original_size'][1])
                               for a, b in zip(v[::2], v[1::2]) if a >= 0 and b >= 0]
                        if len(pts) > 1:
                            draw.line(pts, fill='#00ff40', width=2)
                sheet.paste(overlay, (x, y + 321))
                ImageDraw.Draw(sheet).text((x + 8, y + 5), row['id'] + ' ' + name + ' / GT UNVERIFIED', fill='black')
            sheet.save(review / (row['id'] + '.jpg'), quality=90)
    atomic(JOB / ('technical_check_' + partition + '.json'),
           dict(finished=now(), technical_pass=True, images=len(metrics), measurements=metrics,
                label_validity_pass=False, weather_semantic_pass=False,
                meaning='Finite, nonblank, correctly restored images only. Weather and lane annotations require visual/independent evaluation.'))


def imports():
    import torch, torchvision, diffusers, transformers, accelerate, cv2, h5py
    import inverse_renderer_pipeline, forward_renderer_pipeline, IMAA
    atomic(JOB / 'environment.json', {m.__name__: m.__version__ for m in
           (torch, torchvision, diffusers, transformers, accelerate, cv2, h5py)})
    print('IMPORTS_OK', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['imports', 'prepare', 'features', 'inverse', 'forward', 'check'])
    p.add_argument('--partition', choices=['pilot', 'remaining'], default='pilot')
    p.add_argument('--offload', choices=['model', 'sequential'], default='model')
    args = p.parse_args()
    if args.stage == 'imports':
        imports()
    elif args.stage == 'prepare':
        prepare()
    else:
        rows = sample_rows(args.partition)
        if args.stage == 'features':
            features(rows)
        elif args.stage == 'inverse':
            inverse(rows, args.offload)
        elif args.stage == 'forward':
            forward(rows, args.offload, args.partition)
        else:
            check(rows, args.partition)

