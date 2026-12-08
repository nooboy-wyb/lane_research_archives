"""Rain-only source-paired strength experiment; no detector training."""
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
JOB = ROOT.parent
sys.path.insert(0, str(ROOT))
from strength_support import validate_strength, schedule_start

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')

def state(stage, **kw):
    obj = dict(stage=stage, pid=__import__('os').getpid(), timestamp=time.time(),
               detector_training_started=False, training_approved=False, **kw)
    save(ROOT/'status.json', obj)
    print(json.dumps(obj), flush=True)

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def checks():
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler
    assert [schedule_start(s,20) for s in (0,.35,.65,1)] == [(20,0),(13,7),(7,13),(0,20)]
    for value in (-.1, 1.01, float('nan'), float('inf'), '0.5', True, .001):
        try: validate_strength(value,20)
        except ValueError: pass
        else: raise AssertionError('Invalid strength accepted: '+str(value))
    scheduler=FlowMatchEulerDiscreteScheduler(shift=3.0)
    scheduler.set_timesteps(20)
    scheduler.set_begin_index(13)
    x=torch.full((1,16,2,2),.25)
    noise=torch.ones_like(x)
    got=scheduler.scale_noise(x,scheduler.timesteps[13:14],noise)
    sigma=scheduler.sigmas[13]
    assert torch.equal(got, sigma*noise+(1-sigma)*x)
    out=scheduler.step(torch.zeros_like(x),scheduler.timesteps[13],got).prev_sample
    assert torch.equal(out,got) and scheduler.step_index==14
    result=dict(schedule_selection='passed', invalid_values='passed', flow_noise_formula='passed',
                scheduler_begin_index='passed')
    save(ROOT/'unit_checks.json',result)

def main():
    import numpy as np
    import torch
    from PIL import Image
    checks()
    sys.path.insert(0,str(JOB))
    gen=module('strength_generate',JOB/'generate.py')
    gen.JOB=ROOT
    module('forward_renderer_pipeline',ROOT/'forward_renderer_strength.py')
    utility=module('strength_review_utility',ROOT/'rain_pilot.py')
    ids=('scene0000','scene0004','scene0007')
    utility.SOURCE_IDS=ids
    rows=json.loads((JOB/'sources.json').read_text())['samples']
    rows=[next(r for r in rows if r['id']==i) for i in ids]
    protocol=dict(source_ids=ids, strengths=[0,.35,.65,1], num_inference_steps=20,
        guidance_scale=6.0,image_guidance_scale=1.5,seed=65029,prompt='A rainy day.',
        source_latent='VAE mode * scaling_factor; matches author decode without shift',
        author_weights_changed=False,scope='rain_image_diagnostics_only',
        hashes={p:sha(ROOT/p) for p in ('forward_renderer_strength.py','strength_support.py',
                                      'rain_strength_pilot.py')})
    save(ROOT/'protocol.json',protocol)
    state('LOADING')
    pipe=gen.build_pipe('forward','model')
    records=[]
    validations=[]
    for row in rows:
        assert sha(row['image'])==row['image_sha256']
        src=JOB/'images'/row['id']
        maps={k:torch.from_numpy(np.load(src/(k+'.npy'))).permute(2,0,1).unsqueeze(0).cuda().half()*2-1
              for k in gen.AOVS[:-1]}
        rgb_array=np.asarray(Image.open(src/'input512.png').convert('RGB'),dtype=np.float32)/255
        rgb=torch.from_numpy(rgb_array).permute(2,0,1).unsqueeze(0).cuda()*2-1
        def call(strength, tag):
            trace=[]
            def callback(current, step, timestep, tensors):
                trace.append(dict(step=step,timestep=float(timestep)))
                state('RENDERING',source=row['id'],variant=tag,step=step+1,
                      effective_steps=current.num_timesteps,completed=len(records))
                return tensors
            with torch.inference_mode():
                result=pipe(**maps,irradiance=None,prompt=['A rainy day.'],height=512,width=512,
                    guidance_scale=6.0,image_guidance_scale=1.5,num_inference_steps=20,
                    strength=strength,source_rgb=rgb,output_type='np',required_aovs=gen.AOVS,
                    generator=torch.Generator(device='cuda').manual_seed(65029),
                    callback_on_step_end=callback,callback_on_step_end_tensor_inputs=['latents'])
            array=gen.checked_array(result.images[0],(512,512,3))
            expected=schedule_start(strength,20)[1]
            assert len(trace)==expected==pipe.strength_trace['effective_steps']
            return array, trace, dict(pipe.strength_trace)
        for strength in (0,.35,.65,1):
            tag='strength_'+str(strength).replace('.','p')
            folder=ROOT/'images'/row['id']/tag
            folder.mkdir(parents=True,exist_ok=True)
            started=time.time()
            array,trace,detail=call(strength,tag)
            im=Image.fromarray(np.rint(array*255).astype('uint8'))
            im.save(folder/'rain_512.png')
            left,top=row['padding']; rw,rh=row['resized_size']
            im=im.crop((left,top,left+rw,top+rh)).resize(tuple(row['original_size']),Image.Resampling.BILINEAR)
            im.save(folder/'rain.jpg',quality=95)
            if strength==0:
                assert np.max(np.abs(array-rgb_array)) < 1e-6
            if strength==1:
                reference=np.asarray(Image.open(src/'rain.jpg').convert('RGB'),dtype=np.int16)
                actual=np.asarray(im,dtype=np.int16)
                # Stored baseline uses JPEG; compare decoded JPEGs consistently.
                generated=np.asarray(Image.open(folder/'rain.jpg'),dtype=np.int16)
                validations.append(dict(source_id=row['id'],test='strength1_existing_baseline',
                    identical_jpeg=sha(folder/'rain.jpg')==sha(src/'rain.jpg'),
                    jpeg_pixel_mae=float(np.abs(generated-reference).mean()),
                    jpeg_pixel_max_error=int(np.abs(generated-reference).max())))
            if strength==.65 and row['id']==ids[0]:
                repeated,repeat_trace,_=call(strength,tag+'_repeat')
                validations.append(dict(source_id=row['id'],test='same_seed_repeat',
                    exact_equal=bool(np.array_equal(array,repeated)),
                    max_error=float(np.abs(array-repeated).max())))
                assert np.array_equal(array,repeated)
            record=dict(source_id=row['id'],variant=tag,strength=strength,source=row['image'],
                roundtrip=str(src/'roundtrip.jpg'),label=row['label'],image=str(folder/'rain.jpg'),
                image_sha256=sha(folder/'rain.jpg'),png_sha256=sha(folder/'rain_512.png'),
                trace=trace,strength_trace=detail,seconds=round(time.time()-started,2),
                supervision_status='unverified',origin='new_generation' if strength else 'rgb_passthrough')
            save(folder/'record.json',record)
            records.append(record)
            save(ROOT/'records.json',records)
            save(ROOT/'validations.json',validations)
        assert len({r['png_sha256'] for r in records if r['source_id']==row['id']})==4
        del maps,rgb
    utility.review_sheets(records,'strength')
    del pipe
    gc.collect(); torch.cuda.empty_cache()
    state('EVALUATING',images=len(records))
    utility.evaluate(records,'strength')
    state('COMPLETED',images=len(records),manual_review='pending')

if __name__=='__main__':
    try: main()
    except Exception as exc:
        state('FAILED',error=repr(exc)); traceback.print_exc(); raise
