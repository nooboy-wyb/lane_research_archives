"""Isolate VAE reconstruction and genuinely low-noise rain editing."""
import gc
import importlib.util
import json
from pathlib import Path
import sys
import time

JOB=Path('/root/autodl-tmp/IntrinsicWeather_download_20261116/autopilot_20261117')
PREV=JOB/'rain_strength_v2_20261118'
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(PREV))
sys.path.insert(0,str(JOB))

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    sys.modules[name]=obj
    spec.loader.exec_module(obj)
    return obj

def main():
    import numpy as np
    import torch
    from PIL import Image
    util=module('low_strength_utility',PREV/'rain_pilot.py')
    util.ROOT=ROOT
    util.SOURCE_IDS=('scene0000','scene0004','scene0007')
    gen=module('low_strength_generate',JOB/'generate.py')
    gen.JOB=ROOT
    module('forward_renderer_pipeline',PREV/'forward_renderer_strength.py')
    state=util.state
    state('LOADING')
    pipe=gen.build_pipe('forward','model')
    records=[]
    rows=json.loads((JOB/'sources.json').read_text())['samples']
    for ident in util.SOURCE_IDS:
        row=next(r for r in rows if r['id']==ident)
        src=JOB/'images'/ident
        assert util.sha(row['image'])==row['image_sha256']
        rgb=gen.tensor01(src/'input512.png').cuda()*2-1
        maps={k:torch.from_numpy(np.load(src/(k+'.npy'))).permute(2,0,1).unsqueeze(0).cuda().half()*2-1
              for k in gen.AOVS[:-1]}
        for variant,strength in (('vae_roundtrip',None),('strength_0p1',.1),('strength_0p2',.2)):
            started=time.time()
            trace=[]
            def callback(current,step,timestep,tensors):
                trace.append(dict(step=step,timestep=float(timestep)))
                state('RENDERING',source=ident,variant=variant,step=step+1)
                return tensors
            with torch.inference_mode():
                if strength is None:
                    latent=pipe.vae.encode(rgb.half()).latent_dist.mode()
                    decoded=pipe.vae.decode(latent,return_dict=False)[0]
                    array=pipe.image_processor.postprocess(decoded,output_type='np',do_gamma_correction=False,
                                                            do_denormalize=[True])[0]
                    detail=dict(initialization='vae_only_no_diffusion',effective_steps=0)
                    pipe.maybe_free_model_hooks()
                else:
                    result=pipe(**maps,irradiance=None,prompt=['A rainy day.'],height=512,width=512,
                        guidance_scale=6.0,image_guidance_scale=1.5,num_inference_steps=20,
                        strength=strength,source_rgb=rgb,output_type='np',required_aovs=gen.AOVS,
                        generator=torch.Generator(device='cuda').manual_seed(65029),
                        callback_on_step_end=callback,callback_on_step_end_tensor_inputs=['latents'])
                    array=result.images[0]
                    detail=dict(pipe.strength_trace)
                    assert len(trace)==int(20*strength)==detail['effective_steps']
            array=gen.checked_array(array,(512,512,3))
            folder=ROOT/'images'/ident/variant
            folder.mkdir(parents=True,exist_ok=True)
            im=Image.fromarray(np.rint(array*255).astype('uint8'))
            im.save(folder/'rain_512.png')
            left,top=row['padding']; width,height=row['resized_size']
            im=im.crop((left,top,left+width,top+height)).resize(tuple(row['original_size']),Image.Resampling.BILINEAR)
            im.save(folder/'rain.jpg',quality=95)
            record=dict(source_id=ident,variant=variant,strength=strength,source=row['image'],
                roundtrip=str(src/'roundtrip.jpg'),label=row['label'],image=str(folder/'rain.jpg'),
                image_sha256=util.sha(folder/'rain.jpg'),seconds=time.time()-started,
                trace=trace,strength_trace=detail,supervision_status='unverified')
            records.append(record)
            util.save(folder/'record.json',record)
            util.save(ROOT/'records.json',records)
        del maps,rgb
    util.review_sheets(records,'low_strength')
    del pipe
    gc.collect();torch.cuda.empty_cache()
    state('EVALUATING',images=len(records))
    util.evaluate(records,'low_strength')
    state('COMPLETED',images=len(records),manual_review='pending')

if __name__=='__main__':
    try: main()
    except Exception as exc:
        (ROOT/'status.json').write_text(json.dumps(dict(stage='FAILED',error=repr(exc))))
        raise
