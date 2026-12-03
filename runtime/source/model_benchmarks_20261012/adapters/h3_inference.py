"""Native H3 ten-evaluation denoising; full BF16 replica per GPU, no ZeRO.

Reuse the pinned Diffusers denoiser, latent preparation and schedulers. Text
embeddings come from the same real-caption offline cache as training; VAE/text
encoding and media decoding are excluded and explicitly identified in metadata.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import socket
import time
from types import SimpleNamespace
from .contract import canonical_sha, file_sha
from .h3_profile import H3Dataset, collate, PARAMETERS, REVISION, save
from .instrumentation import Phase, make_loader, move_to_device
from .legacy import profile_io


def native_request(model, item, seed, device):
    import torch
    from diffusers import MiniMaxH3Scheduler
    from diffusers.modular_pipelines.minimax_h3.packing import build_packed_sequence, build_row_timesteps
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLatentsStep
    from diffusers.modular_pipelines.minimax_h3.denoise import _predict_velocity, MiniMaxH3LoopSchedulerStep
    layout = build_packed_sequence(torch.ones(item['prompt'].shape[-2], dtype=torch.long),
        item['latent_frames'], item['height']//16, item['width']//16, item['audio_frames'], (1,2,2))
    components = SimpleNamespace(transformer=model, patch_size=(1,2,2), vae_latent_channels=24,
        audio_latent_channels=32, scheduler=MiniMaxH3Scheduler(shift=12.0), audio_scheduler=MiniMaxH3Scheduler(shift=3.0))
    generator = torch.Generator(device=device).manual_seed(seed)
    video, audio = MiniMaxH3PrepareLatentsStep.prepare_latents(components, item['latent_frames'],
        item['height']//16, item['width']//16, item['audio_frames'], device, generator)
    # H3's argument includes the terminal sigma=0, which has no model call.
    # Eleven grid points therefore give the agreed ten real denoiser forwards.
    components.scheduler.set_timesteps(11, device=device)
    components.audio_scheduler.set_timesteps(11, device=device)
    ts, ats = components.scheduler.timesteps, components.audio_scheduler.timesteps
    assert len(ts) == len(ats) == 10
    state = SimpleNamespace(latents=video, audio_latents=audio,
        prompt_embeds=item['prompt'][None].to(device, torch.bfloat16),
        row_timestep_plan=[tuple(x.to(device) for x in build_row_timesteps(layout,float(t),float(a),max(float(t),0.999),1.0))
                           for t,a in zip(ts,ats)], attention_kwargs=None, audio_timesteps=ats,
        num_condition_video_rows=0, num_condition_audio_rows=0,
        **{k:getattr(layout,k).to(device) for k in ('position_ids','token_tags','video_indices','audio_indices','text_indices')})
    scheduler_step = MiniMaxH3LoopSchedulerStep()
    for i,t in enumerate(ts):
        state.noise_pred, state.audio_noise_pred = _predict_velocity(model,state,i)
        _,state = scheduler_step(components,state,i,t)
    return state.latents, state.audio_latents


def validate_h3_inference(output, meta):
    from .contract import validate_workers
    if (meta.get('h3_contract') != 'native_random_h3_cached_prompt_inference_v1'
        or meta['world_size'] != 8 or meta['batch_size_per_replica'] != 1
        or meta['parameter_count'] != PARAMETERS or meta['denoiser_evaluations_per_request'] != 10
        or meta['parallel_mode'] != 'native_inference' or meta['warmup_capture'] is not False):
        raise ValueError('H3 inference contract differs')
    uuids=[]
    for rank in range(8):
        result=json.loads((Path(output)/f'h3_inference_r{rank}.json').read_text())
        if (result['status'] != 'PASS' or result['rank'] != rank or result['requests'] != 40
            or result['extra_MFU_requests'] != 3 or result['full_model_GPU_parameters'] != PARAMETERS
            or result['initialization_identity'] != meta['initialization_identity']):
            raise ValueError('Incomplete native H3 inference evidence')
        records=[json.loads(line) for line in (Path(output)/f'requests_r{rank}.jsonl').read_text().splitlines()]
        if [r['step'] for r in records] != list(range(40)) or any(
            not r['action_finite'] or len(r['source_evidence']) != 1 or r['denoiser_evaluations'] != 10 for r in records):
            raise ValueError('Incomplete/nonfinite H3 inference requests')
        uuids.append(json.loads((Path(output)/f'device_r{rank}.json').read_text())['gpu_uuid'])
    if len(set(uuids)) != 8: raise ValueError('Repeated inference GPU')
    return dict(native_workload_validated=True,model='minimax_h3',physical_gpus=8,rank_requests=160,
                full_replica=True,zero=False,denoiser_evaluations_per_request=10,extra_MFU_requests=3)


def execute(args):
    import torch
    import torch.distributed as dist
    from diffusers import MiniMaxH3Transformer3DModel
    from .minimal_capture import MinimalCapture
    from .operator_flops import OperatorWork,model_spec,operator_work
    from .checkpoint import cpu_batch_digest
    from profiler_metrics_20261012.runtime import MetricsRun
    from profiler_metrics_20261012.peaks import peak_for_scope
    start=time.monotonic();rank=int(os.environ['LOCAL_RANK']);device=torch.device('musa',rank)
    if int(os.environ['WORLD_SIZE']) != 8: raise ValueError('Inference uses independent local replicas')
    torch.cuda.set_device(device);dist.init_process_group('gloo');torch.manual_seed(args.seed)
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/f'main_r{rank}.jsonl').exists(): raise FileExistsError('Use a fresh inference output')
    os.environ['NEW_MODEL_COLLECTOR']='minimal'
    config_path=args.model/'transformer/config.json';config=json.loads(config_path.read_text())
    identity=canonical_sha(dict(config_sha256=file_sha(config_path),seed=args.seed,mode='random'))
    previous=torch.get_default_dtype();torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(device): model=MiniMaxH3Transformer3DModel.from_config(config)
    finally: torch.set_default_dtype(previous)
    model.eval().requires_grad_(False)
    count=sum(p.numel() for p in model.parameters())
    assert count==PARAMETERS and all(p.device==device and p.dtype==torch.bfloat16 for p in model.parameters())
    dataset=H3Dataset(args.cache);sampling_rank=args.node_rank*8+rank
    records=[dict(epoch=s//len(dataset),augmentation_seed=args.seed+s,noise_seed=args.seed+10000+s,
        samples=[dict(native_index=(s+sampling_rank)%len(dataset),sample_id=f'clip{(s+sampling_rank)%len(dataset)}')]) for s in range(40)]
    io=profile_io();events=[]
    loader=make_loader(dataset,collate,records,SimpleNamespace(workers=4,seed=args.seed),args.output,rank,True,defer_capture=True)
    io.register_events(args.output,rank,events)
    iterator=io.profile_iterator(loader);collector=MinimalCapture(args.output,rank)
    props=torch.cuda.get_device_properties(device)
    save(args.output/f'device_r{rank}.json',dict(rank=rank,sampling_rank=sampling_rank,gpu_uuid=str(props.uuid),gpu_name=props.name))
    samples=[];sampled={};expected={};completions=[]
    torch.cuda.synchronize();dist.barrier();warm_start=time.monotonic()
    for step in range(40):
        if step==20:
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            metrics=MetricsRun(args.output,rank,rank,[device],node_rank=args.node_rank,local_world_size=8,enabled=True,torch_module=torch)
            if metrics.registration['errors']: raise ValueError('H3 inference NVML registration failed')
            dist.barrier();collector.start();loader.dataset.buffer.capture_gate.value=True
            boundary=torch.cuda.Event(enable_timing=True);boundary.record();completions.append(boundary)
            measured_start=time.monotonic()
        def phase(name): return Phase(events,rank,step,name,False,record=step>=20)
        with phase('cpu_step'):
            with phase('cpu_input'):
                with phase('cpu_batch_next'): packet=next(iterator)
                if 20<=step<23: sampled[step]=packet.data
                item=move_to_device(packet.data,device)
            with torch.inference_mode(),phase('cpu_forward'):
                video,audio=native_request(model,item,records[step]['noise_seed'],device)
                torch.cuda.synchronize()
            with phase('cpu_output'):
                finite=bool(torch.isfinite(video).all() and torch.isfinite(audio).all())
                checksum=[float(video.float().mean()),float(audio.float().mean())]
                if not finite: raise FloatingPointError('Nonfinite native H3 inference output')
            samples.append(dict(rank=rank,sampling_rank=sampling_rank,step=step,epoch=records[step]['epoch'],
                sample_ids=packet.sample_ids,source_evidence=packet.source_evidence,action_finite=finite,
                action_shape=list(video.shape),output_kind='video/audio latent tensors, not robot actions',denoiser_evaluations=10))
            if 20<=step<23: expected[step]=checksum
            if step>=20:
                completion=torch.cuda.Event(enable_timing=True);completion.record();completions.append(completion)
        if step==1:
            save(args.output/f'full_replica_ready_r{rank}.json',dict(two_real_requests_passed=True,parameter_count=count,peak_allocated_bytes=torch.cuda.max_memory_allocated()))
        if rank==0 and (step+1)%5==0: print(f'H3_INFERENCE requests={step+1}/40',flush=True)
    torch.cuda.synchronize();measured_end=time.monotonic();peak=torch.cuda.max_memory_allocated();dist.barrier()
    stop=time.monotonic();collector.stop();loader.dataset.buffer.capture_gate.value=False;metrics.finish(success=True)
    stop_seconds=time.monotonic()-stop
    for sample in samples: io.write_jsonl(args.output/f'requests_r{rank}.jsonl',sample)
    save(args.output/f'inputs_r{rank}.json',dict(rank=rank,steps=samples))
    work=[];mfu_start=time.monotonic();spec=model_spec('minimax_h3',REVISION,training=False)
    for step,cpu_item in sampled.items():
        item=move_to_device(cpu_item,device);counter=OperatorWork('minimax_h3',False)
        with torch.inference_mode(),counter.phase('forward'):
            video,audio=native_request(model,item,records[step]['noise_seed'],device)
        checksum=[float(video.float().mean()),float(audio.float().mean())]
        if any(abs(a-b)>2e-3*max(1,abs(b)) for a,b in zip(checksum,expected[step])): raise ValueError('MFU replay output changed')
        evidence=counter.evidence();work.append(dict(step=step,evidence=evidence,flops=operator_work(spec,evidence)['required_model_flops']))
    torch.cuda.synchronize();mfu_end=time.monotonic()
    costs=dict(startup=warm_start-start,warmup=measured_start-warm_start,measured=measured_end-measured_start,mfu_extra=mfu_end-mfu_start,capture_stop=stop_seconds)
    reference=peak_for_scope(SimpleNamespace(gpu_uuid=str(props.uuid),node_id=f'node{args.node_rank}'),props.name,'bf16')
    save(args.output/f'sampled_mfu_work_r{rank}.json',dict(model_spec=spec,work=work))
    save(args.output/f'timing_mfu_r{rank}.json',dict(rank=rank,gpu_uuid=str(props.uuid),sample_steps=list(sampled),sample_flops=[w['flops'] for w in work],
        step_gpu_ms=[a.elapsed_time(b) for a,b in zip(completions,completions[1:])],window_gpu_ms=completions[0].elapsed_time(completions[-1]),
        timed_updates=40,extra_mfu_updates=3,peak_flops_per_second=reference.flops_per_second,peak_reference=asdict(reference),stage_seconds=costs))
    save(args.output/f'h3_inference_r{rank}.json',dict(status='PASS',rank=rank,requests=40,extra_MFU_requests=3,
        full_model_GPU_parameters=count,initialization_identity=identity,peak_allocated_bytes=peak,stage_seconds=costs))
    if rank==0:
        cache_id=canonical_sha({p.name:file_sha(p) for p in dataset.files})
        plan_id=canonical_sha(dict(seed=args.seed,nodes=args.nodes,total=40,cache=cache_id))
        save(args.output/'run.json',dict(model='MiniMax-H3 / native t2va / random',model_key='minimax_h3',h3_contract='native_random_h3_cached_prompt_inference_v1',
            node_count=args.nodes,node_rank=args.node_rank,world_size=8,sampling_world_size=args.nodes*8,host=socket.gethostname(),
            batch_size_per_rank=1,batch_size_per_replica=1,num_workers_per_rank=4,parameter_count=count,trainable_parameter_count=0,
            warmup_steps=20,steps=40,warmup_requests=20,measure_requests=20,total_requests=40,gpu_name=props.name,
            seed=args.seed,git_commit=REVISION,config_sha256=file_sha(config_path),initialization_identity=identity,
            checkpoint='random initialization, no saved checkpoint',checkpoint_manifest_sha256=identity,replay_plan_sha256=plan_id,workload_sha256=plan_id,
            model_config_sha256=file_sha(config_path),data_cache_identity=cache_id,random_weights=True,checkpoint_saved=False,
            parallel_mode='native_inference',optimizer='none',input_mode='training_dataset',request_mode='closed_loop_independent_replicas_no_queue',
            data_pipeline_contract='H3_offline_random_VAE_Qwen3VL_cache_worker_read',data_work_scope='cached_real_caption_to_video_audio_latents_no_text_encoder_or_VAE_decode',
            denoiser_evaluations_per_request=10,scheduler_sigma_grid_points=11,inference_precision='BF16',mfu_reference_precision='bf16',
            mfu_sample_count=3,mfu_sample_steps=[20,21,22],profile=True,capture_after_warmup=True,warmup_capture=False,
            normal_window_FLOPs_hooks=False,pytorch=torch.__version__,cuda=torch.version.cuda,visible_gpus=os.environ.get('CUDA_VISIBLE_DEVICES')))
    dist.barrier();dist.destroy_process_group();print(f'H3_INFERENCE_COMPLETE rank={rank}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--model',type=Path,required=True);parser.add_argument('--cache',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--nodes',type=int,choices=(1,2),default=1)
    parser.add_argument('--node-rank',type=int,choices=(0,1),default=0);parser.add_argument('--seed',type=int,default=20261017)
    args=parser.parse_args();profile_io().buffered_main(execute)(args)
