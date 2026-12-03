"""Explicit no-checkpoint native initialization for the Tencent model comparisons."""
import json
from .contract import MODEL_REVISIONS, canonical_sha, file_sha
from .checkpoint import safe_relative, validate_tensor_manifest

SEED_OFFSETS={'openwam':11,'motus':3,'vpp2':24}


def constructor_seed(model, seed):
    return seed+SEED_OFFSETS[model]


def reference(root, model, seed):
    if model not in SEED_OFFSETS:
        raise ValueError('No-checkpoint native constructor is not implemented for this model')
    manifest=json.loads((root/'benchmark_checkpoint.json').read_text())
    if (manifest['model']!=model or manifest['git_commit']!=MODEL_REVISIONS[model]
            or manifest['initialization']!='native_random' or manifest['seed']!=seed):
        raise ValueError('Native random architecture/seed reference mismatch')
    # Check the copied small constructor/tokenizer/normalization assets only.
    # The historical manifest is a layout reference, not a claim weights were loaded.
    for component in manifest['components']:
        for entry in component['files']:
            if entry['path'].endswith(('.safetensors','.pt','.pth','.bin')):
                continue
            path=safe_relative(root,entry['path'])
            if path.stat().st_size!=entry['size'] or file_sha(path)!=entry['sha256']:
                raise ValueError('Changed native random constructor asset: '+entry['path'])
    descriptor=dict(kind='native_random_each_run_no_checkpoint',model=model,
        git_commit=MODEL_REVISIONS[model],seed=seed,native_constructor_seed=constructor_seed(model,seed),
        native_config_sha256=file_sha(root/'native_config.yaml'),
        tensor_manifest_sha256=canonical_sha(manifest['tensor_manifest']))
    return manifest,canonical_sha(descriptor)


def make_model(model_name, root, manifest, mode, *, batch_size=None):
    if model_name=='motus':
        return make_motus(root,manifest,mode,batch_size=batch_size)
    if model_name=='vpp2':
        return make_vpp2(root,manifest,mode)
    if model_name!='openwam' or mode!='train':
        raise ValueError('Explicit random OpenWAM training only')
    import torch
    from omegaconf import OmegaConf,open_dict
    from openwam.train.utils.ckpt_model_loader import build_architecture_from_ckpt_dir
    cfg=OmegaConf.load(root/'native_config.yaml')
    with open_dict(cfg):
        cfg.training.initialize_model_on_cpu=True
        cfg.model.video_backbone.device='cpu'
    torch.manual_seed(int(manifest['seed'])+11)
    _,model,_=build_architecture_from_ckpt_dir(str(root/'native'),weights_required=False,override_cfg=cfg)
    model.set_dtype_device(torch.bfloat16,torch.device('cpu'))
    model.freeze_modules(list(cfg.model.freeze))
    model.init_training_schedulers(1000)
    model.set_training_runtime(
        use_gradient_checkpointing=bool(cfg.training.use_gradient_checkpointing),
        use_gradient_checkpointing_offload=bool(cfg.training.use_gradient_checkpointing_offload),
        max_timestep_boundary=float(cfg.training.max_timestep_boundary),
        min_timestep_boundary=float(cfg.training.min_timestep_boundary))
    counts=validate_tensor_manifest(model,manifest['tensor_manifest'])
    if any(t.is_meta for t in model.state_dict().values()):
        raise ValueError('Native random constructor left meta tensors')
    return model,cfg,counts


def make_motus(root, manifest, mode, *, batch_size):
    """Reuse native from-config backbones and native VAE, without a disk checkpoint."""
    if mode!='train':
        raise ValueError('Random Motus entry currently covers training only')
    import torch
    from omegaconf import OmegaConf
    from models.motus import Motus,MotusConfig
    import wan.modules.vae2_2 as vae
    from .checkpoint import validate_external_module
    cfg=OmegaConf.load(root/'native_config.yaml')
    kwargs=dict(manifest['reconstruction']['motus_config'])
    kwargs.update(device='cpu',load_pretrained_backbones=False,batch_size=int(batch_size))
    for key in ['wan_config_path','vae_path','vlm_checkpoint_path']:
        kwargs[key]=str(safe_relative(root,kwargs[key]))
    kwargs['wan_checkpoint_path']=kwargs['wan_config_path']
    original=vae._video_vae

    def random_vae(pretrained_path=None,z_dim=16,dim=160,device='cpu',**options):
        if str(device)!='cpu':
            raise ValueError('Construct the original frozen VAE on CPU before placement')
        settings=dict(dim=dim,z_dim=z_dim,dim_mult=[1,2,4,4],num_res_blocks=2,
                      attn_scales=[],temperal_downsample=[True,True,True],dropout=0.)
        settings.update(options)
        # Isolate the auxiliary seed, preserving the main native constructor RNG.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(manifest['seed'])+1)
            return vae.WanVAE_(**settings)

    vae._video_vae=random_vae
    try:
        torch.manual_seed(constructor_seed('motus',int(manifest['seed'])))
        model=Motus(MotusConfig(**kwargs))
    finally:
        vae._video_vae=original
    model.video_model.vae.model.eval().requires_grad_(False)
    counts=validate_tensor_manifest(model,manifest['tensor_manifest'])
    external=validate_external_module(model.video_model.vae.model,manifest,'vae','train')
    counts['parameters']+=external['parameters']
    counts['external_frozen_parameters']=external['parameters']
    return model,cfg,counts




def make_vpp2(root, manifest, mode):
    """Keep native assembly/strict loading, supplying native random auxiliaries in RAM."""
    if mode!='train':
        raise ValueError('Random VPP2 entry currently covers training only')
    import torch
    from pathlib import Path
    from omegaconf import OmegaConf,open_dict
    from hydra.utils import instantiate
    from .initialize_checkpoint import default_dtype
    import vpp2.models.wan21_14b.helpers.loader as loader
    cfg=OmegaConf.load(root/'native_config.yaml')
    with open_dict(cfg):
        for key,value in manifest['reconstruction']['vpp2_asset_paths'].items():
            OmegaConf.update(cfg.model,key,str(safe_relative(root,value)),force_add=True)
        cfg.model.skip_dit_load_from_pretrain=True
        cfg.model.load_text_encoder=False  # Existing training path uses its unchanged text inputs.
    original={key:getattr(loader,key) for key in ['WanVideoVAE','WanImageEncoderCLIP','load_state_dict']}
    states={}

    def auxiliary(name,filename,dtype,offset,*args,**kwargs):
        with torch.random.fork_rng(devices=[]),default_dtype(dtype):
            torch.manual_seed(int(manifest['seed'])+offset)
            module=original[name](*args,**kwargs).to(dtype=dtype)
        states[filename]=module.state_dict()
        return module

    def state(path,*,torch_dtype,device):
        name=Path(path).name
        if name not in states or str(device)!='cpu':
            raise ValueError('Unexpected weight request in native random VPP2 constructor: '+str(path))
        return states[name]

    loader.WanVideoVAE=lambda *a,**kw:auxiliary('WanVideoVAE','Wan2.1_VAE.pth',torch.float32,21,*a,**kw)
    loader.WanImageEncoderCLIP=lambda *a,**kw:auxiliary('WanImageEncoderCLIP',
        'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth',torch.float16,22,*a,**kw)
    loader.load_state_dict=state
    try:
        torch.manual_seed(constructor_seed('vpp2',int(manifest['seed'])))
        model=instantiate(cfg.model,device='cpu',model_dtype=torch.bfloat16)
    finally:
        for key,value in original.items():setattr(loader,key,value)
    model.eval().requires_grad_(False)
    model.set_train_mode('joint')
    model.dit.train().requires_grad_(True)
    if model.proprio_encoder is not None:model.proprio_encoder.train().requires_grad_(True)
    return model,cfg,validate_tensor_manifest(model,manifest['tensor_manifest']['train'])
