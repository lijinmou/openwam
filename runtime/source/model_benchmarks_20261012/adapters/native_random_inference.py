"""Original inference modules with weights initialized in RAM, never checkpointed."""
from .native_random import make_model as make_training_model
from .checkpoint import safe_relative,validate_tensor_manifest

def make_model(name,root,manifest,mode,*,batch_size=None):
    if mode!='inference':raise ValueError('Inference constructor called outside inference')
    import torch
    model,cfg,counts=make_training_model(name,root,manifest,'train',batch_size=batch_size)
    if name=='unsupported_model':model.set_compute_dtype(torch.float32)
    if name=='vpp2':
        from .initialize_checkpoint import default_dtype
        from vpp2.models.wan21_14b.wan_video_text_encoder import WanTextEncoder,init_weights
        from vpp2.models.wan21_14b.helpers.loader import HuggingfaceTokenizer
        with torch.random.fork_rng(devices=[]),default_dtype(torch.bfloat16):
            torch.manual_seed(int(manifest['seed'])+23)
            text=WanTextEncoder().to(dtype=torch.bfloat16).eval().requires_grad_(False)
            text.apply(init_weights)
        model.text_encoder=text
        path=manifest['reconstruction']['vpp2_asset_paths']['tokenizer_model_id']
        model.tokenizer=HuggingfaceTokenizer(name=str(safe_relative(root,path)),
            seq_len=int(cfg.model.get('tokenizer_max_len',512)),clean='whitespace')
        counts=validate_tensor_manifest(model,manifest['tensor_manifest']['inference'])
    return model,cfg,counts

def motus_text_encoder(root,manifest,device):
    import torch
    from wan.modules.t5 import T5EncoderModel,umt5_xxl,HuggingfaceTokenizer
    value=T5EncoderModel.__new__(T5EncoderModel)
    value.text_len=512;value.dtype=torch.bfloat16;value.device=device
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(manifest['seed'])+2)
        value.model=umt5_xxl(encoder_only=True,return_tokenizer=False,dtype=value.dtype,device='cpu').eval().requires_grad_(False).to(device)
    path=safe_relative(root,manifest['reconstruction']['tokenizer_dir'])
    value.tokenizer=HuggingfaceTokenizer(name=str(path),seq_len=512,clean='whitespace')
    return value
