"""Required graph-shape FLOPs, not 6 * parameter count.

Canonical analytical MFU convention: multiply+add=2 FLOPs; include model dense
linear/attention/conv operations, exclude lower-order normalization/activations,
optimizer/EMA/recomputation/communication. Explicit graph coverage is mandatory.
"""
from dataclasses import asdict, is_dataclass
import math
from .mfu import (BF16_REFERENCE_POLICY, BF16_REFERENCE_NOTE,
                  UNSUPPORTED_LEGACY_FP32_REFERENCE_POLICY, UNSUPPORTED_LEGACY_FP32_REFERENCE_NOTE)


def _positive(value,label):
    if isinstance(value,bool) or not isinstance(value,int) or value<1:
        raise ValueError(f'{label}_must_be_positive_integer')
    return value


def transformer_forward(config,batch,query,keys,*,causal=False,lm_positions=0):
    width=_positive(int(config['width']),'width');depth=_positive(int(config['depth']),'depth')
    mlp=_positive(int(config['mlp_dim']),'mlp');heads=_positive(int(config['num_heads']),'heads')
    kv_heads=_positive(int(config['num_kv_heads']),'KV_heads');head=_positive(int(config['head_dim']),'head_dim')
    _positive(batch,'batch');_positive(query,'query');_positive(keys,'keys')
    if heads%kv_heads or keys<query:
        raise ValueError('unsupported_attention_shape')
    q_width=heads*head;kv_width=kv_heads*head
    projections=2*batch*query*(width*q_width+2*width*kv_width+q_width*width)
    gated_mlp=6*batch*query*width*mlp
    # Query positions occur after keys-query cached positions. Required causal
    # pairs count the lower triangle plus all cached keys; never assume full P².
    pairs=query*keys-query*(query-1)//2 if causal else query*keys
    attention=4*batch*heads*head*pairs
    lm=2*batch*lm_positions*width*int(config.get('vocab_size',0))
    return {'projection':depth*projections,'gated_mlp':depth*gated_mlp,
            'attention_QK_AV':depth*attention,'lm_head':lm}


def qwen_spec(config,*,all_parameters_trainable=True):
    data=config.to_dict() if hasattr(config,'to_dict') else dict(config)
    required=('hidden_size','num_hidden_layers','intermediate_size','num_attention_heads','num_key_value_heads','vocab_size')
    if any(k not in data for k in required) or data.get('model_type','qwen3')!='qwen3':
        raise ValueError('unsupported_Qwen_model_config')
    if data.get('use_sliding_window') or int(data.get('num_local_experts') or 0)>1:
        raise ValueError('unsupported_Qwen_sliding_window_or_MoE_graph')
    heads=int(data['num_attention_heads']);width=int(data['hidden_size'])
    return {'model':'qwen3','width':width,'depth':int(data['num_hidden_layers']),
        'mlp_dim':int(data['intermediate_size']),'num_heads':heads,
        'num_kv_heads':int(data['num_key_value_heads']),
        'head_dim':int(data.get('head_dim') or width//heads),'vocab_size':int(data['vocab_size']),
        'compute_precision':'bf16','all_parameters_trainable':bool(all_parameters_trainable),
        'source':'runtime_Qwen3Config_and_actual_forward_shapes',
        'count_convention':'analytical_dense_matmul_conv_required_graph_2FLOPs_per_MAC_v1'}


def qwen_work(spec,evidence):
    if evidence['training'] and not spec['all_parameters_trainable']:
        raise ValueError('Qwen_partial_freezing_backward_graph_unverified')
    calls=evidence.get('forward_calls',[])
    if not calls:
        raise ValueError('Qwen_actual_forward_shape_evidence_missing')
    parts=[]
    for call in calls:
        batch,query,keys=(int(call[k]) for k in ('batch','query_tokens','kv_tokens'))
        if evidence['training'] and query!=keys:
            raise ValueError('Qwen_training_cache_graph_unverified')
        positions=int(call['lm_positions'])
        if positions<1 or positions>query:
            raise ValueError('Qwen_LM_head_shape_unverified')
        parts.append(transformer_forward(spec,batch,query,keys,causal=True,lm_positions=positions))
    multiplier=3 if evidence['training'] else 1
    breakdown={k:sum(p[k] for p in parts)*multiplier for k in parts[0]}
    return {'required_model_flops':sum(breakdown.values()),'breakdown':breakdown,
        'compute_precision':'bf16','graph_coverage_complete':True,'shape_evidence':evidence,
        'count_method':spec['count_convention'],
        'precision_note':'dominant matmul/attention BF16; lower-order FP32 norm/softmax excluded by analytical convention'}


def _config(value):
    return asdict(value) if is_dataclass(value) else dict(value)


def _trainable(module):
    return any(p.requires_grad for p in module.parameters()) if module is not None else False


def _parameter_dtypes(module):
    return sorted({str(p.dtype).removeprefix('torch.') for p in module.parameters()}) if module is not None else []










class QwenInferenceRecorder:
    """Two metadata-only hooks per model call; never touch tensor values."""
    def __init__(self,model):
        self.spec=qwen_spec(model.config);self.calls=[];self.active=False
        self.handles=[model.register_forward_pre_hook(self._forward,with_kwargs=True),
                      model.lm_head.register_forward_pre_hook(self._lm)]

    @staticmethod
    def cache_length(cache):
        if cache is None:return 0
        if type(cache).__name__!='DynamicCache':
            raise ValueError('Qwen_non_DynamicCache_length_unverified')
        layers=getattr(cache,'layers',None)
        if layers is not None:
            if not layers:return 0
            keys=getattr(layers[0],'keys',None)
            return 0 if keys is None else int(keys.shape[-2])
        keys=getattr(cache,'key_cache',None)
        if keys is not None:return 0 if not keys else int(keys[0].shape[-2])
        raise ValueError('Qwen_DynamicCache_shape_unverified')

    def _forward(self,module,args,kwargs):
        if not self.active:return
        try:
            ids=kwargs.get('input_ids',args[0] if args else None)
            if ids is None:raise ValueError('Qwen_input_shape_missing')
            batch,query=map(int,ids.shape[:2]);past=self.cache_length(kwargs.get('past_key_values'))
            self.calls.append({'batch':batch,'query_tokens':query,'kv_tokens':past+query,'lm_positions':None})
        except Exception as exc:self.calls.append({'reason':str(exc)})

    def _lm(self,module,args):
        if self.active and self.calls and 'reason' not in self.calls[-1]:
            self.calls[-1]['lm_positions']=int(args[0].shape[-2])

    def begin(self):self.active=True;self.calls=[]
    def end(self):
        self.active=False
        return {'model':'qwen3','training':False,'forward_calls':self.calls}




class UnavailableShapeRecorder:
    def __init__(self,reason):self.reason=reason;self.spec={'model':'unsupported','reason':reason}
    def begin(self):pass
    def end(self,**kwargs):return {'model':'unsupported','reason':self.reason}


