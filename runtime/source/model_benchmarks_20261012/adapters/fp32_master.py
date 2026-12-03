"""Actual torch DDP + full GPU FP32 master AdamW candidate, approval-gated.

This is NOT naked BF16 AdamW and NOT a shard/offload optimization. Constructor
and update math are CPU-testable against an explicit FP32-master reference.
Formal use requires reviewed native-numerics evidence and a real GPU short test.
"""
from __future__ import annotations


class FullMasterAdamW:
    def __init__(self, native_optimizer):
        import torch
        if not isinstance(native_optimizer, torch.optim.AdamW) or native_optimizer.state:
            raise ValueError("Expected fresh native AdamW with unchanged groups/options")
        self.pairs, groups, seen = [], [], set()
        for group in native_optimizer.param_groups:
            masters = []
            for parameter in group["params"]:
                if id(parameter) in seen or not parameter.requires_grad:
                    raise ValueError("Duplicate/frozen native optimizer parameter")
                seen.add(id(parameter))
                master = torch.nn.Parameter(parameter.detach().float().clone(), requires_grad=True)
                self.pairs.append((parameter, master))
                masters.append(master)
            groups.append({**{k: v for k, v in group.items() if k != "params"}, "params": masters})
        self.optimizer = torch.optim.AdamW(groups)

    def zero_grad(self):
        self.optimizer.zero_grad(set_to_none=True)
        for parameter, _ in self.pairs:
            parameter.grad = None

    def step(self, max_grad_norm):
        import torch
        for parameter, master in self.pairs:
            master.grad = None if parameter.grad is None else parameter.grad.detach().float()
        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_([master for _, master in self.pairs], max_grad_norm)
        self.optimizer.step()
        with torch.no_grad():
            for parameter, master in self.pairs:
                parameter.copy_(master)

    def audit(self, *, require_states=False, device_type="musa"):
        import torch
        masters = [master for _, master in self.pairs]
        if any(p.dtype != torch.float32 or p.device.type != device_type for p in masters):
            raise ValueError("FP32 complete-master device/precision contract changed")
        moments = 0
        for parameter, state in self.optimizer.state.items():
            for key in ("exp_avg", "exp_avg_sq"):
                value = state[key]
                if value.dtype != torch.float32 or value.device.type != device_type or value.shape != parameter.shape:
                    raise ValueError("FP32 native AdamW moment contract changed")
                moments += value.numel()
        if require_states and not moments:
            raise ValueError("No AdamW moments after update")
        return {"engine": "torch_ddp_fp32_master", "zero_stage": 0, "offload": "none",
                "model_storage": "complete_per_gpu_native_precision", "master_dtype": "FP32",
                "master_numel_per_rank": sum(p.numel() for p in masters), "AdamW_moment_numel": moments,
                "native_AdamW_options_preserved": True, "native_DeepSpeed_update_parity": "pending_GPU_reference"}


class DDPTrainEngine:
    def __init__(self, wrapped_native, optimizer, max_grad_norm, local_rank):
        from torch.nn.parallel import DistributedDataParallel
        self.module = DistributedDataParallel(wrapped_native, device_ids=None if local_rank is None else [local_rank],
                      find_unused_parameters=True, gradient_as_bucket_view=True)
        self.master = FullMasterAdamW(optimizer)
        self.max_grad_norm = max_grad_norm
        self.global_steps = 0

    def __call__(self, batch):
        return self.module(batch)

    def train(self):
        self.module.train()

    def zero_grad(self):
        self.master.zero_grad()

    def backward(self, loss):
        loss.backward()

    def step(self):
        self.master.step(self.max_grad_norm)
        self.global_steps += 1

    def audit(self, **kwargs):
        return self.master.audit(**kwargs)

