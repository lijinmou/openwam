"""Model-specific loss/action boundaries. No replacement neural layers."""
from __future__ import annotations


def motus_training_kwargs(batch):
    return {"first_frame": batch["first_frame"], "video_frames": batch["video_frames"],
            "state": batch.get("initial_state"), "actions": batch["action_sequence"],
            "language_embeddings": batch["language_embedding"], "vlm_inputs": batch["vlm_inputs"],
            "return_dict": True}


def prepare_training_batch(model_name, model, batch, device):
    """Preserve native trainer dtype casts inside the same H2D CPU boundary."""
    from .instrumentation import move_to_device
    batch = move_to_device(batch, device)
    if model_name == "motus":
        # Native train_step explicitly casts these float tensors to self.dtype.
        # VLM integer IDs/masks retain their native dtypes.
        for key in ("first_frame", "video_frames", "initial_state", "action_sequence", "language_embedding"):
            if batch.get(key) is not None:
                batch[key] = batch[key].to(device=device, dtype=model.dtype)
    return batch


def train_call(model_name, model, batch, *, config):
    if model_name == 'unsupported_model':
        import torch
        with torch.autocast(next(model.parameters()).device.type,dtype=torch.bfloat16):
            return model(batch)['action_loss']
    if model_name == "motus":
        result = model.training_step(**motus_training_kwargs(batch))
        return result["total_loss"]
    if model_name == "openwam":
        items = batch if isinstance(batch, list) else [batch]
        inputs = model.prepare_inputs(items)
        if float(config.training.lambda_action) > 0 and inputs.get("actions") is None:
            raise ValueError("Missing native OpenWAM action target")
        return model.compute_loss(**inputs, lambda_video=float(config.training.lambda_video),
                                  lambda_action=float(config.training.lambda_action))["loss"]
    if model_name == "vpp2":
        # Native joint trainer calls exactly this mode. Wrapped forward ensures
        # hooks run even though the native loss method is not named forward.
        loss, _ = model.training_loss(batch, training_stage="joint")
        return loss
    raise ValueError(model_name)


def vpp2_inference_kwargs(batch, seed):
    """Input conversion must supply these native real-video fields, not latents."""
    required = {"prompt", "input_image", "condition_video", "proprio"}
    if not required <= set(batch):
        raise ValueError("Missing native VPP2 inference observations")
    return {key: batch[key] for key in required} | {
        "context": None, "context_mask": None, "num_inference_steps": 10,
        "sigma_shift": 1, "action_horizon": 32, "seed": seed,
        "return_one_step_video": False, "return_full_video": False,
    }


def disabled_inference_optimizations(model):
    """Resolved deploy override values; native required KV prefill is retained."""
    if model == "openwam":
        return {"optimization.compile.enabled": False, "optimization.dit_cache.enabled": False,
                "optimization.prompt_embed_cache.enabled": False, "optimization.decode_video": False,
                "inference.denoise_steps": 10, "inference.denoise_mode": "sync",
                "inference.inference_mode": "sync"}
    return {"torch_compile": False, "cross_request_prompt_cache": False,
            "debug_video_decode": False, "debug_output": False, "denoising_steps": 10}

