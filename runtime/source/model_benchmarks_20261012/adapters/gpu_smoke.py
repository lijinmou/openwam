def frozen_hash(model, model_name):
    """Verify complete OpenWAM frozen parameters across placement and updates.

    Restored from the existing host30 OpenWAM adapter; no sampling or sentinel
    digest is used. Other model families need their own auxiliary coverage.
    """
    import hashlib
    import torch
    if model_name != 'openwam':
        raise ValueError('This restored frozen_hash covers OpenWAM only')
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            continue
        digest.update(name.encode())
        digest.update(str(parameter.dtype).encode())
        digest.update(str(tuple(parameter.shape)).encode())
        values = parameter.detach().contiguous().reshape(-1).view(torch.uint8)
        digest.update(values.cpu().numpy().tobytes())
    return digest.hexdigest()


def device_memory_snapshot():
    import torch
    import subprocess
    result = {}
    try:
        free, total = torch.cuda.mem_get_info()
        result.update(free_bytes=free, total_bytes=total,
                      own_reserved_bytes=torch.cuda.memory_reserved(),
                      own_allocated_bytes=torch.cuda.memory_allocated())
        uuid = str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid)
        if not uuid.startswith('GPU-'):
            uuid = 'GPU-' + uuid
        result['compute_processes'] = subprocess.run(['nvidia-smi', '--id='+uuid,
            '--query-compute-apps=pid,used_gpu_memory', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
    except Exception as exc:
        result['snapshot_error'] = repr(exc)
    return result
