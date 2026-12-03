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
