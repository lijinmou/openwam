"""CPU-only real native-reader validation for every approved OpenWAM episode."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
from pathlib import Path
import random

from .checkpoint import cpu_batch_digest
from .contract import file_sha
from .datasets import build_dataset
from .legacy import ROOT
from .native_factory import activate_repo


def episode_windows(dataset):
    """One native full-size window per real episode, no synthetic tensors."""
    result, offset = [], 0
    for sub in dataset._sub_datasets:
        first = {}
        for index, (episode, start) in enumerate(sub._window_index):
            first.setdefault(episode, (index, start))
        for episode, path in enumerate(sub._episode_files):
            index, start = first[episode]
            result.append({"index": offset + index, "episode": path,
                           "task": sub.task_name, "frame_start": start})
        offset += len(sub)
    if len(result) != 15 or {row['task'] for row in result} != {
            'build_tower', 'classify_objects', 'cover_blocks'}:
        raise ValueError('Native reader did not select the approved 3 x 5 episodes')
    return result


def describe(value):
    import numpy as np
    import torch
    from PIL import Image
    if isinstance(value, Image.Image):
        return {'PIL_mode': value.mode, 'size': list(value.size)}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (torch.Tensor, np.ndarray)):
        if torch.is_tensor(value):
            if value.device.type != 'cpu' or not bool(torch.isfinite(value).all()):
                raise ValueError('Reader returned non-CPU or nonfinite tensor')
        elif not np.isfinite(value).all():
            raise ValueError('Reader returned nonfinite array')
        return {'shape': list(value.shape), 'dtype': str(value.dtype)}
    if isinstance(value, Mapping):
        return {key: describe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [describe(item) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--normalization', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    activate_repo('openwam', ROOT)
    import numpy as np
    import torch
    from omegaconf import OmegaConf, open_dict
    cfg = OmegaConf.load(args.config)
    with open_dict(cfg):
        cfg.dataloader.dataset_dir = str(args.dataset_root)
        cfg.dataloader.normalization_stats_path = str(args.normalization)
    evidence = {}
    for mode in ('train', 'inference'):
        dataset, _ = build_dataset('openwam', cfg, mode=mode)
        base = dataset.base if mode == 'inference' else dataset
        rows = episode_windows(base)
        for row in rows:
            digests = []
            for _ in range(2):
                seed = 1234 + row['index']
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                sample = dataset[row['index']]
                structure = describe(sample)
                digests.append(cpu_batch_digest(sample))
            if digests[0] != digests[1]:
                raise ValueError('Same native sample/seed produced different inputs')
            row.update(sample_sha256=digests[0], schema=structure)
            print(json.dumps({'mode': mode, 'episode': row['episode'], 'status': 'PASSED'}), flush=True)
        evidence[mode] = rows
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'status': 'REAL_CPU_DATA_READER_VALIDATED',
        'model': 'openwam', 'GPU_tested': False, 'model_forward_tested': False,
        'normalization_refit': False, 'normalization_sha256': file_sha(args.normalization),
        'native_config_sha256': file_sha(args.config), 'evidence': evidence}, indent=2))


if __name__ == '__main__':
    main()
