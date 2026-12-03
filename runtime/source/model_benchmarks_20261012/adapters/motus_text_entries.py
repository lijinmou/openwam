"""Read only the randomly selected native Motus text tensor; never cache tensors."""
import hashlib
import json
from pathlib import Path
import random


def write_entries(packed_path):
    """One-time CPU conversion, preserving all values and their original order."""
    import torch
    packed_path = Path(packed_path)
    directory = Path(str(packed_path) + '.entries')
    values = torch.load(packed_path, map_location='cpu', weights_only=True, mmap=True)
    assert isinstance(values, list) and values
    directory.mkdir(exist_ok=False)
    digest = hashlib.sha256()
    total_bytes = 0
    for index, value in enumerate(values):
        tensor = value.clone(memory_format=torch.contiguous_format)
        target = directory / f'{index}.pt'
        torch.save(tensor, target)
        restored = torch.load(target, map_location='cpu', weights_only=True)
        raw = tensor.view(torch.uint8).numpy().tobytes()
        assert restored.shape == value.shape and restored.dtype == value.dtype
        assert restored.contiguous().view(torch.uint8).numpy().tobytes() == raw
        assert value.contiguous().view(torch.uint8).numpy().tobytes() == raw
        digest.update(json.dumps([list(value.shape), str(value.dtype)]).encode())
        digest.update(raw)
        total_bytes += target.stat().st_size
    manifest = dict(format='motus_text_entries_v1', count=len(values),
                    logical_tensor_SHA256=digest.hexdigest(),
                    entry_bytes=total_bytes, values_bitwise_unchanged=True)
    (directory / 'index.json').write_text(json.dumps(manifest))
    return manifest


def load_language_embedding(self, lang_path):
    import torch
    directory = Path(str(lang_path) + '.entries')
    index_file = directory / 'index.json'
    if not index_file.is_file():
        return self._benchmark_original_language_loader(lang_path)
    metadata = json.loads(index_file.read_text())
    if metadata.get('format') != 'motus_text_entries_v1' or metadata['count'] <= 0:
        raise ValueError(f'Invalid Motus text entry index: {index_file}')
    selected = random.randint(0, metadata['count'] - 1)
    embedding = torch.load(directory / f'{selected}.pt', map_location='cpu', weights_only=True)
    if embedding.dim() == 3:
        embedding = embedding.squeeze(0)
    return embedding, selected


def install(dataset_type):
    # Called inside replay.__getitem__, including in spawned DataLoader workers.
    if not getattr(dataset_type, '_benchmark_indexed_text_reader', False):
        dataset_type._benchmark_original_language_loader = dataset_type._load_language_embedding
        dataset_type._load_language_embedding = load_language_embedding
        dataset_type._benchmark_indexed_text_reader = True
