"""Opt-in one-time same-trace old/new accounting audit, outside GPU work."""
import hashlib
import json
import tarfile
import time
import types


def compare_training(archive, digest, trace, output, metadata, rows):
    from .contract import file_sha
    if file_sha(archive) != digest:
        raise ValueError('Reference parser archive hash mismatch')
    member = 'qwen3_8b_train_profiler/summarize_profile.py'
    with tarfile.open(archive, 'r:gz') as stream:
        item = stream.getmember(member)
        if not item.isfile() or item.size > 1024**2:
            raise ValueError('Unexpected reference parser archive member')
        source = stream.extractfile(item).read()
    reference = types.ModuleType('reviewed_reference_training_parser')
    reference.__file__ = str(archive) + ':' + member
    exec(compile(source, reference.__file__, 'exec'), reference.__dict__)
    started = time.monotonic()
    expected = reference.compute_rows(trace, output, metadata['warmup_steps'], metadata['steps'],
                                      metadata['batch_size_per_rank'], 1, write_output=False)
    expected.sort(key=lambda row: (row['rank'], row['step']))
    proof = {'identical': expected == rows, 'rows': len(rows),
             'reference_archive_sha256': digest, 'reference_source_sha256': hashlib.sha256(source).hexdigest(),
             'reference_accounting_seconds': time.monotonic()-started,
             'comparison': 'all fields, every local rank-step, exact values; same decoded trace',
             'validation_overhead_not_model_time': True}
    (output/'parser_equivalence.json').write_text(json.dumps(proof, indent=2))
    if not proof['identical']:
        raise ValueError('Optimized/reference per-step statistics differ; reject result')
    return proof
