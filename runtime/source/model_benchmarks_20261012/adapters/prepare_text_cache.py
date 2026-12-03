"""Encode real training prompts using the saved random native frozen T5.

CPU-only preparation. Does not cache video latents or alter online inference;
the native inference entry continues encoding its real prompt each request.
"""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import time

from .checkpoint import verify_bundle, component_file
from .contract import file_sha
from .legacy import ROOT
from .native_factory import activate_repo


def validate_tensors(path):
    import torch
    payload = torch.load(path, map_location='cpu', weights_only=True)
    tensors = list(payload.values()) if isinstance(payload, dict) else payload
    if not tensors or any(not torch.is_tensor(x) or not bool(torch.isfinite(x).all()) for x in tensors):
        raise ValueError(f'Nonfinite or malformed text encoding: {path}')
    return {'path': str(path), 'size': path.stat().st_size, 'sha256': file_sha(path),
            'tensors': [{'shape': list(x.shape), 'dtype': str(x.dtype)} for x in tensors]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('motus', 'vpp2'), required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    activate_repo(args.model, ROOT)
    manifest, digest = verify_bundle(args.checkpoint, args.model, verify_payload=False)
    encoder_path = component_file(args.checkpoint, manifest, 'text_encoder', suffix='.pth')
    expected = next(row for comp in manifest['components'] if comp['name'] == 'text_encoder'
                    for row in comp['files'] if row['path'] == str(encoder_path.relative_to(args.checkpoint)))
    if file_sha(encoder_path) != expected['sha256']:
        raise ValueError('Saved shared T5 changed')
    lock = (args.data / 'text_cache.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    proof_path = args.data / 'text_cache_verified.json'
    if proof_path.exists():
        proof = json.loads(proof_path.read_text())
        if proof['checkpoint_manifest_sha256'] != digest:
            raise ValueError('Text cache was generated with another checkpoint')
        for entry in proof['files']:
            if validate_tensors(Path(entry['path'])) != entry:
                raise ValueError('Previously verified text cache changed')
        if args.model == 'motus':
            from .motus_text_entries import write_entries
            for entry in proof['files']:
                if not Path(entry['path'] + '.entries/index.json').is_file():
                    write_entries(entry['path'])
        print(json.dumps({'status': 'ALREADY_VERIFIED', 'files': len(proof['files'])}), flush=True)
        return
    import torch
    torch.set_num_threads(16)
    print(json.dumps({'phase': 'native_text_encoding', 'model': args.model, 'CPU_only': True}), flush=True)
    if args.model == 'motus':
        from wan.modules.t5 import T5EncoderModel
        from data.robotwin2.robotwin_data_convert.robotwin_converter import T5EmbeddingProcessor
        sources = sorted(args.data.glob('clean/*/metas/*.txt'))
        if len(sources) != 15:
            raise ValueError('Expected all 15 approved native episode instruction files')
        targets = [source.parent.parent / 'umt5_wan' / (source.stem + '.pt') for source in sources]
        if any(path.exists() for path in targets):
            raise FileExistsError('Unreceipted text outputs exist: inspect before resuming')
        processor = T5EmbeddingProcessor(str(encoder_path.parent), device='cpu')
        # Native _init_encoder unconditionally calls torch.cuda.set_device.
        # Supply the same native frozen encoder on CPU; process_meta_file's
        # prompt selection, encoder invocation and serialization stay native.
        processor._encoder = T5EncoderModel(text_len=512, dtype=torch.bfloat16,
            device=torch.device('cpu'), checkpoint_path=str(encoder_path),
            tokenizer_path=str(encoder_path.parent / 'google/umt5-xxl'))
        # Native T5 returns views into its padded batch tensor. On CPU, the
        # converter's enc.cpu() is a no-op, so torch.save otherwise retains
        # the whole padded storage. Keep values/dtype/shape, not that storage.
        native_encode = processor._encoder

        def compact_encode(*encoder_args, **encoder_kwargs):
            return [value.clone(memory_format=torch.contiguous_format)
                    for value in native_encode(*encoder_args, **encoder_kwargs)]

        processor._encoder = compact_encode
        for source, target in zip(sources, targets):
            if not processor.process_meta_file(str(source), str(target)):
                raise RuntimeError(f'Native prompt encoding failed: {source}')
            from .motus_text_entries import write_entries
            write_entries(target)
            print(json.dumps({'phase': 'encoded', 'episode': str(source)}), flush=True)
        prompt_proof = [{'path': str(p), 'sha256': file_sha(p)} for p in sources]
    else:
        from vpp2.data import text_cache
        prompts = json.loads((args.data / 'prompts.json').read_text())
        targets = [args.data / relative for relative in prompts.values()]
        if any(path.exists() for path in targets):
            raise FileExistsError('Unreceipted text outputs exist: inspect before resuming')
        text_cache(args.data, encoder_path.parent, device='cpu', batch_size=4)
        prompt_proof = {'path': str(args.data / 'prompts.json'),
                        'sha256': file_sha(args.data / 'prompts.json')}
    proof = {'status': 'NATIVE_TRAINING_TEXT_CACHE_VERIFIED', 'model': args.model,
        'checkpoint_manifest_sha256': digest, 'encoder_sha256': expected['sha256'],
        'CPU_only': True, 'video_latents_cached': False, 'inference_prompt_cache_enabled': False,
        'completed': time.time(), 'source_prompts': prompt_proof,
        'files': [validate_tensors(path) for path in targets]}
    proof_path.write_text(json.dumps(proof, ensure_ascii=False, indent=2))
    print(json.dumps({'status': proof['status'], 'files': len(targets)}), flush=True)


if __name__ == '__main__':
    main()
