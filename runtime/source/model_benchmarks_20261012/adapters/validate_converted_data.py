"""Create path-only run configs and exercise all15 real converted episodes."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

from .checkpoint import cpu_batch_digest, verify_bundle
from .contract import file_sha
from .config_builders import vpp2_subset_balance_weights
from .datasets import build_dataset
from .instrumentation import sample_rng
from .legacy import ROOT
from .native_factory import activate_repo
from .validate_openwam_data import describe


def wait_for_cache(marker, producer, timeout):
    """A bounded preparation dependency, never resubmit a live producer."""
    identity = json.loads(producer.read_text())
    expected = identity['command']
    pid = int(identity['PID'])
    if (identity.get('stage') != 'text_cache' or identity.get('GPU_allowed') is not False
            or 'model_benchmarks_20261012.adapters.prepare_text_cache' not in expected):
        raise ValueError('Unexpected preparation producer identity')
    end = time.monotonic() + timeout
    while not marker.is_file():
        cmdline = Path(f'/proc/{pid}/cmdline')
        try:
            current = cmdline.read_bytes().rstrip(b'\0').decode().split('\0')
        except FileNotFoundError:
            raise RuntimeError('Text cache producer exited without verified cache') from None
        if current != expected:
            raise RuntimeError('Text cache PID no longer belongs to the expected producer')
        if time.monotonic() >= end:
            raise TimeoutError('Preparation dependency exceeded its bounded wait; inspect producer')
        time.sleep(10)


def select_episode_indices(model, dataset):
    if model == 'motus':
        if len(dataset.episodes) != 15 or dataset.base.vlm_processor is None:
            raise ValueError('Need all15 native episodes and complete VLM processing')
        return [{'native_index': i, 'episode': f"{e['task_name']}/{e['episode_name']}"}
                for i, e in enumerate(dataset.episodes)]
    if len(dataset.metadata) != 15:
        raise ValueError('Need all15 native VPP2 episode rows')
    # Select indices by the unchanged native balancing/critical-window mapping.
    # Do not turn off the sampler merely to make an episode easier to select.
    found = {}
    for index in range(len(dataset)):
        trajectory, start, _ = dataset._resolve_step_index(index)
        found.setdefault(trajectory, {'native_index': index, 'frame': start,
            'episode': int(dataset.metadata.iloc[trajectory].episode_index)})
        if len(found) == 15:
            return [found[key] for key in sorted(found)]
    raise ValueError('Native selection did not cover all15 episodes')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('motus', 'vpp2'), required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--derived-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache-producer', type=Path)
    parser.add_argument('--cache-timeout', type=int, default=7200)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    activate_repo(args.model, ROOT)
    from omegaconf import OmegaConf, open_dict
    manifest, digest = verify_bundle(args.checkpoint, args.model, verify_payload=False)
    converted = args.derived_root / args.model / 'converted'
    prepared = args.derived_root / args.model / 'prepared'
    cache_root = converted if args.model == 'motus' else prepared
    if args.cache_producer:
        wait_for_cache(cache_root / 'text_cache_verified.json', args.cache_producer, args.cache_timeout)
    cache = json.loads((cache_root / 'text_cache_verified.json').read_text())
    if cache['checkpoint_manifest_sha256'] != digest:
        raise ValueError('Training text cache and saved checkpoint differ')
    for entry in cache['files']:
        if file_sha(Path(entry['path'])) != entry['sha256']:
            raise ValueError('Native training text cache changed')
    cfg = OmegaConf.load(args.checkpoint / manifest['reconstruction']['native_config'])
    with open_dict(cfg):
        if args.model == 'motus':
            cfg.dataset.dataset_dir = str(converted)
            cfg.dataset.data_mode = 'clean'
            cfg.model.vlm.checkpoint_path = str(args.checkpoint / manifest['reconstruction']['vlm_processor_dir'])
        else:
            cfg.paths.media = str(converted)
            cfg.paths.data = str(prepared)
            with (prepared / 'train.csv').open() as handle:
                tasks = {row['task_name'] for row in csv.DictReader(handle)}
            cfg.data.train.balance_weight_overrides = vpp2_subset_balance_weights(
                cfg.data.train.balance_weight_overrides, tasks)
    evidence = {}
    for mode in ('train', 'inference'):
        dataset, collate = build_dataset(args.model, cfg, mode=mode)
        records = select_episode_indices(args.model, dataset)
        getter = getattr(dataset, '_get', None) or dataset.__getitem__
        for record in records:
            hashes = []
            for _ in range(2):
                with sample_rng(1234 + record['native_index']):
                    sample = getter(record['native_index'])
                schema = describe(sample)
                hashes.append(cpu_batch_digest(sample))
            if hashes[0] != hashes[1]:
                raise ValueError('Same native sample/seed did not reproduce inputs')
            # Use exactly the native benchmark collator at bs1 as well.
            batch_schema = describe(collate([sample]))
            record.update(sample_sha256=hashes[0], schema=schema, bs1_batch_schema=batch_schema)
            print(json.dumps({'model': args.model, 'mode': mode, 'episode': record['episode'],
                              'status': 'PASSED'}), flush=True)
        evidence[mode] = records
    args.output.mkdir(parents=True)
    cfg_path = args.output / 'native_run_config.yaml'
    OmegaConf.save(cfg, cfg_path)
    proof = {'status': 'REAL_CPU_DATA_READER_VALIDATED', 'model': args.model,
        'GPU_tested': False, 'model_forward_tested': False, 'normalization_refit': False,
        'checkpoint_manifest_sha256': digest, 'text_cache_receipt_sha256': file_sha(cache_root / 'text_cache_verified.json'),
        'run_config_sha256': file_sha(cfg_path), 'evidence': evidence}
    (args.output / 'reader_validation.json').write_text(json.dumps(proof, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
