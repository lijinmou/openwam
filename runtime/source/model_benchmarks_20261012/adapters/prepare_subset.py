"""Prepare approved real subsets through pinned native CPU converters.

This module never downloads, submits a task, generates model weights, caches
video latents or uses a GPU. Derived media remains compressed native video.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import tempfile
import zipfile

from .contract import file_sha, MODEL_REVISIONS
from .legacy import ROOT
from .native_factory import activate_repo

VPP2_EPISODES = tuple([*range(101, 106), *range(201, 206), *range(301, 306)])
MOTUS_TASKS = ("adjust_bottle", "handover_block", "blocks_ranking_rgb")


@contextmanager
def replaced_attribute(owner, name, value):
    original = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield original
    finally:
        setattr(owner, name, original)


def verify_sources(model, source, inventory):
    """Verify only the already approved source files; no extra acquisition."""
    entries = inventory["models"][model]["files"]
    source = source.resolve()
    for entry in entries:
        path = (source / entry["path"]).resolve()
        path.relative_to(source)
        if not path.is_file() or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Dataset download incomplete: {entry['path']}")
        if entry.get("expected_sha256"):
            if file_sha(path) != entry["expected_sha256"]:
                raise ValueError(f"Dataset source checksum changed: {entry['path']}")
        elif entry.get("expected_git_blob_sha1"):
            # Small HF Git files have a Git object ID, not an LFS SHA256.
            digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
            with path.open('rb') as handle:
                for chunk in iter(lambda: handle.read(8 << 20), b''):
                    digest.update(chunk)
            if digest.hexdigest() != entry['expected_git_blob_sha1']:
                raise ValueError(f"Dataset Git blob changed: {entry['path']}")
        else:
            raise ValueError(f"Missing approved source checksum: {entry['path']}")
    return [{k: entry.get(k) for k in ("path", "bytes", "expected_sha256", "expected_git_blob_sha1", "revision")}
            for entry in entries]


def load_selected_vpp2(native, source, tasks, selected=VPP2_EPISODES):
    """Run ALL native metadata checks, check physical payload ONLY selected IDs.

    The old load_episodes checks3500 payload paths before applying a limit. No
    metadata validation is dropped: all3500 rows still pass its unchanged task,
    temporal and EE16 checks. The replaced helper defers only .is_file().
    """
    source = source.resolve()
    def deferred_inside(root, relative):
        path = (root / relative).resolve()
        path.relative_to(root)
        return path
    original_inside = native.inside
    with replaced_attribute(native, "inside", deferred_inside):
        complete = native.load_episodes(source, tasks)
    chosen = [e for e in complete if e["index"] in selected]
    if sorted(e["index"] for e in chosen) != sorted(selected) or len(chosen) != len(set(selected)):
        raise ValueError("Missing/duplicate approved VPP2 episode IDs")
    if {e["task"]["task_name"] for e in chosen} != {"build_tower", "classify_objects", "cover_blocks"}:
        raise ValueError("Approved VPP2 episode task mapping changed")
    for episode in chosen:
        for path in [episode["data"], *(camera[0] for camera in episode["cameras"])]:
            original_inside(source, path.relative_to(source))
    return chosen


def prepare_vpp2(source, output, prepared, inventory, workers=4):
    repo = activate_repo("vpp2", ROOT)
    source_receipts = verify_sources("vpp2", source, inventory)
    # The inventory is rooted at the HF repository; the native converter
    # expects the nested LeRobot dataset root containing meta/info.json.
    source = source / "data/RoboDojo_ee_lerobot_v30_video"
    from vpp2 import convert_robodojo as converter
    from vpp2.data import prepare
    tasks, holdout, statistics = [repo / "configs/robodojo" / name for name in
                                  ("source_tasks.csv", "holdout.json", "normalization_ee16.json")]
    chosen = load_selected_vpp2(converter, source, tasks)
    reference = json.loads(holdout.read_text())
    heldout = [row for row in reference["held_out"] if row["episode_index"] in VPP2_EPISODES]
    # The explicit approved first-five selection is in the official TRAIN split.
    if heldout:
        raise ValueError("Approved VPP2 subset unexpectedly includes an official holdout; review sampling")
    with replaced_attribute(converter, "load_episodes", lambda *_: chosen):
        converted = converter.convert(source, output, tasks, workers=workers)
    if converted["episodes"] != 15 or converted["complete_reference"]:
        raise ValueError("Subset must never be reported as the complete3500-episode reference")
    subset_split = {**reference, "train_episodes": 15, "val_episodes": 0, "held_out": [],
                    "scope": "approved15_episode_benchmark_pool_NOT_full_training_split",
                    "source_holdout_sha256": file_sha(holdout)}
    split_path = output / "benchmark_subset_holdout.json"
    split_path.write_text(json.dumps(subset_split, ensure_ascii=False, indent=2))
    result = prepare(output / "full_episode_metadata.csv", output, statistics, prepared, split_path)
    # Originalprepare validates EE16/native frame mappings and derives the index;
    # do NOT stamp a reviewed flag on an index created by a replacement rule.
    (prepared / "official_holdout.json").write_bytes(holdout.read_bytes())
    audit = {"model": "vpp2", "git_commit": MODEL_REVISIONS["vpp2"], "episodes": list(VPP2_EPISODES),
             "scope": "benchmark_subset_only", "complete_reference": False,
             "full_source_metadata_validated_by_native_loader": True,
             "full_reference_metadata_episodes": 3500, "source_files": source_receipts,
             "official_tasks_sha256": file_sha(tasks), "official_holdout_sha256": file_sha(holdout),
             "normalization_sha256": file_sha(statistics), "normalization_refit": False,
             "video_action_converter": "pinned_native_unchanged",
             "critical_index_rules": "pinned_native_prepare_unchanged",
             "training_text_cache": "pending_shared_random_T5_native_text_cache",
             "conversion": converted, "preparation": result}
    (prepared / "benchmark_subset.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    return audit


def selected_zip_members(archive):
    """First5 full native clean episodes, each with its real instruction JSON."""
    files = [m for m in archive.infolist() if not m.is_dir()]
    for member in files:
        path = Path(member.filename)
        if path.is_absolute() or ".." in path.parts or ((member.external_attr >> 16) & 0o170000) == 0o120000:
            raise ValueError("Unsafe/symlink dataset ZIP member")
    episodes = [m for m in files if Path(m.filename).suffix in {".hdf5", ".h5"}]
    def key(member):
        numbers = re.findall(r"\d+", Path(member.filename).stem)
        if len(numbers) != 1:
            raise ValueError("Cannot unambiguously identify native Motus episode")
        return int(numbers[0])
    if len(episodes) != 50 or len({key(m) for m in episodes}) != 50:
        raise ValueError("Expected50 complete unique episodes in each approved clean ZIP")
    result = []
    for episode in sorted(episodes, key=key)[:5]:
        instructions = [m for m in files if Path(m.filename).suffix == ".json"
                        and "instruction" in m.filename.lower()
                        and Path(m.filename).stem == Path(episode.filename).stem]
        if len(instructions) != 1:
            raise ValueError(f"Native instruction missing/ambiguous: {episode.filename}")
        result.append((episode, instructions[0]))
    return result


def prepare_motus(source, output, inventory):
    repo = activate_repo("motus", ROOT)
    source_receipts = verify_sources("motus", source, inventory)
    if output.exists():
        raise FileExistsError("Choose a fresh Motus converted dataset directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    import yaml
    from data.robotwin2.robotwin_data_convert.robotwin_converter import RobotWinConverter
    selected = []
    # Only selected fullHDF5+instruction pairs are extracted. Original compressed
    # ZIP remains intact; native converter emits compressed MP4, not latent cache.
    with tempfile.TemporaryDirectory(prefix="motus-subset-", dir=output.parent) as scratch:
        scratch = Path(scratch)
        cfg = scratch / "convert.yaml"
        cfg.write_text(yaml.safe_dump({"source_root": str(scratch), "target_root": str(output), "fps": 30}))
        native = RobotWinConverter(str(cfg))
        for task in MOTUS_TASKS:
            zip_path = source / "dataset" / task / "aloha-agilex_clean_50.zip"
            with zipfile.ZipFile(zip_path) as archive:
                for episode_id, (hdf5, instruction) in enumerate(selected_zip_members(archive)):
                    # Fresh, flat extraction destinations cannot escape temp dir.
                    hdf5_path = scratch / f"{task}_{episode_id}.hdf5"
                    instruction_path = scratch / f"{task}_{episode_id}.json"
                    for member, target in ((hdf5, hdf5_path), (instruction, instruction_path)):
                        with archive.open(member) as stream, target.open("wb") as destination:
                            __import__("shutil").copyfileobj(stream, destination, length=8 << 20)
                    if not native.process_instructions(str(instruction_path)):
                        raise ValueError("Do not replace missing native task instructions with empty/random prompt")
                    if not native.process_episode(str(hdf5_path), str(instruction_path), output / "clean" / task, episode_id):
                        raise ValueError(f"Native Motus conversion rejected {task}/{hdf5.filename}; no substitute episode")
                    selected.append({"task": task, "native_member": hdf5.filename, "instruction_member": instruction.filename,
                                     "converted_episode_id": episode_id, "HDF5_sha256": file_sha(hdf5_path),
                                     "instruction_sha256": file_sha(instruction_path)})
    audit = {"model": "motus", "git_commit": MODEL_REVISIONS["motus"], "scope": "benchmark_subset_only",
             "complete_reference": False, "selected_complete_episodes": selected, "source_files": source_receipts,
             "native_converter": "pinned_native_process_episode_unchanged", "video_latent_cache": False,
             "training_text_cache": "pending_shared_random_T5_native_processor"}
    (output / "benchmark_subset.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("motus", "vpp2"), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--inventory", type=Path, default=ROOT / "model_benchmarks_20261012/dataset_size_audit/proposed_subset.json")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text())
    if args.model == "vpp2":
        if args.prepared is None:
            parser.error("VPP2 needs a separate fresh --prepared metadata/index output")
        prepare_vpp2(args.source, args.output, args.prepared, inventory, args.workers)
    else:
        prepare_motus(args.source, args.output, inventory)


if __name__ == "__main__":
    main()
