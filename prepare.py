"""Prepare the pinned public inputs for the two S5000 training cases."""

import argparse
import gc
from hashlib import sha1, sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "runtime/source"
REPOS = SOURCE / "model_benchmarks_20261012/repos"
PUBLIC_REPOS = {
    "motus": ("thu-ml/Motus", "88f6fe30c62af033874b0a2e48ad1cbdaf12cfdf"),
    "openwam": ("OpenWAM-Official/OpenWAM", "4d7f642b841913ea3c176010b692b1de3d5ef180"),
}


def read_json(path):
    return json.loads(path.read_text())


def files(model):
    data = read_json(ROOT / "manifests/datasets.json")["models"][model]["files"]
    for record in data:
        yield "dataset", record, ROOT / "raw" / record["repo"] / record["path"]
    assets = read_json(ROOT / "manifests/model-files.json")[model]
    for record in assets:
        yield "model", record, ROOT / record["dest"]


def verify_source(path, record):
    size = path.stat().st_size
    if size != record["bytes"]:
        raise ValueError(f"Wrong size for {path}")
    expected = record.get("expected_sha256")
    digest = sha256() if expected else sha1(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != (expected or record["expected_git_blob_sha1"]):
        raise ValueError(f"Checksum mismatch for {path}")


def show_sources(model, fetch):
    repo, commit = PUBLIC_REPOS[model]
    print(f"https://github.com/{repo}/tree/{commit} -> {REPOS.relative_to(ROOT) / model}")
    for kind, record, dest in files(model):
        prefix = "datasets/" if kind == "dataset" else ""
        url = f"https://huggingface.co/{prefix}{record['repo']}/resolve/{record['revision']}/{record['path']}"
        print(f"{url} -> {dest.relative_to(ROOT)}", flush=True)
        if not fetch:
            continue
        from huggingface_hub import hf_hub_download

        downloaded = Path(hf_hub_download(repo_id=record["repo"], filename=record["path"],
                          revision=record["revision"], repo_type=kind,
                          endpoint="https://huggingface.co"))
        verify_source(downloaded, record)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if model == "motus" and dest.parent.name == "wan" and dest.name == "config.json":
            config = {k: v for k, v in read_json(downloaded).items() if not k.startswith("_")}
            dest.write_text(json.dumps(config, indent=2) + "\n")
        else:
            shutil.copyfile(downloaded, dest)


def checkout(model):
    repo, commit = PUBLIC_REPOS[model]
    dest = REPOS / model
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        subprocess.run(["git", "clone", "--no-checkout", f"https://github.com/{repo}.git", str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "checkout", "--detach", commit], check=True)
    head = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
    if head != commit:
        raise ValueError(f"Expected {model} at {commit}, got {head}")


def prepare_motus_text(dest):
    import torch
    from data.robotwin2.robotwin_data_convert.robotwin_converter import T5EmbeddingProcessor
    from model_benchmarks_20261012.adapters.initialize_checkpoint import default_dtype
    from model_benchmarks_20261012.adapters.motus_text_entries import write_entries
    from wan.modules.t5 import T5EncoderModel, umt5_xxl

    wan = ROOT / "runtime/models/motus/initialization/native/wan"
    checkpoint = wan / "models_t5_umt5-xxl-enc-bf16.pth"
    torch.set_num_threads(16)
    torch.manual_seed(1236)
    with default_dtype(torch.bfloat16):
        encoder = umt5_xxl(encoder_only=True, return_tokenizer=False, dtype=torch.bfloat16,
                          device="cpu").eval().requires_grad_(False)
    torch.save(encoder.state_dict(), checkpoint)
    del encoder
    gc.collect()
    processor = T5EmbeddingProcessor(str(wan), device="cpu")
    encoder = T5EncoderModel(text_len=512, dtype=torch.bfloat16, device=torch.device("cpu"),
                             checkpoint_path=str(checkpoint), tokenizer_path=str(wan / "google/umt5-xxl"))

    def encode(*args, **kwargs):
        return [value.clone(memory_format=torch.contiguous_format) for value in encoder(*args, **kwargs)]

    processor._encoder = encode
    prompts = sorted(dest.glob("clean/*/metas/*.txt"))
    if len(prompts) != 15:
        raise ValueError(f"Expected 15 converted Motus prompts, found {len(prompts)}")
    for prompt in prompts:
        target = prompt.parent.parent / "umt5_wan" / (prompt.stem + ".pt")
        if not processor.process_meta_file(str(prompt), str(target)):
            raise RuntimeError(f"Cannot encode {prompt}")
        write_entries(target)


def prepare_data(model):
    sys.path.insert(0, str(SOURCE))
    from model_benchmarks_20261012.adapters.native_factory import activate_repo
    from model_benchmarks_20261012.adapters.native_random import reference

    activate_repo(model, SOURCE)
    init = ROOT / "runtime/models" / model / "initialization"
    reference(init, model, 1234)
    for kind, record, local in files(model):
        if kind == "dataset":
            verify_source(local, record)
    if model == "openwam":
        source = ROOT / "raw/RoboDojo-Benchmark/RoboDojo/data/RoboDojo"
        dest = ROOT / "datasets/openwam"
        dest.parent.mkdir(exist_ok=True)
        if not dest.exists():
            dest.symlink_to(Path("../raw/RoboDojo-Benchmark/RoboDojo/data/RoboDojo"), target_is_directory=True)
        if dest.resolve() != source.resolve():
            raise ValueError(f"Unexpected OpenWAM data directory: {dest}")
        shutil.copyfile(init / "native_config.yaml", init / "native/config.yaml")
        return

    from model_benchmarks_20261012.adapters.prepare_subset import prepare_motus

    dest = ROOT / "datasets/motus/converted"
    if not dest.exists():
        prepare_motus(ROOT / "raw/TianxingChen/RoboTwin2.0", dest, read_json(ROOT / "manifests/datasets.json"))
    if len(read_json(dest / "benchmark_subset.json")["selected_complete_episodes"]) != 15:
        raise ValueError("Motus data conversion must contain 15 complete episodes")
    prepare_motus_text(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("sources", "fetch", "checkout", "data"))
    parser.add_argument("model", choices=PUBLIC_REPOS)
    args = parser.parse_args()
    if args.operation in ("sources", "fetch"):
        show_sources(args.model, fetch=args.operation == "fetch")
    elif args.operation == "checkout":
        checkout(args.model)
    else:
        prepare_data(args.model)


if __name__ == "__main__":
    main()
