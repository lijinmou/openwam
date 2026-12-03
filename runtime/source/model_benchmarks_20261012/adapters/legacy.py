"""Load existing profiler modules under stable identities; never copy algorithms."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def load_module(name, relative):
    path = ROOT / relative
    if name in sys.modules:
        module = sys.modules[name]
        if Path(module.__file__).resolve() != path.resolve():
            raise RuntimeError(f"Conflicting shared module identity: {name}")
        return module
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def training_tools():
    return load_module("new_model_legacy_training", "qwen3_8b_train_profiler/summarize_profile.py")


def inference_tools():
    # Existing inference decoder imports summarize_profile/data_statistics as
    # top-level names. Keep its shipped import layout rather than modifying it.
    for relative in ("inference_profiler",):
        path = str(ROOT / relative)
        if path not in sys.path:
            sys.path.insert(0, path)
    return load_module("new_model_legacy_inference", "inference_profiler/summarize.py")


def profile_io():
    return load_module("buffered_profile_io", "buffered_profile_io.py")
