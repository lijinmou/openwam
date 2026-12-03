"""Small deterministic native-index replay, not synthetic image/features."""
from __future__ import annotations

from dataclasses import dataclass
import random
from .contract import canonical_sha


def make_plan(spec, samples):
    """Samples must already identify native windows with required history/future.

    Selection is explicitly over the approved small pool, not misrepresented as
    official full-dataset sampling. Critical mixture must be resolved by the
    native converter into this pool's window metadata before this function.
    """
    if not samples or len({s["sample_id"] for s in samples}) != len(samples):
        raise ValueError("A nonempty unique native sample pool is required")
    for sample in samples:
        required = {"sample_id", "native_index", "episode", "frame", "source_sha256"}
        if not required <= set(sample):
            raise ValueError("Native sample lacks source/window identity")
    rng = random.Random(spec.seed)
    ranks = {}
    for rank in range(spec.world_size):
        records = []
        for step in range(spec.total):
            chosen = [samples[rng.randrange(len(samples))] for _ in range(spec.batch_size)]
            records.append({"step": step, "epoch": 0, "samples": chosen,
                            "augmentation_seed": spec.seed + rank * 1_000_003 + step,
                            "noise_seed": spec.seed + rank * 1_000_003 + step})
        ranks[str(rank)] = records
    payload = {"schema_version": 1, "model": spec.model, "world_size": spec.world_size,
               "batch_size": spec.batch_size, "warmup": spec.warmup, "total": spec.total,
               "seed": spec.seed, "pool_scope": "approved_15_episode_subset",
               "pool_sha256": canonical_sha(samples), "ranks": ranks}
    return payload


def validate_plan(plan, spec):
    for key, value in (("model", spec.model), ("world_size", spec.world_size),
                       ("batch_size", spec.batch_size), ("warmup", spec.warmup),
                       ("total", spec.total), ("seed", spec.seed)):
        if plan.get(key) != value:
            raise ValueError(f"Replay differs from workload: {key}")
    if set(plan["ranks"]) != {str(r) for r in range(spec.world_size)}:
        raise ValueError("Missing replay ranks")
    for records in plan["ranks"].values():
        if len(records) != spec.total or [r["step"] for r in records] != list(range(spec.total)):
            raise ValueError("Missing/duplicate/reordered replay steps")
        if any(len(r["samples"]) != spec.batch_size for r in records):
            raise ValueError("Wrong replay batch size")
    return canonical_sha(plan)


class ReplayBatchSampler:
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __iter__(self):
        for record in self.records:
            yield [(s["native_index"], record["augmentation_seed"], s["sample_id"])
                   for s in record["samples"]]

