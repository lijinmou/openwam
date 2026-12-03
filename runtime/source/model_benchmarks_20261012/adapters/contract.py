"""CPU-only configuration and coverage checks for the new model suite."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

MODEL_REVISIONS = {
    "unsupported_model": "fd3014d11fb50335b9eba2971b3644b0157d7fe3",
    "motus": "88f6fe30c62af033874b0a2e48ad1cbdaf12cfdf",
    "openwam": "4d7f642b841913ea3c176010b692b1de3d5ef180",
    "vpp2": "72c17acf022494ff63617be86079bb92e92f5bf8",
}
LABELS = {"motus": "Motus RoboTwin2", "openwam": "OpenWAM Alpha RoboDojo",
          "vpp2": "VPP2 Video14B+Action2B RoboDojo", "unsupported_model": "UNSUPPORTED_MODEL LIBERO / RTC off"}
TRAIN_PHASES = ("cpu_batch_next", "cpu_h2d", "cpu_forward", "cpu_backward", "cpu_optimizer")
INFERENCE_PHASES = ("cpu_input", "cpu_batch_next", "cpu_forward", "cpu_output")
NATIVE_ZERO_ENGINES = {"motus": "motus_native_zero1", "openwam": "openwam_native_zero2",
                       "vpp2": "vpp2_native_zero1"}
VPP2_ZERO3_ENGINE = "vpp2_zero3_no_offload"
VPP2_ZERO1_ENGINE = NATIVE_ZERO_ENGINES['vpp2']
VPP2_ZERO2_ENGINE = 'vpp2_zero2_no_offload'
VPP2_ZERO_ENGINES = (VPP2_ZERO1_ENGINE, VPP2_ZERO2_ENGINE, VPP2_ZERO3_ENGINE)
MOTUS_ZERO_ENGINES = (NATIVE_ZERO_ENGINES['motus'], 'motus_zero2_no_offload', 'motus_zero3_no_offload')
OPENWAM_ZERO_ENGINES = ('openwam_zero1_no_offload', NATIVE_ZERO_ENGINES['openwam'], 'openwam_zero3_no_offload')
UNSUPPORTED_MODEL_ZERO3_ENGINE = "unsupported_model_zero3_no_offload"
UNSUPPORTED_MODEL_ZERO1_ENGINE = "unsupported_model_zero1_no_offload"
UNSUPPORTED_MODEL_ZERO2_ENGINE = "unsupported_model_zero2_no_offload"
UNSUPPORTED_MODEL_ZERO_ENGINES = (UNSUPPORTED_MODEL_ZERO1_ENGINE, UNSUPPORTED_MODEL_ZERO2_ENGINE, UNSUPPORTED_MODEL_ZERO3_ENGINE)
MODEL_ZERO_ENGINES = {'motus': MOTUS_ZERO_ENGINES, 'openwam': OPENWAM_ZERO_ENGINES,
                      'vpp2': VPP2_ZERO_ENGINES, 'unsupported_model': UNSUPPORTED_MODEL_ZERO_ENGINES}
PROFILE_ZERO_ENGINES = frozenset(engine for engines in MODEL_ZERO_ENGINES.values() for engine in engines)


def profile_engine(model, mode, requested=None):
    """Explicit native profile engine; never silently select an OOM fallback."""
    if model not in MODEL_REVISIONS or mode not in {"train", "inference"}:
        raise ValueError("Unknown model/mode")
    default = ("native_inference" if mode == "inference" else
               "unsupported_model_native_adamw_ema" if model == "unsupported_model" else NATIVE_ZERO_ENGINES[model])
    if requested is None or requested == default:
        return default
    if mode == 'train' and requested in MODEL_ZERO_ENGINES[model]:
        return requested
    raise ValueError("Profile engine/model/mode mismatch; no automatic ZeRO fallback")

# Existing A:U training columns. No additional precision estimate is invented.
TRAIN_COLUMNS = [
    ("服务器", None), ("卡数", None), ("每step数据", None), ("统计口径", None),
    ("总时间", "step_gpu_wall_ms"),
    ("DataLoader worker cpu／数据处理（均值）", "worker_cpu_run_per_worker_step_ms"),
    ("DataLoader worker cpu／等待（均值）", "worker_wait_per_worker_step_ms"),
    ("等 batch", "cpu_batch_wait_proxy_ms"), ("CPU活跃时间", "cpu_main_run_ms"),
    ("CUDA同步等待", "cpu_cuda_sync_api_ms"),
    ("计算阶段非CPU", "cpu_main_non_cpu_inside_compute_ms"),
    ("前向", "gpu_forward_ms"), ("反向", "gpu_backward_ms"), ("optimizer", "gpu_optimizer_ms"),
    ("NCCL总时长", "comm_gpu_ms"), ("前向AllGather", "comm_forward_allgather_ms"),
    ("反向AllGather", "comm_backward_allgather_ms"), ("ReduceScatter", "comm_gradient_reduce_scatter_ms"),
    ("AllReduce", "comm_allreduce_ms"), ("其他", "comm_other_collectives_ms"),
    ("未被计算掩盖", "comm_uncovered_compute_ms"), ("时间轴可视化", None),
]

# Current Sheet3/Sheet4 display, not the superseded expanded NCCL sheet layout.
# All detailed NCCL fields continue in per_request.csv/summary.json.
INFERENCE_COLUMNS = [
    ("服务器", None), ("卡数", None), ("每step数据", None), ("统计口径", None), ("总时间", "total_ms"),
    ("DataLoader worker cpu／数据处理（均值）", "worker_cpu_run_per_worker_step_ms"),
    ("DataLoader worker cpu／等待（均值）", "worker_wait_per_worker_step_ms"),
    ("输入预处理", "cpu_input_ms"), ("输出后处理", "cpu_output_ms"),
    ("请求排队等待", "queue_wait_ms"), ("CPU活跃时间", "cpu_main_run_ms"),
    ("CUDA同步等待", "cpu_cuda_sync_api_ms"), ("计算阶段非CPU", "cpu_main_non_cpu_inside_compute_ms"),
    ("前向", "gpu_forward_ms"), ("NCCL总时长", "comm_gpu_ms"),
    ("未被计算掩盖", "comm_uncovered_compute_ms"), ("时间轴可视化", None),
]


def canonical_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class RunSpec:
    model: str
    mode: str
    nodes: int
    batch_size: int
    workers: int
    seed: int = 1234
    warmup: int = 40
    measured: int = 200
    grad_accumulation: int = 1
    engine: str = "torch_ddp_fp32_master"
    precision: str = "native_bf16_with_native_explicit_exceptions"
    inference_steps: int = 10

    def __post_init__(self):
        if self.model not in MODEL_REVISIONS or self.mode not in {"train", "inference"}:
            raise ValueError("Unknown native model or mode")
        allowed_nodes = ((1, 2, 4, 6, 7, 8, 10)
                         if self.mode == 'train' and (self.model == 'vpp2' or
                             self.model == 'openwam' and self.engine in
                             (OPENWAM_ZERO_ENGINES[0], OPENWAM_ZERO_ENGINES[2]))
                         else (1, 2))
        if self.nodes not in allowed_nodes:
            raise ValueError("Only approved 1x8 and 2x8 topologies")
        if min(self.batch_size, self.workers, self.measured) < 1 or self.warmup < 0:
            raise ValueError("Batch, workers and measured must be positive; warmup must be nonnegative")
        if self.grad_accumulation != 1:
            raise ValueError("Native accumulation=1; change requires a new approved workload")
        if self.mode == "inference" and self.batch_size != 1:
            raise ValueError("Native inference is exactly batch1")
        if self.inference_steps != 10:
            raise ValueError("The agreed native action denoising workload is ten steps")
        allowed = {"torch_ddp_fp32_master", "deepspeed_stage0_full_replica", "deepspeed_zero3_no_offload", "native_inference", "unsupported_model_native_adamw_ema"}
        allowed.update(PROFILE_ZERO_ENGINES)
        if self.engine not in allowed:
            raise ValueError("Unknown/unapproved engine")
        if self.engine in NATIVE_ZERO_ENGINES.values() and self.engine != NATIVE_ZERO_ENGINES.get(self.model):
            raise ValueError("Native ZeRO stage belongs to a different model")
        if self.engine in NATIVE_ZERO_ENGINES.values():
            object.__setattr__(self, 'precision', 'native_Accelerate_DeepSpeed_BF16_with_FP32_optimizer_shards')
        if self.engine == VPP2_ZERO3_ENGINE:
            if self.model != 'vpp2' or self.mode != 'train':
                raise ValueError('Adapted ZeRO-3 is VPP2 joint training only')
            object.__setattr__(self, 'precision', 'native_bf16_with_native_explicit_exceptions_FP32_zero3_shards')
        if self.engine in UNSUPPORTED_MODEL_ZERO_ENGINES:
            if self.model != 'unsupported_model' or self.mode != 'train':
                raise ValueError('UNSUPPORTED_MODEL ZeRO-3 is training only')
            stage = UNSUPPORTED_MODEL_ZERO_ENGINES.index(self.engine) + 1
            object.__setattr__(self, 'precision', f'native_BF16_compute_FP32_parameters_AdamW_EMA_zero{stage}_shards')
        if self.engine in PROFILE_ZERO_ENGINES and self.engine not in MODEL_ZERO_ENGINES[self.model]:
            raise ValueError('ZeRO engine belongs to a different model')
        if self.model in ('motus', 'openwam') and self.engine in MODEL_ZERO_ENGINES[self.model]:
            stage = MODEL_ZERO_ENGINES[self.model].index(self.engine) + 1
            object.__setattr__(self, 'precision', f'native_Accelerate_DeepSpeed_BF16_with_FP32_optimizer_zero{stage}_shards')
        if self.engine == VPP2_ZERO2_ENGINE:
            object.__setattr__(self, 'precision', 'native_bf16_with_native_explicit_exceptions_zero2_shards')
        if (self.mode == "inference") != (self.engine == "native_inference"):
            raise ValueError("Inference cannot silently use partitioned training engines")
        if (self.model == 'unsupported_model' and self.mode == 'train' and self.engine not in {'unsupported_model_native_adamw_ema', *UNSUPPORTED_MODEL_ZERO_ENGINES}) or (self.model != 'unsupported_model' and self.engine == 'unsupported_model_native_adamw_ema'):
            raise ValueError('UNSUPPORTED_MODEL training requires its native FP32 AdamW plus EMA engine')

    @property
    def world_size(self):
        return self.nodes * 8

    @property
    def total(self):
        return self.warmup + self.measured

    @property
    def global_batch(self):
        return self.world_size * self.batch_size

    def metadata(self):
        return {**asdict(self), "label": LABELS[self.model], "world_size": self.world_size,
                "global_batch": self.global_batch, "git_commit": MODEL_REVISIONS[self.model],
                "timing_contract": "qwen_unsupported_legacy_native_window_v1", "random_checkpoint": True}


def validate_rows(rows, ranks, warmup, total, *, mode="train"):
    unit = "step" if mode == "train" else "request"
    expected = Counter((r, s) for r in ranks for s in range(warmup, total))
    observed = Counter((int(row["rank"]), int(row[unit])) for row in rows)
    if observed != expected:
        raise ValueError(f"Missing/duplicate/unexpected rank-{unit} coverage")


def validate_workers(workers, ranks, count):
    if Counter((int(w["rank"]), int(w["worker"])) for w in workers) != Counter(
            (r, w) for r in ranks for w in range(count)):
        raise ValueError("Missing/duplicate/unexpected single-worker evidence")


def validate_node_metadata(metas):
    keys = ("model", "git_commit", "seed", "workload_sha256", "checkpoint_manifest_sha256",
            "replay_plan_sha256", "model_config_sha256", "world_size", "node_count",
            "parallel_mode", "optimizer_config", "batch_size_per_rank", "num_workers_per_rank",
            "steps", "warmup_steps", "precision", "data_work_scope")
    if metas[0].get('model_key') == 'minimax_h3':
        # Random H3 has an initialization identity, never a fictitious saved
        # checkpoint. Both nodes still must have the exact same inputs/config.
        keys = ('model', 'git_commit', 'seed', 'initialization_identity', 'data_cache_identity',
                'model_config_sha256', 'world_size', 'node_count', 'parallel_mode',
                'batch_size_per_rank', 'num_workers_per_rank', 'steps', 'warmup_steps',
                'precision', 'data_work_scope', 'native_zero_stage', 'parameter_partition_placement')
    if metas[0].get('parallel_mode') in PROFILE_ZERO_ENGINES:
        keys += ('native_zero_stage', 'native_config_sha256', 'native_DeepSpeed_dtype_conversion',
                 'native_training_workload', 'flops_replay_engine')
    if metas[0].get('parallel_mode') in {VPP2_ZERO3_ENGINE, UNSUPPORTED_MODEL_ZERO3_ENGINE}:
        keys += ('zero3_adapter_contract', 'zero3_config_sha256', 'zero3_parameter_layout_sha256')
    for key in ('motus_zero_adapter_contract', 'openwam_zero_adapter_contract', 'vpp2_zero12_adapter_contract'):
        if key in metas[0]:
            keys += (key, 'zero_config_sha256', 'zero_parameter_layout_sha256')
    for key in ('zero_runtime', 'deepspeed_runtime'):
        if key in metas[0]:
            keys += (key,)
    for other in metas[1:]:
        for key in keys:
            if key not in metas[0] or other.get(key) != metas[0][key]:
                raise ValueError(f"Node configuration differs or is absent: {key}")

