"""Standard theoretical-peak MFU. No GPU-Util/GEMM-ceiling substitutions."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import math

from .contract import MeasurementWindow, MetricResult, finite_number, nonnegative_integer

BF16_REFERENCE_POLICY = "user_approved_mixed_precision_BF16_reference_v1"
BF16_REFERENCE_NOTE = "混合精度，BF16 非稀疏理论峰值参考；不代表所有运算均为 BF16"
UNSUPPORTED_LEGACY_FP32_REFERENCE_POLICY = "user_approved_UNSUPPORTED_LEGACY_inference_FP32_reference_20261013"
UNSUPPORTED_LEGACY_FP32_REFERENCE_NOTE = "UNSUPPORTED_LEGACY 推理：FP32 理论峰值参考，含 TF32 算子；FP32 输入不代表所有算子均为纯 FP32 指令，模型精度未改变"
PRO5000_REFERENCE_BASIS = "user_authorized_derived_theoretical"
PRO5000_REFERENCE_POLICY = "user_approved_PRO5000_72GB_BF16_258_TFLOPS_20261013"
PRO5000_REFERENCE_NOTE = "PRO5000 单卡 BF16 非稀疏峰值采用用户指定的 258 TFLOPS 推导参考，非该型号厂家直接公布值"
H20_REFERENCE_BASIS = "user_authorized_public_paper_theoretical"
H20_REFERENCE_POLICY = "user_approved_H20_96GB_BF16_148_FP32_44_20261013"
H20_REFERENCE_NOTE = "H20 96GB：公开论文峰值参考，单卡 BF16 非稀疏 148 TFLOPS、FP32 44 TFLOPS；非 NVIDIA 官方规格表核实值"
H20_PAPER_PEAKS = {
    "bf16": (148e12, "https://arxiv.org/html/2605.15250v1#S4.T1", "Table 1: dense BF16, no 2:4 sparsity"),
    "fp32": (44e12, "https://arxiv.org/html/2510.11636v1#S4.T2", "Table II: H20 96G, FP32 Performance"),
}


def approved_h20_reference(peak):
    reference = H20_PAPER_PEAKS.get(peak.compute_precision)
    return (reference is not None and peak.basis == H20_REFERENCE_BASIS
            and not peak.verified_theoretical and peak.dense
            and (peak.flops_per_second, peak.source) == reference[:2]
            and peak.provenance.get("reported_device") == "NVIDIA H20"
            and peak.provenance.get("selection") == H20_REFERENCE_POLICY
            and peak.provenance.get("manufacturer_direct_value_claimed") is False)


def approved_pro5000_reference(peak):
    """Narrow explicit exception, not permission to substitute arbitrary estimates."""
    return (peak.basis == PRO5000_REFERENCE_BASIS and not peak.verified_theoretical
            and peak.compute_precision == "bf16" and peak.dense
            and peak.flops_per_second == 258e12
            and peak.provenance.get("reported_device") == "NVIDIA RTX PRO 5000 72GB Blackwell"
            and peak.provenance.get("selection") == PRO5000_REFERENCE_POLICY
            and peak.provenance.get("manufacturer_direct_value_claimed") is False)


@dataclass(frozen=True)
class ModelWork:
    """Once per LOGICAL sample/replica unit, never repeated per pipeline GPU.

    Count necessary shape-based model forward/backward (or full inference).
    Fixed dense padding that actually participates is declared in shape evidence.
    Mandatory coverage/completeness prevents a 6*parameter-count placeholder
    from being silently published for a partially frozen multimodal graph.
    """
    logical_work_id: str
    unit_index: int
    required_model_flops: float
    compute_precision: str
    shape_evidence: dict
    count_method: str
    graph_coverage_complete: bool
    excludes_recomputation: bool = True
    excludes_optimizer_ema_communication: bool = True
    mfu_reference_precision: str | None = None
    mfu_reference_policy: str | None = None
    precision_grouped_flops: dict = field(default_factory=dict)

    def __post_init__(self):
        nonnegative_integer(self.unit_index, "logical unit index")
        if not self.logical_work_id or not self.count_method or not self.shape_evidence:
            raise ValueError("logical model work/shape/count-method evidence is required")
        if not isinstance(self.compute_precision, str) or not self.compute_precision:
            raise ValueError("model compute precision is required")
        if finite_number(self.required_model_flops, "model FLOPs") < 0:
            raise ValueError("negative model FLOPs")


@dataclass(frozen=True)
class TheoreticalPeak:
    gpu_uuid: str
    node_id: str
    flops_per_second: float | None
    compute_precision: str
    source: str
    dense: bool = True
    verified_theoretical: bool = True
    basis: str = "published_theoretical"
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.flops_per_second is not None:
            finite_number(self.flops_per_second, "theoretical peak", positive=True)
        if not self.gpu_uuid or not self.node_id or not self.compute_precision:
            raise ValueError("physical GPU identity is required")


@dataclass(frozen=True)
class RankWindow:
    rank: int
    node_id: str
    window: MeasurementWindow
    covered_units: tuple[int, ...]
    alignment_evidence: dict = field(default_factory=dict)

    def __post_init__(self):
        nonnegative_integer(self.rank, "global rank")
        if not self.node_id:
            raise ValueError("rank node identity is required")

    @property
    def elapsed_ns(self):
        return self.window.duration_ns


def standard_mfu(work, peaks, rank_windows, *, expected_ranks, expected_physical_gpus,
                 expected_logical_work_by_unit, warmup_steps=40, measured_steps=200):
    """Rate for the entire continuous measured window, not a percentile ratio.

    T_ref=max(rank-local elapsed), using optimizer completion 39->239 for
    training or complete-request 40-start->239-end for inference. It is NOT
    sum(step-wise maxima), GPU active duration, or a cross-host clock difference.
    """
    work, peaks, windows = list(work), list(peaks), list(rank_windows)
    expected_ranks = set(expected_ranks)
    if not expected_ranks:
        raise ValueError("at least one expected rank is required")
    nonnegative_integer(expected_physical_gpus, "physical GPU count", positive=True)
    nonnegative_integer(warmup_steps, "warmup count")
    nonnegative_integer(measured_steps, "measured count", positive=True)
    expected_units = set(range(warmup_steps, warmup_steps+measured_steps))
    ranks = [w.rank for w in windows]
    if len(ranks) != len(set(ranks)) or set(ranks) != set(expected_ranks):
        raise ValueError("rank window coverage incomplete/duplicate")
    if len({item.window.boundary_kind for item in windows}) != 1:
        raise ValueError("rank windows mix training/update and inference/request boundaries")
    for item in windows:
        if (len(item.covered_units) != measured_steps or set(item.covered_units) != expected_units
            or item.window.warmup_steps != warmup_steps or item.window.measured_steps != measured_steps):
            raise ValueError("measurement unit coverage/contract mismatch")
        # A trace may use its own clock domain, but its node must be attested.
        if not item.window.clock_domain.startswith(item.node_id+":"):
            raise ValueError("rank elapsed clock belongs to another node")
        if item.window.boundary_kind not in {"gpu_optimizer_completion", "complete_request"}:
            raise ValueError("MFU requires complete optimizer/update or request boundaries")
        bounds = item.window.boundary_evidence
        start_key = "start_completed_unit" if item.window.boundary_kind == "gpu_optimizer_completion" else "start_unit"
        start_unit = warmup_steps-1 if item.window.boundary_kind == "gpu_optimizer_completion" else warmup_steps
        if bounds.get(start_key) != start_unit or bounds.get("end_completed_unit") != warmup_steps+measured_steps-1:
            raise ValueError("measurement anchors do not identify the exact warmup/measurement boundary")
    if not work or {w.unit_index for w in work} != expected_units:
        raise ValueError("model work does not cover every measured unit")
    identities = [w.logical_work_id for w in work]
    if len(set(identities)) != len(identities):
        raise ValueError("logical FLOPs duplicated (possibly once per pipeline GPU)")
    by_unit = {}
    for record in work:
        by_unit.setdefault(record.unit_index, set()).add(record.logical_work_id)
    if (set(expected_logical_work_by_unit) != expected_units or
        any(by_unit.get(unit) != set(expected_logical_work_by_unit[unit]) for unit in expected_units)):
        raise ValueError("logical sample/replica FLOPs coverage is incomplete")
    if any(not w.graph_coverage_complete or not w.excludes_recomputation
           or not w.excludes_optimizer_ema_communication for w in work):
        return MetricResult(None, "%", "necessary_model_FLOPs_unverified")
    precisions = {w.compute_precision for w in work}
    policies = {(w.mfu_reference_precision, w.mfu_reference_policy) for w in work}
    mixed_reference = policies == {("bf16", BF16_REFERENCE_POLICY)}
    fp32_reference = policies == {("fp32", UNSUPPORTED_LEGACY_FP32_REFERENCE_POLICY)}
    if policies != {(None, None)} and not (mixed_reference or fp32_reference):
        return MetricResult(None, "%", "inconsistent_or_unapproved_MFU_reference_policy")
    if mixed_reference or fp32_reference:
        for w in work:
            groups = w.precision_grouped_flops
            native_reference = (mixed_reference and w.compute_precision == "mixed_native_bf16_reference"
                                and w.shape_evidence.get("model") in {"motus", "openwam", "vpp2", "unsupported_model"}
                                and w.count_method == "actual_operator_replay_v1"
                                and w.shape_evidence.get("outside_measured_window") is True)
            expected_groups = {"FP32_input_matrix_flops_TF32_execution_not_claimed",
                               "BF16_matrix_flops", "matrix_precision_unverified_flops"}
            if native_reference:
                expected_groups.add("FP16_matrix_flops")
            if ((not native_reference and w.compute_precision != ("fp32_input" if fp32_reference else "mixed_bf16_fp32_input")) or
                set(groups) != expected_groups or
                any(not math.isfinite(v) or v < 0 for v in groups.values()) or
                groups["matrix_precision_unverified_flops"] != 0 or
                not math.isclose(math.fsum(groups.values()), w.required_model_flops, rel_tol=1e-12)):
                return MetricResult(None, "%", "mixed_precision_FLOPs_evidence_unverified")
            if fp32_reference and (groups["BF16_matrix_flops"] != 0 or
                    w.shape_evidence.get("model") != "unsupported_legacy_unsupported_model" or
                    w.shape_evidence.get("training") is not False or
                    any(win.window.boundary_kind != "complete_request" for win in windows)):
                return MetricResult(None, "%", "UNSUPPORTED_LEGACY_FP32_reference_requires_native_FP32_inference")
        reference_precisions = {"fp32" if fp32_reference else "bf16"}
    elif len(precisions) != 1:
        return MetricResult(None, "%", "mixed_model_precision_requires_explicit_capacity_accounting")
    else:
        reference_precisions = precisions
    gpu_keys = [(p.node_id, p.gpu_uuid) for p in peaks]
    if (len(peaks) != expected_physical_gpus or len(set(gpu_keys)) != len(peaks)
        or len({p.gpu_uuid for p in peaks}) != len(peaks)):
        raise ValueError("physical GPU peak coverage incomplete/duplicate")
    if {p.node_id for p in peaks} != {item.node_id for item in windows}:
        raise ValueError("physical GPU peak nodes and rank window nodes do not match")
    def acceptable_peak(p):
        return (p.flops_per_second is not None and p.source and p.dense
                and p.compute_precision in reference_precisions
                and ((p.verified_theoretical and p.basis == "published_theoretical")
                     or approved_pro5000_reference(p) or approved_h20_reference(p)))
    if any(not acceptable_peak(p) for p in peaks):
        return MetricResult(None, "%", "matching_verified_dense_theoretical_peak_unknown",
                            {"unknown_or_mismatched_devices": [asdict(p) for p in peaks
                              if not acceptable_peak(p)]})
    elapsed_ns = max(w.elapsed_ns for w in windows)
    theoretical_per_second = math.fsum(p.flops_per_second for p in peaks)
    required_flops = math.fsum(w.required_model_flops for w in work)
    result = 100*required_flops/(theoretical_per_second*elapsed_ns/1e9)
    evidence = {"required_model_flops": required_flops,
        "theoretical_dense_flops_per_second": theoretical_per_second,
        "continuous_window_reference_ns": elapsed_ns,
        "rank_elapsed_ns": {str(w.rank): w.elapsed_ns for w in windows},
        "boundary_kinds": sorted({w.window.boundary_kind for w in windows}),
        "wall_definition": "maximum_rank_local_continuous_measured_elapsed",
        "global_min_start_to_max_end_wall_is_not_claimed": True,
        "alignment_evidence": {str(w.rank): w.alignment_evidence for w in windows},
        "measured_units": measured_steps, "warmup_units_excluded": warmup_steps,
        "physical_GPU_count": len(peaks), "logical_work_count": len(work),
        "model_count_methods": sorted({w.count_method for w in work}),
        "numerator_excludes_recompute_optimizer_ema_communication": True,
        "not_GPU_utilization_or_SM_occupancy": True,
        "actual_model_compute_precisions": sorted(precisions),
        "peak_reference_precisions": sorted(reference_precisions),
        "mfu_reference_policy": (UNSUPPORTED_LEGACY_FP32_REFERENCE_POLICY if fp32_reference else
                                 BF16_REFERENCE_POLICY if mixed_reference else "matching_precision"),
        "precision_note": "；".join(note for note in (
            UNSUPPORTED_LEGACY_FP32_REFERENCE_NOTE if fp32_reference else "",
            BF16_REFERENCE_NOTE if mixed_reference else "",
            PRO5000_REFERENCE_NOTE if any(approved_pro5000_reference(p) for p in peaks) else "",
            H20_REFERENCE_NOTE if any(approved_h20_reference(p) for p in peaks) else "") if note),
        "peak_reference_bases": sorted({p.basis for p in peaks}),
        "precision_grouped_flops": {key: math.fsum(w.precision_grouped_flops.get(key, 0) for w in work)
                                   for key in sorted({k for w in work for k in w.precision_grouped_flops})},
        "physical_GPU_peaks": [asdict(p) for p in peaks]}
    if fp32_reference:
        # This is an explicitly labeled FP32-reference normalization. TF32
        # acceleration can exceed the FP32 CUDA-core ceiling; do not clamp it
        # or call that evidence alone a broken FLOP/time contract.
        evidence["FP32_reference_may_exceed_100_with_TF32"] = True
    if not math.isfinite(result) or (result > 100.000001 and not fp32_reference):
        # Keep the evidence; do not conceal a wrong FLOP/peak/time contract by
        # silently clamping an impossible MFU to 100%.
        return MetricResult(None, "%", "MFU_above_theoretical_capacity_check_contract", evidence)
    return MetricResult(result, "%", evidence=evidence)
