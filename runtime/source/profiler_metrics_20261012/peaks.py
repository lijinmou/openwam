"""Published dense peaks plus explicitly authorized, labeled references.

H100 manufacturer's starred BF16 figures are sparsity-enabled; dense is half.
PRO5000 72GB has a user-approved 258 TFLOPS reference, not manufacturer-verified.
H20 96GB uses user-approved public-paper BF16/FP32 references, not manufacturer-verified.
Other unapproved estimates and measured GEMM substitutions remain rejected.
"""
import json
import os
from pathlib import Path
from urllib.parse import urlparse

from .mfu import (TheoreticalPeak, PRO5000_REFERENCE_BASIS,
                  PRO5000_REFERENCE_POLICY, approved_pro5000_reference,
                  H20_REFERENCE_BASIS, H20_REFERENCE_POLICY, H20_REFERENCE_NOTE,
                  H20_PAPER_PEAKS, approved_h20_reference)

H100_SOURCE='https://www.nvidia.com/en-eu/data-center/h100/'
RTX5090_SOURCE='https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf'
PRO5000_SOURCE='https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/professional-desktop-gpus/rtx-pro-5000-blackwell/workstation-datasheet-blackwell-rtx-pro-5000-gtc25-spring-nvidia-3658700.pdf'
PRO_ARCH_SOURCE='https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/pdf/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1_1.pdf'
OFFICIAL_PEAKS={
    # Deliberately exact device labels; queue names are never consulted.
    'NVIDIA H100 SXM':{'bf16':989.5e12,'fp32':67e12,'source':H100_SOURCE},
    'NVIDIA H100 80GB HBM3':{'bf16':989.5e12,'fp32':67e12,'source':H100_SOURCE},
    'NVIDIA H100 NVL':{'bf16':835.5e12,'fp32':60e12,'source':H100_SOURCE},
    'NVIDIA GeForce RTX 5090':{'bf16':209.5e12,'fp32':104.8e12,'source':RTX5090_SOURCE,
        'provenance':{'table':'Appendix A Table 3, p47','accumulation':'FP32','sparsity':False}},
    'NVIDIA L20Z':{'bf16':989.5e12,'fp32':67e12,'source':H100_SOURCE,
        'provenance':{'reported_device':'NVIDIA L20Z','peak_reference_device':'NVIDIA H100 SXM 80GB',
            'selection':'explicit_user_authorized_H100_reference',
            'manufacturer_SKU_equivalence_claimed':False}},
    'NVIDIA RTX PRO 5000 72GB Blackwell':{'fp32':65e12,'source':PRO5000_SOURCE,
        'provenance':{'table':'Specifications, Single-Precision Performance, p3',
                      'manufacturer_direct_value_claimed':True,'sparsity':False}},
}
USER_REFERENCE_PEAKS={
    'NVIDIA H20':{
        **{precision: value[0] for precision, value in H20_PAPER_PEAKS.items()},
        'sources':{precision: value[1] for precision, value in H20_PAPER_PEAKS.items()},
        'dense':True, 'basis':H20_REFERENCE_BASIS,
        'provenance':{'selection':H20_REFERENCE_POLICY,
            'manufacturer_direct_value_claimed':False,
            'reference_device':'H20 96GB', 'sparsity':False,
            'reference_note':H20_REFERENCE_NOTE,
            'precision_tables':{precision:value[2] for precision,value in H20_PAPER_PEAKS.items()},
            'BF16_cross_reference':'https://arxiv.org/html/2504.02263v1#S4.T3'}},
    'NVIDIA RTX PRO 5000 72GB Blackwell':{
        'bf16':258e12, 'source':PRO5000_SOURCE, 'dense':True,
        'basis':PRO5000_REFERENCE_BASIS,
        'provenance':{'selection':PRO5000_REFERENCE_POLICY,
            'manufacturer_direct_value_claimed':False,
            'derivation':'2064 FP4 sparse TOPS / 2 sparsity / 4 precision ratio = 258 BF16 dense TFLOPS',
            'architecture_ratio_source':PRO_ARCH_SOURCE,
            'accumulation':'FP32', 'sparsity':False,
            'reference_note':'用户指定推导参考值，不冒充厂家直接公布或实测 GEMM 峰值'}},
}


def peak_for_scope(scope,gpu_name,precision,*,overrides=None):
    record=(overrides or {}).get(gpu_name)
    if record is None:
        # PRO5000 has a published FP32 value and a separately approved BF16
        # reference. Selecting one precision must not shadow the other.
        record=next((r for r in (OFFICIAL_PEAKS.get(gpu_name),USER_REFERENCE_PEAKS.get(gpu_name))
                     if r is not None and precision in r),None)
    if not record:
        return TheoreticalPeak(scope.gpu_uuid,scope.node_id,None,precision,'',verified_theoretical=False)
    source=record.get('sources',{}).get(precision,record.get('source',''))
    basis=record.get('basis','published_theoretical')
    if basis == H20_REFERENCE_BASIS:
        peak=TheoreticalPeak(scope.gpu_uuid,scope.node_id,record.get(precision),precision,source,
            dense=record.get('dense',True),verified_theoretical=False,basis=basis,
            provenance={'reported_device':gpu_name,**record.get('provenance',{})})
        if not approved_h20_reference(peak):
            raise ValueError('unapproved_public_paper_GPU_peak_reference')
        return peak
    hostname=urlparse(source).hostname or ''
    if not (hostname=='nvidia.com' or hostname.endswith('.nvidia.com')):
        raise ValueError('unapproved_non_manufacturer_GPU_peak_source')
    value=record.get(precision)
    if basis == PRO5000_REFERENCE_BASIS:
        peak=TheoreticalPeak(scope.gpu_uuid,scope.node_id,value,precision,source,
            dense=record.get('dense',True),verified_theoretical=False,basis=basis,
            provenance={'reported_device':gpu_name,**record.get('provenance',{})})
        if value is None:
            return peak
        if not approved_pro5000_reference(peak):
            raise ValueError('unapproved_derived_GPU_peak_reference')
        return peak
    if basis!='published_theoretical' or record.get('dense',True) is not True:
        raise ValueError('GPU_peak_must_be_published_dense_not_sparse_or_measured')
    return TheoreticalPeak(scope.gpu_uuid,scope.node_id,value,precision,source,
                           verified_theoretical=value is not None,
                           provenance={'reported_device':gpu_name,**record.get('provenance',{})})


def configured_peak_overrides():
    path=os.environ.get('PROFILER_THEORETICAL_PEAKS_JSON')
    return json.loads(Path(path).read_text()) if path else {}
