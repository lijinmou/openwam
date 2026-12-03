"""Additive postprocessing for existing profilers; latency/timeline untouched."""
from __future__ import annotations

from dataclasses import asdict
import csv
import json
from pathlib import Path
import sqlite3

from .clock import ClockAnchor, ClockMapping
from .contract import DeviceScope, MeasurementWindow, MetricResult, SeriesBin
from .intervals import KernelEvent, cuda_compute_activity, fleet_cuda_compute_activity
from .nvml_monitor import UtilSample
from .runtime import normalized_cuda_uuid
from .series import GpuUtilSeries, fleet_gpu_util, gpu_util_series
from .model_flops import qwen_work
from .mfu import ModelWork, RankWindow, TheoreticalPeak, standard_mfu
from .peaks import configured_peak_overrides, peak_for_scope

OVERALL_COLUMNS = (('mfu_pct','标准 MFU（总体 %）'),
                   ('gpu_util_pct','GPU 利用率（总体 %）'),
                   ('cuda_compute_active_pct','CUDA 计算活跃率（总体 %）'))


def trace_uuid_mapping(sqlite_path):
    """Map (OS pid, process-local CUDA ordinal) to the physical GPU UUID.

    TARGET_INFO_GPU.id is NOT CUPTI kernel.deviceId. Nsight records the
    process-specific bridge in TARGET_INFO_CUDA_DEVICE(gpuId,cudaId,pid).
    CUDA_VISIBLE_DEVICES can give every rank a different ordinal mapping.
    """
    if sqlite_path is None:
        return {}
    physical={};result={}
    with sqlite3.connect(f"file:{Path(sqlite_path)}?mode=ro",uri=True) as database:
        names=[r[0] for r in database.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for name in names:
            if not name.startswith('TARGET_INFO_') or not ('GPU' in name or 'CUDA_DEVICE' in name):
                continue
            columns={r[1].lower():r[1] for r in database.execute(f'PRAGMA table_info("{name}")')}
            uuid_column=columns.get('uuid') or columns.get('deviceuuid')
            id_column=columns.get('deviceid') or columns.get('cudadeviceid') or columns.get('id')
            if uuid_column is None or id_column is None:
                continue
            for device_id,raw in database.execute(f'SELECT "{id_column}","{uuid_column}" FROM "{name}"'):
                try:
                    uuid=normalized_cuda_uuid(raw)
                    device_id=int(device_id)
                except (ValueError,TypeError,UnicodeError):
                    continue
                if device_id in physical and physical[device_id] != uuid:
                    raise ValueError('conflicting_Nsight_physical_UUID_mapping')
                physical[device_id]=uuid
        if 'TARGET_INFO_CUDA_DEVICE' in names:
            columns={r[1].lower():r[1] for r in database.execute('PRAGMA table_info(TARGET_INFO_CUDA_DEVICE)')}
            if {'gpuid','cudaid','pid'} <= set(columns):
                for gpu,cuda,pid in database.execute('SELECT gpuId,cudaId,pid FROM TARGET_INFO_CUDA_DEVICE'):
                    if gpu not in physical:
                        continue
                    key=(int(pid),int(cuda));uuid=physical[gpu]
                    if key in result and result[key] != uuid:
                        raise ValueError('conflicting_Nsight_process_CUDA_UUID_mapping')
                    result[key]=uuid
    return result


def _nsight_os_pid(global_pid):
    """Nsight globalPid packs VM ID above 48 bits and OS pid in bits 24..47."""
    if global_pid is None:
        return None
    return (int(global_pid) >> 24) & ((1 << 24)-1)


def _scope(record):
    return DeviceScope(**{k:record[k] for k in DeviceScope.__dataclass_fields__})


def _window(rank,trace,output,metadata,node_id,offset,*,inference=False,pair=False):
    warmup=int(metadata.get('warmup_steps',metadata.get('warmup_requests',40)))
    total=int(metadata.get('steps',metadata.get('total_requests',240)))
    if inference or pair:
        host=[json.loads(line) for line in (output/f'main_r{rank}.jsonl').read_text().splitlines() if line]
        steps={r['step']:r for r in host if r['phase']=='cpu_step'}
        if not set(range(warmup,total)) <= set(steps):
            raise ValueError('incomplete_request_or_update_window')
        start,end=steps[warmup]['start_ns'],steps[total-1]['end_ns']
        boundary='complete_request' if inference else 'closed_loop_complete_update'
        evidence={'start_unit':warmup,'end_completed_unit':total-1}
    else:
        from .postprocess import captured_start_boundary
        initial_boundary = captured_start_boundary(trace, rank, warmup, metadata)
        ends={}
        for event in trace['gpu_events'].get(rank,[]):
            if event['category']=='optimizer' and isinstance(event.get('step'),int):
                ends[event['step']]=max(ends.get(event['step'],0),event['end'])
        if not set(range(warmup if initial_boundary is not None else warmup-1,total)) <= set(ends):
            raise ValueError('incomplete_GPU_optimizer_completion_window')
        start,end=(initial_boundary if initial_boundary is not None else ends[warmup-1])-offset,ends[total-1]-offset
        boundary='post_warmup_capture_start_to_optimizer_completion' if initial_boundary is not None else 'gpu_optimizer_completion'
        evidence=({'start_unit':warmup,'end_completed_unit':total-1,
                   'start_source':'recorded_first_measured_cpu_step_NVTX_after_warmup_drain'}
                  if initial_boundary is not None else
                  {'start_completed_unit':warmup-1,'end_completed_unit':total-1})
    return MeasurementWindow(start,end,f'{node_id}:monotonic_ns',boundary,warmup,total-warmup,
                             {**evidence,'Nsight_to_host_offset_ns':offset})


def _unavailable(reason):
    return asdict(MetricResult(None,'%',reason))


def _metadata_node_identity(metadata):
    """Use an explicitly recorded run node rank, never invent rank zero.

    Old captures have no metrics registration. Their run metadata can label an
    N/A report, but it is not a new physical-GPU/clock identity attestation.
    """
    rank=metadata.get('node_rank')
    if isinstance(rank,int) and not isinstance(rank,bool) and rank>=0:
        return f'node{rank}','run_metadata_node_rank'
    return None,'historical_capture_missing'


def _registered_node_identity(report):
    registrations=report.get('registrations',[])
    if not registrations:
        return None
    identities={r.get('node_id') for r in registrations}
    if len(identities)!=1:
        raise ValueError('inconsistent_registered_node_identity')
    node=next(iter(identities))
    if not isinstance(node,str) or not node or report.get('node_id')!=node:
        raise ValueError('invalid_registered_node_identity')
    return node


def _model_work(output,registration,window):
    spec_path=output/f"metrics_model_r{registration['rank']}.json"
    work_path=output/f"metrics_work_r{registration['rank']}.json"
    if not spec_path.is_file() or not work_path.is_file():
        return [],[],['actual_model_shape_capture_missing']
    spec=json.loads(spec_path.read_text());records=json.loads(work_path.read_text())
    if spec is None:return [],[],['actual_model_spec_capture_missing']
    selected=[r for r in records if window.warmup_steps<=r['unit']<window.warmup_steps+window.measured_steps]
    expected=set(range(window.warmup_steps,window.warmup_steps+window.measured_steps))
    if len(selected)!=window.measured_steps or {r['unit'] for r in selected}!=expected:
        return [],[],['logical_model_work_unit_coverage_incomplete']
    work=[];audit=[];reasons=[]
    for record in selected:
        try:
            if record['model']=='qwen3':count=qwen_work(spec,record)
            elif record['model'] in {'motus','openwam','vpp2','unsupported_model'}:
                from model_benchmarks_20261012.adapters.operator_flops import operator_work
                count=operator_work(spec,record)
            else:raise ValueError('unsupported_model_FLOPs_graph')
            if count.get('MFU_unavailable_reason'):reasons.append(count['MFU_unavailable_reason'])
            logical=f"rank{registration['global_rank']}/unit{record['unit']}"
            work.append(ModelWork(logical,record['unit'],count['required_model_flops'],
                count['compute_precision'],count['shape_evidence'],count['count_method'],count['graph_coverage_complete'],
                mfu_reference_precision=count.get('mfu_reference_precision'),
                mfu_reference_policy=count.get('mfu_reference_policy'),
                precision_grouped_flops=count.get('precision_grouped_flops',{})))
            audit.append({'logical_work_id':logical,'unit':record['unit'],**count})
        except (ValueError,KeyError,TypeError) as exc:
            reasons.append(str(exc))
    return work,audit,sorted(set(reasons))


def _mfu_metric(work,peaks,windows,registrations,expected_gpu,reasons):
    if reasons:return MetricResult(None,'%',reasons[0],{'all_reasons':reasons})
    if not windows:return MetricResult(None,'%','continuous_rank_windows_missing')
    units=list(windows[0].covered_units)
    expected={unit:{f"rank{r['global_rank']}/unit{unit}" for r in registrations} for unit in units}
    try:
        return standard_mfu(work,peaks,windows,
            expected_ranks={r['global_rank'] for r in registrations},expected_physical_gpus=expected_gpu,
            expected_logical_work_by_unit=expected,warmup_steps=windows[0].window.warmup_steps,
            measured_steps=windows[0].window.measured_steps)
    except ValueError as exc:
        return MetricResult(None,'%',str(exc))


def _nvml_maps(raw):
    anchors=[ClockAnchor(**r) for r in raw.get('wall_clock_anchors',[])]
    if len(anchors)<2:
        return {}
    node=raw['node_id'];source=f'{node}:nvml_cpu_ns'
    # Native docs identify CPU microseconds, but actual epoch correspondence
    # still needs checking. Reject rather than guessing a wildly different era.
    native=[r['timestamp_ns'] for r in raw.get('samples',[]) if r['source']=='nvml_native']
    if native and not any(anchors[0].source_ns <= stamp <= anchors[-1].source_ns for stamp in native):
        return {}
    mapping=ClockMapping(node,source,anchors[0],anchors[-1])
    return {source:mapping}


def _write_report(output,report):
    output=Path(output)
    display_labels = dict(zip((k for k,_ in OVERALL_COLUMNS), publication_columns(report)['headers']))
    (output/'extended_metrics.json').write_text(json.dumps(report,indent=2))
    (output/'efficiency_publication_layout.json').write_text(json.dumps({
        **publication_columns(report),'append_only':True,'preserve_existing_columns_and_widths':True,
        'rows_per_experiment':2,'row_height_px':27,'overall_values_merge_rows':2,
        'original_timeline_image_unchanged':True},indent=2,ensure_ascii=False))
    with (output/'overall_metrics.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['metric','label','value_pct','reason','scope'])
        for key,label in OVERALL_COLUMNS:
            label = display_labels[key]
            metric=report['overall_metrics'][key]
            writer.writerow([key,label,metric['value'],metric.get('reason'),
                             metric.get('evidence',{}).get('scope','overall_measured_window')])
    if report.get('flop_audit'):
        with (output/'model_flops.csv').open('w',newline='') as stream:
            writer=csv.writer(stream)
            fields=('logical_work_id','unit','required_model_flops','compute_precision','count_method')
            writer.writerow(fields)
            writer.writerows([a[k] for k in fields] for a in report['flop_audit'])
    for name in ('summary.json','profile_summary.json'):
        path=output/name
        if path.exists():
            base=json.loads(path.read_text());base['overall_metrics']=report['overall_metrics']
            base['extended_metrics_evidence']='extended_metrics.json'
            # Stop advertising historical curves; leave their files untouched.
            base.pop('gpu_util_plot',None)
            path.write_text(json.dumps(base,indent=2,ensure_ascii=False))
    md=output/'summary.md'
    if md.exists():
        text=md.read_text().split('\n<!-- profiler-metrics-v1 -->')[0]
        text+='\n<!-- profiler-metrics-v1 -->\n\n## 总体效率与利用率（非 step P50/P95）\n\n'
        text+='| 指标 | 总体值 (%) | 不可用原因 |\n|---|---:|---|\n'
        for key,label in OVERALL_COLUMNS:
            label = display_labels[key]
            metric=report['overall_metrics'][key]
            value='N/A' if metric['value'] is None else f"{metric['value']:.3f}"
            text+=f"| {label} | {value} | {metric.get('reason') or ''} |\n"
        text+='\n完整证据见 extended_metrics.json；GPU-Util 驱动采样带覆盖/边界误差，不是 SM occupancy。\n'
        note=publication_columns(report)['MFU_precision_note']
        if note:text+=f'\nMFU 口径：{note}。\n'
        note=publication_columns(report)['GPUUtil_measurement_note']
        if note:text+=f'\nGPU 利用率口径：{note}。\n'
        md.write_text(text)


def process_node_metrics(output,trace,offsets,metadata,*,sqlite_path=None,inference=False,pair=False):
    """An efficiency capture error must not invalidate otherwise valid old latency.

    Pure metric APIs remain strict. The runner records an explicit N/A audit if
    additional evidence is unsupported/malformed, never fabricates new values.
    """
    try:
        return _process_node_metrics(output,trace,offsets,metadata,sqlite_path=sqlite_path,inference=inference,pair=pair)
    except (ValueError,KeyError,TypeError,OSError,sqlite3.Error) as exc:
        node_id,identity_source=_metadata_node_identity(metadata)
        report={'schema':'profiler-metrics-v1','scope':'node_local_not_global_for_multinode',
            'node_id':node_id,'node_identity_source':identity_source,'registrations':[],
            'devices':[],'rank_windows':[],
            'overall_metrics':{key:_unavailable('efficiency_evidence_invalid: '+str(exc)) for key,_ in OVERALL_COLUMNS},
            'capture_error_type':type(exc).__name__,'legacy_latency_and_10step_timeline_changed':False}
        _write_report(output,report)
        return report


def _process_node_metrics(output,trace,offsets,metadata,*,sqlite_path=None,inference=False,pair=False):
    output=Path(output)
    registrations=[json.loads(p.read_text()) for p in sorted(output.glob('metrics_identity_r*.json'))]
    if not registrations:
        node_id,identity_source=_metadata_node_identity(metadata)
        report={'schema':'profiler-metrics-v1','scope':'node_local_not_global_for_multinode',
            'node_id':node_id,'node_identity_source':identity_source,'registrations':[],
            'devices':[],'rank_windows':[],
            'overall_metrics':{key:_unavailable('historical_capture_missing') for key,_ in OVERALL_COLUMNS},
            'legacy_latency_and_10step_timeline_changed':False}
        _write_report(output,report)
        return report
    raw_path=output/'metrics_nvml/gpu_util_nvml.json'
    raw=json.loads(raw_path.read_text()) if raw_path.exists() else {}
    if raw:
        # Small timestamp/value evidence is durable; not the huge Nsight trace.
        (output/'gpu_util_samples.json').write_text(json.dumps(raw))
    maps={};map_error=None
    try:
        maps=_nvml_maps(raw)
    except ValueError as exc:
        map_error=str(exc)
    nvml_samples=[UtilSample(**r) for r in raw.get('samples',[])]
    trace_uuids=trace_uuid_mapping(sqlite_path) if registrations else {}
    devices=[];util_views=[];cuda_views=[];rank_windows=[];model_work=[];flop_audit=[];mfu_reasons=[];peaks=[]
    peak_overrides=configured_peak_overrides()
    for registration in registrations:
        rank,node=registration['rank'],registration['node_id']
        records=registration.get('scopes',[])
        try:
            offset=offsets[rank]
            win=_window(rank,trace,output,metadata,node,offset,inference=inference,pair=pair)
            # MFU's approved optimizer-completion boundary is separate from a
            # legacy pair runner's synchronized CPU-step wall boundary.
            mfu_window=_window(rank,trace,output,metadata,node,offset,inference=inference,pair=False)
            rank_windows.append({'rank':registration['global_rank'],'node_id':node,
                'window':asdict(mfu_window),'covered_units':list(range(win.warmup_steps,win.warmup_steps+win.measured_steps)),
                'alignment_evidence':{'source':('CUPTI_CLOCK_MONOTONIC_with_direct_host_spans'
                    if trace.get('host_phase_source') == 'buffered_monotonic_host_spans'
                    else 'existing_Nsight_NVTX_host_alignment'),'offset_ns':offset}})
            if metadata.get('mfu_sample_count'):
                work,audit,reasons=[],[],[]  # Three observations are NOT expanded into20 records.
            else:
                work,audit,reasons=_model_work(output,registration,mfu_window)
            model_work.extend(work);flop_audit.extend(audit);mfu_reasons.extend(reasons)
        except (KeyError,ValueError,OSError) as exc:
            devices.append({'rank':rank,'reason':str(exc),'registration':registration})
            continue
        all_events=trace['gpu_events'].get(rank,[]) if trace else []
        ids={e.get('device_id') for e in all_events if e.get('type')=='kernel' and e.get('device_id') is not None}
        pid=_nsight_os_pid(trace.get('rank_pid',{}).get(rank)) if trace else None
        process_uuids={device:uuid for (process,device),uuid in trace_uuids.items() if process==pid}
        for record in records:
            scope=_scope(record)
            precision=(metadata.get('mfu_reference_precision','bf16') if metadata.get('mfu_sample_count') else
                       (work[-1].mfu_reference_precision or work[-1].compute_precision) if work else 'unknown')
            peaks.append(peak_for_scope(scope,record.get('gpu_name',''),precision,overrides=peak_overrides))
            identity=raw.get('device_identity_verified',{}).get(scope.gpu_uuid,False)
            util=gpu_util_series(nvml_samples,scope,win,device_identity_verified=identity,
                clock_mappings=maps,exclusivity_records=raw.get('exclusivity'),
                require_exclusive=raw.get('gpu_util_scope','exclusive_device')!='device_wide',
                provenance=metadata.get('metrics_provenance','measured'))
            util_views.append(util)
            mapped_ids={d for d,u in process_uuids.items() if u==scope.gpu_uuid}
            mapping_source='Nsight_process_CUDA_UUID_metadata'
            if not process_uuids and len(records)==1 and len(ids)==1:
                # The SAME rank process proves its sole CUDA UUID. No physical
                # ordinal assumption is needed for the one-device path.
                mapped_ids=ids;mapping_source='attested_single_GPU_rank_process'
            complete=trace is not None and bool(mapped_ids & ids)
            # Stream wrappers, not another million-object copy of the trace.
            # Clip candidates to the continuous measured window before union.
            events=(KernelEvent(scope.gpu_uuid,e['start']-offset,e['end']-offset,win.clock_domain,
                e['type'],e['category']=='comm',e.get('name',''))
                for e in all_events if e.get('device_id') in mapped_ids
                and e['end']>win.start_ns+offset and e['start']<win.end_ns+offset)
            cuda=cuda_compute_activity(events,win,scope.gpu_uuid,trace_complete=complete)
            if not mapped_ids:
                cuda=MetricResult(None,'%', 'Nsight_physical_GPU_UUID_mapping_unavailable')
            # Active model ranks must not silently become a valid zero when a
            # schema/ordinal/clock mismatch filters out their compute kernels.
            if cuda.value == 0 and any(e.get('type')=='kernel' and e.get('category')!='comm'
                and e['end']>win.start_ns+offset and e['start']<win.end_ns+offset for e in all_events):
                cuda=MetricResult(None,'%', 'CUDA_zero_conflicts_with_rank_compute_trace',
                                  {'rank':rank,'process_pid':pid,'observed_cuda_ids':sorted(ids),
                                   'mapped_cuda_ids':sorted(mapped_ids)})
            cuda_views.append((scope,win,cuda))
            devices.append({'scope':asdict(scope),'window':asdict(win),'gpu_util':asdict(util),
                'cuda_compute_activity':asdict(cuda),'device_mapping_source':mapping_source,
                'device_mapping_evidence':{'process_pid':pid,'observed_cuda_ids':sorted(ids),
                                           'mapped_cuda_ids':sorted(mapped_ids)},
                'NVML_clock_error':map_error})
    expected=int(metadata.get('local_physical_gpus') or
        (8 if int(metadata.get('node_count',1))>1 else metadata.get('world_size',8)))
    if pair:
        expected=8
    # Actual local count is independently declared in per-rank registrations.
    if registrations:
        expected=registrations[0]['local_world_size']*(2 if pair else 1)
    if metadata.get('mfu_sample_count'):
        from model_benchmarks_20261012.adapters.flops_replay import timing_summary
        count = int(metadata['mfu_sample_count'])
        parts = [json.loads((output/f"timing_mfu_r{r['rank']}.json").read_text()) for r in registrations]
        sampled = timing_summary(parts, int(metadata['warmup_steps']),
                                 int(metadata['steps'])-int(metadata['warmup_steps']), count,
                                 allow_missing_peak=True)
        from model_benchmarks_20261012.adapters.operator_flops import operator_work
        for registration, part in zip(registrations, parts):
            if {normalized_cuda_uuid(part['gpu_uuid'])} != {r['gpu_uuid'] for r in registration['scopes']}:
                raise ValueError('Sampled FLOPs GPU does not match measured GPU')
            raw = json.loads((output/f"sampled_mfu_work_r{registration['rank']}.json").read_text())
            if [r['step'] for r in raw['work']] != sampled['mfu_sample_steps']:
                raise ValueError('Sampled FLOPs actual operator coverage missing')
            for index, row in enumerate(raw['work']):
                model_name = raw['model_spec'].get('model')
                audit = (qwen_work(raw['model_spec'], row['evidence']) if model_name == 'qwen3' else
                         operator_work(raw['model_spec'], row['evidence']))
                if audit['required_model_flops'] != part['sample_flops'][index]:
                    raise ValueError('Sampled FLOPs summary differs from operator evidence')
                flop_audit.append({'logical_work_id':f"rank{registration['global_rank']}/unit{row['step']}",
                                   'unit':row['step'], 'sampled':True, **audit})
        if len(rank_windows) != expected or len(peaks) != expected:
            raise ValueError('Sampled MFU needs all real20-step GPU windows and peaks')
        elapsed = max((r['window']['end_ns']-r['window']['start_ns'])/1e9 for r in rank_windows)
        peak_total = sum(p.flops_per_second for p in peaks) if all(p.flops_per_second is not None for p in peaks) else None
        value = (100*sampled['mean_sampled_flops_per_global_step']*sampled['measured']/peak_total/elapsed
                 if peak_total is not None else None)
        mfu = MetricResult(value, '%', reason='verified_theoretical_GPU_peak_unavailable' if value is None else None, evidence={
            'kind': 'sampled_MFU_estimate', 'sample_count_per_rank': count,
            'sample_steps': sampled['mfu_sample_steps'], 'normal_timed_steps': sampled['measured'],
            'normal_window_seconds': elapsed, 'FLOPs_hooks_inside_normal_window': False,
            'precision_note': '采样 MFU：前三步实际算子 FLOPs 均值 /20步连续窗口速度 /混合精度 BF16 参考峰值；非20步逐步 FLOPs 观测',
            'peak_reference_precisions': [metadata.get('mfu_reference_precision','bf16')], 'scope': 'sampled_FLOPs_over_full_measured_timing'})
    else:
        mfu=_mfu_metric(model_work,peaks,[RankWindow(**{**r,'window':MeasurementWindow(**r['window']),
            'covered_units':tuple(r['covered_units'])}) for r in rank_windows],registrations,expected,sorted(set(mfu_reasons)))
    overall={'mfu_pct':asdict(mfu),
        'gpu_util_pct':asdict(fleet_gpu_util(util_views,expected_physical_gpus=expected)),
        'cuda_compute_active_pct':asdict(fleet_cuda_compute_activity(cuda_views,expected_physical_gpus=expected))}
    report={'schema':'profiler-metrics-v1','scope':'node_local_not_global_for_multinode',
        'node_id':registrations[0]['node_id'],'node_identity_source':'metrics_identity_registration',
        'expected_physical_gpus':expected,'devices':devices,'rank_windows':rank_windows,
        'model_work':[asdict(w) for w in model_work],'flop_audit':flop_audit,'mfu_reasons':sorted(set(mfu_reasons)),
        'theoretical_peaks':[asdict(p) for p in peaks],
        'overall_metrics':overall,'registrations':registrations,
        'legacy_latency_and_10step_timeline_changed':False}
    _write_report(output,report)
    return report


def _restore_util(record):
    record=dict(record);record['scope']=DeviceScope(**record['scope'])
    record['window']=MeasurementWindow(**record['window'])
    record['bins']=[SeriesBin(**b) for b in record['bins']]
    record['mean']=MetricResult(**record['mean'])
    record['exposures']=[tuple(e) for e in record['exposures']]
    return GpuUtilSeries(**record)


def merge_sampled_mfu(reports, peaks, windows, registrations, expected):
    """Aggregate the existing three observations; never replay/expand20 units."""
    import math
    infos=[r['overall_metrics']['mfu_pct']['evidence'] for r in reports]
    first=infos[0]
    for info in infos:
        if any(info[k]!=first[k] for k in ('sample_count_per_rank','sample_steps','normal_timed_steps','peak_reference_precisions')):
            raise ValueError('Sampled MFU node contracts differ')
    count=first['sample_count_per_rank'];steps=first['sample_steps']
    ranks={r['global_rank'] for r in registrations}
    if (len(registrations)!=expected or ranks!=set(range(expected))
            or len(windows)!=expected or {w.rank for w in windows}!=ranks
            or len(peaks)!=expected or len({p.gpu_uuid for p in peaks})!=expected
            or len(steps)!=count or not count):
        raise ValueError('Sampled MFU global physical/rank coverage incomplete')
    audits=[a for r in reports for a in r['flop_audit']]
    wanted={f'rank{rank}/unit{step}' for rank in ranks for step in steps}
    if (len(audits)!=len(wanted) or {a['logical_work_id'] for a in audits}!=wanted
            or any(a.get('sampled') is not True or a['unit'] not in steps
                   or not math.isfinite(a['required_model_flops']) or a['required_model_flops']<=0 for a in audits)):
        raise ValueError('Sampled MFU global actual operator observations incomplete')
    elapsed=max(w.elapsed_ns for w in windows)/1e9
    work=math.fsum(a['required_model_flops'] for a in audits)/count
    peak=math.fsum(p.flops_per_second for p in peaks) if all(p.flops_per_second is not None for p in peaks) else None
    if elapsed<=0 or (peak is not None and peak<=0):raise ValueError('Invalid sampled MFU denominator')
    return MetricResult(100*work*first['normal_timed_steps']/peak/elapsed if peak is not None else None,'%',
        reason='verified_theoretical_GPU_peak_unavailable' if peak is None else None,evidence={
        **first,'normal_window_seconds':elapsed,'scope':'all_physical_GPU_sampled_FLOPs_over_global_max_rank_elapsed',
        'global_rank_count':expected,'sampled_operator_observations':len(audits)})


def merge_extended_metrics(nodes,output,*,expected_physical_gpus=16):
    reports=[]
    for root in nodes:
        path=Path(root)/'extended_metrics.json'
        if not path.is_file():
            reports.append({'node_id':None,'node_identity_source':'historical_capture_missing',
                'registrations':[],'devices':[],'rank_windows':[]})
        else:
            reports.append(json.loads(path.read_text()))
    # An absent historical identity is NOT an actual duplicate node. Check only
    # attested registrations; then return explicit N/A for any missing capture.
    # In particular, two old node_id=None reports must not abort latency merge.
    registered_nodes=[_registered_node_identity(r) for r in reports]
    present=[node for node in registered_nodes if node is not None]
    if len(set(present)) != len(present):
        raise ValueError('duplicate_extended_metrics_node')
    if any(node is None for node in registered_nodes):
        report={'schema':'profiler-metrics-v1','scope':'all_assigned_physical_GPU_time',
            'node_ids':[r.get('node_id') for r in reports],
            'capture_sources':[{'node_id':r.get('node_id'),
                'node_identity_source':r.get('node_identity_source','historical_capture_missing'),
                'registered':node is not None} for r,node in zip(reports,registered_nodes)],
            'overall_metrics':{key:_unavailable('historical_capture_missing') for key,_ in OVERALL_COLUMNS},
            'devices':[],'rank_windows':[],'registrations':[],
            'expected_physical_gpus':expected_physical_gpus,
            'legacy_latency_and_10step_timeline_changed':False}
        _write_report(output,report)
        return report
    devices=[d for r in reports for d in r['devices']]
    utils=[_restore_util(d['gpu_util']) for d in devices if 'gpu_util' in d]
    cudas=[(DeviceScope(**d['scope']),MeasurementWindow(**d['window']),
            MetricResult(**d['cuda_compute_activity'])) for d in devices if 'cuda_compute_activity' in d]
    model_work=[ModelWork(**w) for r in reports for w in r.get('model_work',[])]
    peaks=[TheoreticalPeak(**p) for r in reports for p in r.get('theoretical_peaks',[])]
    windows=[RankWindow(**{**w,'window':MeasurementWindow(**w['window']),'covered_units':tuple(w['covered_units'])})
             for r in reports for w in r['rank_windows']]
    registrations=[p for r in reports for p in r.get('registrations',[])]
    reasons=sorted({reason for r in reports for reason in r.get('mfu_reasons',[])})
    sampled=[r['overall_metrics']['mfu_pct'].get('evidence',{}).get('kind')=='sampled_MFU_estimate' for r in reports]
    if any(sampled) and not all(sampled):raise ValueError('Mixed sampled/full-window MFU nodes')
    mfu=(merge_sampled_mfu(reports,peaks,windows,registrations,expected_physical_gpus) if all(sampled)
         else _mfu_metric(model_work,peaks,windows,registrations,expected_physical_gpus,reasons))
    overall={'mfu_pct':asdict(mfu),
        'gpu_util_pct':asdict(fleet_gpu_util(utils,expected_physical_gpus=expected_physical_gpus)),
        'cuda_compute_active_pct':asdict(fleet_cuda_compute_activity(cudas,expected_physical_gpus=expected_physical_gpus))}
    report={'schema':'profiler-metrics-v1','scope':'all_assigned_physical_GPU_time',
        'node_ids':[r['node_id'] for r in reports],'expected_physical_gpus':expected_physical_gpus,
        'devices':devices,'rank_windows':[w for r in reports for w in r['rank_windows']],
        'model_work':[asdict(w) for w in model_work],'theoretical_peaks':[asdict(p) for p in peaks],
        'flop_audit':[a for r in reports for a in r.get('flop_audit',[])],
        'mfu_reasons':reasons,'registrations':registrations,
        'overall_metrics':overall,'legacy_latency_and_10step_timeline_changed':False}
    _write_report(output,report)
    return report


def publication_columns(report):
    """READY-TO-APPEND only; never writes a cloud sheet or moves existing columns."""
    metrics=report.get('overall_metrics',{})
    labels=[('采样 MFU（3步估计 %）' if key=='mfu_pct' and metrics.get(key,{}).get('evidence',{}).get('kind')=='sampled_MFU_estimate' else label)
            for key,label in OVERALL_COLUMNS]
    return {'headers':labels,
            'values':[metrics.get(key,{}).get('value') for key,_ in OVERALL_COLUMNS],
            'reasons':[metrics.get(key,{}).get('reason','historical_capture_missing') for key,_ in OVERALL_COLUMNS],
            'MFU_precision_note':metrics.get('mfu_pct',{}).get('evidence',{}).get('precision_note',''),
            'GPUUtil_measurement_note':metrics.get('gpu_util_pct',{}).get('evidence',{}).get('ownership_note',''),
            'semantics':'overall rates, not latency P50/P95'}
