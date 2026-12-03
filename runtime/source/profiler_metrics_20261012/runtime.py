"""Measured runners' node-local lifecycle; no CUDA operation or step barrier.

Identity files are written once BEFORE the loop; done/report files only AFTER.
The node monitor is a plain Python subprocess, not a CUDA/model subprocess.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import wraps
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid as uuid_module

from .contract import DeviceScope
from .nvml_monitor import HostPidMapping, NodeMonitor, PynvmlBackend

_SESSIONS = []


def _new_json(path,value):
    """Atomic startup/completion evidence, never an in-window sample write."""
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temporary.open('x') as stream:json.dump(value,stream)
    os.replace(temporary,path)


def normalized_cuda_uuid(value):
    if isinstance(value, bytes):
        value = ("GPU-"+str(uuid_module.UUID(bytes=value))) if len(value) == 16 else value.decode()
    value = str(value) if value is not None else ""
    if len(value) == 36:
        value = "GPU-"+value
    if not value.startswith(("GPU-", "MIG-")):
        raise ValueError("CUDA_device_properties_UUID_unavailable")
    return value


def host_pid_mapping(container_pid, *, host_proc=None, attested=False):
    """Never infer host ownership from the GPU's observed PID list.

    The runner/launcher must attest this is a HOST procfs view. Container procfs
    cannot self-attest merely because /proc/1 exists.
    """
    if not attested or host_proc is None:
        return HostPidMapping(container_pid, container_pid, (container_pid,), False)
    root = Path(host_proc)
    own_namespace = os.readlink("/proc/self/ns/pid")
    matches = []
    for entry in root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            if os.readlink(entry/"ns/pid") != own_namespace:
                continue
            lines = (entry/"status").read_text().splitlines()
            chain = next(tuple(map(int, line.split()[1:])) for line in lines if line.startswith("NSpid:"))
            host = int(entry.name)
            if chain and chain[0] == host and chain[-1] == container_pid:
                matches.append(HostPidMapping(host, container_pid, chain, True))
        except (OSError, StopIteration, ValueError):
            continue
    if len(matches) != 1:
        raise ValueError("host_NSpid_mapping_missing_or_ambiguous")
    return matches[0]


def metrics_main(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        success = False
        try:
            result = function(*args, **kwargs)
            success = True
            return result
        finally:
            for session in _SESSIONS[:]:
                session.finish(success=success)
                _SESSIONS.remove(session)
    return wrapped


class MetricsRun:
    def __init__(self, output_dir, rank, local_rank, devices, *, enabled=True,
                 local_world_size=None, node_rank=None, torch_module=None):
        self.output = Path(output_dir)
        self.rank, self.local_rank = int(rank), int(local_rank)
        self.local_world = int(local_world_size or os.environ.get("LOCAL_WORLD_SIZE", "1"))
        self.node_rank = int(node_rank if node_rank is not None else
                             os.environ.get("NODE_RANK", os.environ.get("GROUP_RANK", "0")))
        self.global_rank = self.node_rank*self.local_world+self.local_rank
        self.node_id = f"node{self.node_rank}"
        self.enabled = bool(enabled) and os.environ.get("PROFILER_NEW_METRICS", "1") != "0"
        self.process = None
        self.finished = False
        self.work = []
        self.model_spec = None
        self.registration = {"schema":"profiler-metrics-v1", "rank":self.rank,
            "global_rank":self.global_rank,"local_rank":self.local_rank,
            "node_rank":self.node_rank,"node_id":self.node_id,"local_world_size":self.local_world,
            "container_pid":os.getpid(),"scopes":[],"host_pid_mapping":None,"errors":[]}
        self.registration['gpu_util_scope']=os.environ.get('PROFILER_GPU_UTIL_SCOPE','exclusive_device')
        if self.registration['gpu_util_scope'] not in {'exclusive_device','device_wide'}:
            raise ValueError('invalid_GPU_utilization_scope')
        if not self.enabled:
            return
        identity_path = os.environ.get('PROFILER_HOST_IDENTITY_EVIDENCE')
        host_proc = os.environ.get('PROFILER_HOST_PROC')
        identity_requested = identity_path or host_proc or os.environ.get('PROFILER_HOST_PROC_ATTESTED')=='1'
        if identity_requested:
            try:
                if host_proc is None:
                    raise ValueError('launcher_host_proc_path_missing')
                from .host_identity import runtime_attestation
                evidence = runtime_attestation(host_proc,identity_path)
                self.registration['host_proc_attestation'] = evidence
            except Exception as exc:
                # Stop before model allocation. A stale/fake proof or an env
                # switch alone must never turn unverified PIDs into our own.
                self.output.mkdir(parents=True,exist_ok=True)
                _new_json(self.output/f'metrics_host_identity_failure_r{self.rank}.json',
                          {'verified':False,'reason':str(exc),'type':type(exc).__name__})
                raise ValueError('metrics_host_identity_invalid: '+str(exc)) from exc
        backend = None
        try:
            if torch_module is None:
                import torch as torch_module
            backend = PynvmlBackend()
            for device in devices:
                props = torch_module.cuda.get_device_properties(device)
                gpu_uuid = normalized_cuda_uuid(getattr(props,"uuid",None))
                info = backend.device_info(gpu_uuid)
                scope = DeviceScope(self.node_id,gpu_uuid,int(info["physical_index"]),
                    self.global_rank,self.local_rank,info.get("pci_bus_id"),f"rank{self.global_rank}")
                # CUDA ordinal is evidence, NEVER mistaken for the NVML physical index.
                ordinal = torch_module.device(device).index
                if ordinal is None:
                    ordinal = torch_module.cuda.current_device()
                self.registration["scopes"].append({**asdict(scope),"cuda_ordinal":ordinal,
                                                       "gpu_name":props.name})
        except Exception as exc:
            self.registration["errors"].append({"operation":"device_identity","reason":str(exc),
                                                 "type":type(exc).__name__})
        finally:
            if backend is not None:
                try:backend.close()
                except Exception as exc:self.registration['errors'].append({
                    'operation':'NVML_shutdown','type':type(exc).__name__})
        try:
            mapping = host_pid_mapping(os.getpid(),host_proc=os.environ.get("PROFILER_HOST_PROC"),
                attested=self.registration.get('host_proc_attestation',{}).get('verified') is True)
            self.registration["host_pid_mapping"] = asdict(mapping)
        except Exception as exc:
            self.registration["errors"].append({"operation":"host_PID_mapping","reason":str(exc),
                                                 "type":type(exc).__name__})
            if identity_requested:
                self.output.mkdir(parents=True,exist_ok=True)
                _new_json(self.output/f'metrics_host_identity_failure_r{self.rank}.json',
                          {'verified':False,'reason':str(exc),'type':type(exc).__name__,
                           'operation':'rank_host_NSpid_mapping'})
                raise ValueError('metrics_host_PID_mapping_invalid: '+str(exc)) from exc
        self.output.mkdir(parents=True,exist_ok=True)
        path = self.output/f"metrics_identity_r{self.rank}.json"
        _new_json(path,self.registration)
        _SESSIONS.append(self)
        if self.local_rank == 0:
            environment = dict(os.environ)
            parent = str(Path(__file__).resolve().parent.parent)
            environment["PYTHONPATH"] = parent+os.pathsep+environment.get("PYTHONPATH","")
            self.process = subprocess.Popen([sys.executable,"-m","profiler_metrics_20261012.runtime",
                "monitor","--output-dir",str(self.output),"--local-world",str(self.local_world),
                "--node-rank",str(self.node_rank),"--timeout",os.environ.get("MAX_SECONDS","14400")],
                env=environment,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)

    def record_work(self, unit, evidence):
        """CPU metadata only; the model adapter supplies shapes, no .item()/.cpu()."""
        if self.enabled:
            self.work.append({"unit":int(unit),"logical_rank":self.global_rank,**evidence})

    def set_model_spec(self,spec):
        self.model_spec=spec

    def finish(self, *, success=True):
        if not self.enabled or self.finished:
            return
        self.finished = True
        # Decorator executes after the unchanged runner loop/final CUDA drain.
        _new_json(self.output/f"metrics_work_r{self.rank}.json",self.work)
        _new_json(self.output/f"metrics_model_r{self.rank}.json",self.model_spec)
        _new_json(self.output/f"metrics_done_r{self.rank}.json",{"success":bool(success)})
        if self.process is not None:
            try:
                self.process.wait(timeout=float(os.environ.get("PROFILER_MONITOR_FINISH_TIMEOUT","1800")))
            except subprocess.TimeoutExpired:
                # Only this owned, non-CUDA child; never training or another user's job.
                self.process.terminate()
                self.process.wait(timeout=10)
                (self.output/"metrics_monitor_failure.json").write_text(json.dumps({
                    "reason":"node_monitor_peer_completion_timeout","PID":self.process.pid}))
            if self.process.returncode != 0:
                (self.output/"metrics_monitor_failure.json").write_text(json.dumps({
                    "reason":"node_monitor_failed","exit_code":self.process.returncode}))


def _registrations(root, local_world):
    parts=[]
    for path in root.glob("metrics_identity_r*.json"):
        item=json.loads(path.read_text())
        if item["local_rank"] in range(local_world):
            parts.append(item)
    if len(parts) != local_world or {p["local_rank"] for p in parts} != set(range(local_world)):
        return None
    return parts


def run_node_monitor(root, local_world, node_rank, timeout, *, backend_factory=PynvmlBackend):
    root=Path(root);deadline=time.monotonic()+timeout
    registrations=None
    while time.monotonic() < deadline:
        registrations=_registrations(root,local_world)
        if registrations is not None:
            break
        time.sleep(.1)  # Startup only; no runner is blocked on this registration wait.
    scopes=[];allowed={};mappings={};backend=None
    try:
        if registrations is None:
            raise ValueError("node_rank_registration_coverage_incomplete")
        if any(item['node_rank']!=node_rank for item in registrations):
            raise ValueError('node_registration_identity_mismatch')
        for item in registrations:
            for record in item["scopes"]:
                scope=DeviceScope(**{k:record[k] for k in DeviceScope.__dataclass_fields__})
                scopes.append(scope)
                evidence=item.get("host_pid_mapping")
                if evidence:
                    evidence=dict(evidence);evidence["nspid_chain"]=tuple(evidence["nspid_chain"])
                    mapping=HostPidMapping(**evidence)
                    allowed.setdefault(scope.gpu_uuid,set()).add(mapping.host_pid)
                    mappings.setdefault(scope.gpu_uuid,[]).append(mapping)
        if not scopes or any(not item["scopes"] for item in registrations):
            raise ValueError("assigned_physical_GPU_identity_incomplete")
        backend=backend_factory()
        modes={item.get('gpu_util_scope','exclusive_device') for item in registrations}
        if len(modes)!=1:raise ValueError('node_GPU_utilization_scopes_disagree')
        monitor=NodeMonitor(scopes,backend,allowed_host_pids=allowed,host_pid_mappings=mappings,
                            utilization_scope=modes.pop())
        done_files=[root/f"metrics_done_r{p['rank']}.json" for p in registrations]
        completed=False
        while time.monotonic() < deadline:
            monitor.collect_once()
            if all(path.is_file() for path in done_files):
                completed=all(json.loads(path.read_text())["success"] for path in done_files)
                break
            time.sleep(monitor.poll_seconds)
        monitor.finish()
        if not completed:
            monitor.errors.append({"operation":"runner_completion","reason":"incomplete_or_failed_training_window"})
        monitor.flush(root/"metrics_nvml")
    except Exception as exc:
        (root/"metrics_monitor_failure.json").write_text(json.dumps({"reason":str(exc),"type":type(exc).__name__}))
    finally:
        if backend is not None:
            backend.close()


if __name__ == "__main__":
    parser=argparse.ArgumentParser();parser.add_argument("operation",choices=["monitor"])
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--local-world",type=int,required=True)
    parser.add_argument("--node-rank",type=int,required=True)
    parser.add_argument("--timeout",type=float,default=14400)
    args=parser.parse_args();run_node_monitor(args.output_dir,args.local_world,args.node_rank,args.timeout)
