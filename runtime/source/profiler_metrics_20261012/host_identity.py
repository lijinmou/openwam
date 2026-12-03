"""Read-only, kernel-backed host procfs discovery BEFORE model execution.

Never treats container PID 1, its name, or NVML's observed PIDs as attestation.
Linux reserves PROC_PID_INIT_INO=0xEFFFFFFC for its initial PID namespace:
https://github.com/torvalds/linux/blob/v6.8/include/linux/proc_ns.h
Unknown/hidden namespaces fail closed. No mount, setns, privilege, or CUDA call.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import shlex
import sys
import time

INITIAL_PID_NAMESPACE_INODE = 0xEFFFFFFC
PROC_SUPER_MAGIC = 0x9FA0
NSFS_MAGIC = 0x6E736673


def _filesystem_magic_fd(fd):
    if sys.platform != 'linux':
        raise ValueError('host_identity_requires_Linux')
    libc = ctypes.CDLL(None, use_errno=True)
    function = libc.fstatfs
    function.argtypes = [ctypes.c_int, ctypes.c_void_p]
    function.restype = ctypes.c_int
    buffer = ctypes.create_string_buffer(4096)
    if function(fd, buffer):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return ctypes.c_long.from_buffer(buffer).value & 0xFFFFFFFF


def filesystem_magic(path):
    # fstatfs on an opened descriptor avoids trusting a fake symlink text.
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    try:
        return _filesystem_magic_fd(fd)
    finally:
        os.close(fd)


def namespace_inode(path):
    # Check magic AND inode on the same opened namespace descriptor. A PID
    # exit/reuse or a changed symlink cannot splice two different observations.
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    try:
        if _filesystem_magic_fd(fd) != NSFS_MAGIC:
            raise ValueError('PID_namespace_file_is_not_kernel_nsfs')
        return os.fstat(fd).st_ino
    finally:
        os.close(fd)


def status_pids(path):
    lines = Path(path).read_text().splitlines()
    pid = next(int(s.split()[1]) for s in lines if s.startswith('Pid:'))
    chain = next(tuple(map(int,s.split()[1:])) for s in lines if s.startswith('NSpid:'))
    if not chain or chain[0] != pid:
        raise ValueError('invalid_kernel_NSpid_chain')
    return pid, chain


def attest_proc_view(root):
    root = Path(root).resolve(strict=True)
    if filesystem_magic(root) != PROC_SUPER_MAGIC:
        raise ValueError('host_proc_candidate_is_not_procfs')
    own = namespace_inode('/proc/self/ns/pid')
    # When the caller really uses the initial namespace, os.getpid is a host PID.
    # This also works for unprivileged host users unable to read PID 1's namespace.
    if own == INITIAL_PID_NAMESPACE_INODE:
        pid, chain = status_pids(root/str(os.getpid())/'status')
        if pid != os.getpid() or chain != (os.getpid(),):
            raise ValueError('initial_namespace_proc_view_mismatch')
        method = 'kernel_initial_own_pid_namespace'
    else:
        # A private container may use an existing read-only host procfs mount.
        if namespace_inode(root/'1/ns/pid') != INITIAL_PID_NAMESPACE_INODE:
            raise ValueError('proc_view_is_private_PID_namespace')
        pid, chain = status_pids(root/'1/status')
        if pid != 1 or chain != (1,):
            raise ValueError('host_init_NSpid_mismatch')
        method = 'kernel_initial_namespace_in_existing_host_procfs'
    return dict(schema='profiler-host-proc-v1',host_proc=str(root),verified=True,
                verification_method=method,initial_pid_namespace_inode=INITIAL_PID_NAMESPACE_INODE,
                own_pid_namespace_inode=own,preflight_pid=os.getpid(),checked_at_ns=time.time_ns())


def discover_host_proc(explicit=None):
    candidates = [explicit] if explicit else ['/proc','/host/proc','/host_proc','/proc_host']
    errors = []
    for candidate in candidates:
        try:
            evidence = attest_proc_view(candidate)
            # Prove this particular process is visible in the verified host view;
            # trainer ranks will independently repeat the mapping at startup.
            from .runtime import host_pid_mapping
            mapping = host_pid_mapping(os.getpid(),host_proc=evidence['host_proc'],attested=True)
            if not mapping.verified:
                raise ValueError('preflight_host_NSpid_mapping_unverified')
            evidence['preflight_host_pid'] = mapping.host_pid
            evidence['preflight_nspid_chain'] = list(mapping.nspid_chain)
            return evidence
        except (OSError,ValueError,StopIteration) as exc:
            errors.append(dict(path=str(candidate),reason=str(exc),type=type(exc).__name__))
    raise ValueError('No verified host PID view; existing hostPID/host procfs required: '+json.dumps(errors))


def runtime_attestation(root,launcher_evidence_path=None):
    """Repeat kernel checks for every rank; flags/JSON are never proof.

    A launcher proof is audit evidence and a path/namespace consistency check.
    It cannot replace the live procfs/nsfs verification. Bare-metal direct
    runners may omit the launcher file, but still require live kernel proof.
    """
    actual=attest_proc_view(root)
    if launcher_evidence_path is not None:
        supplied=json.loads(Path(launcher_evidence_path).read_text())
        if (supplied.get('schema')!='profiler-host-proc-v1' or supplied.get('verified') is not True
                or supplied.get('host_proc')!=actual['host_proc']
                or supplied.get('initial_pid_namespace_inode')!=INITIAL_PID_NAMESPACE_INODE
                or supplied.get('own_pid_namespace_inode')!=actual['own_pid_namespace_inode']):
            raise ValueError('launcher_host_proc_evidence_mismatch')
        actual['launcher_evidence_path']=str(Path(launcher_evidence_path))
        actual['launcher_preflight_pid']=supplied.get('preflight_pid')
    actual['verification_repeated_in_rank']=True
    return actual


def preflight(output,explicit=None,*,gpu_util_scope='exclusive_device'):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    try:
        if gpu_util_scope not in {'exclusive_device','device_wide'}:
            raise ValueError('invalid_GPU_utilization_scope')
        try:
            evidence = discover_host_proc(explicit)
        except ValueError as exc:
            if gpu_util_scope!='device_wide' or explicit is not None:raise
            # NVML GPU-Util is a device-wide counter, not a process counter.
            # Missing host visibility is retained as an ownership caveat; it
            # must not stop unrelated model/FLOP/CUDA measurements.
            evidence={'schema':'profiler-host-proc-v1','verified':False,
                      'verification_method':'device_wide_NVML_no_process_ownership_claim',
                      'host_identity_unavailable_reason':str(exc)}
        evidence['gpu_util_scope']=gpu_util_scope
        # Check the actual optional NVML backend, not merely syntax/import mocks.
        # Device queries here create no CUDA context or model allocation.
        from .nvml_monitor import PynvmlBackend
        backend = PynvmlBackend()
        try:
            evidence['nvml_initialized'] = True
            evidence['nvml_device_count'] = int(backend.nvml.nvmlDeviceGetCount())
            if evidence['nvml_device_count'] < 1:
                raise ValueError('NVML_no_GPU_devices')
        finally:
            backend.close()
        (output/'host_identity.json').write_text(json.dumps(evidence,indent=2))
        settings = {'PROFILER_GPU_UTIL_SCOPE':gpu_util_scope}
        if evidence.get('verified') is True:
            settings.update(PROFILER_HOST_PROC=evidence['host_proc'],PROFILER_HOST_PROC_ATTESTED='1',
                            PROFILER_HOST_IDENTITY_EVIDENCE=str(output/'host_identity.json'))
            prefix=''
        else:
            prefix='unset PROFILER_HOST_PROC PROFILER_HOST_PROC_ATTESTED PROFILER_HOST_IDENTITY_EVIDENCE\n'
        (output/'env.sh').write_text(prefix+''.join(f'export {k}={shlex.quote(v)}\n' for k,v in settings.items()))
        return evidence
    except BaseException as exc:
        (output/'failure.json').write_text(json.dumps(dict(verified=False,reason=str(exc),type=type(exc).__name__),indent=2))
        raise


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--host-proc',help='Existing host procfs mount; never created by this tool')
    p.add_argument('--gpu-util-scope',choices=('exclusive_device','device_wide'),default='exclusive_device')
    args=p.parse_args()
    evidence=preflight(args.output_dir,args.host_proc,gpu_util_scope=args.gpu_util_scope)
    print('PASS_METRICS_HOST_IDENTITY',evidence['verification_method'],flush=True)
