"""Stage a hash-pinned pure-Python NVML binding, offline and before capture.

The original environment is never installed into or modified. Native libnvidia-ml
still comes from the host driver. No CUDA allocation, torch import or downloads.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import zipfile

VERSION = '13.580.82'
WHEEL_NAME = f'nvidia_ml_py-{VERSION}-py3-none-any.whl'
WHEEL_SHA256 = '4361db337b0c551e2d101936dae2e9a60f957af26818e8c0c3a1f32b8db8d0a7'
SOURCE = f'https://pypi.org/pypi/nvidia-ml-py/{VERSION}/json'


def stage(output, *, wheel=None):
    output = Path(output).absolute()
    output.mkdir(parents=True, exist_ok=False)
    wheel = Path(wheel) if wheel else Path(__file__).parent/'vendor'/WHEEL_NAME
    try:
        digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
        if digest != WHEEL_SHA256:
            raise ValueError('offline_NVML_wheel_SHA256_mismatch')
        target = output/'site'
        with zipfile.ZipFile(wheel) as archive:
            members = archive.infolist()
            names = [m.filename for m in members]
            if len(names) != len(set(names)) or 'pynvml.py' not in names:
                raise ValueError('offline_NVML_wheel_invalid_members')
            for member in members:
                path = PurePosixPath(member.filename)
                if (path.is_absolute() or '..' in path.parts or '\\' in member.filename or
                    not (path.parts[0] in {'pynvml.py','example.py'} or
                         path.parts[0] == f'nvidia_ml_py-{VERSION}.dist-info') or
                    ((member.external_attr >> 16) & 0o170000) == 0o120000):
                    raise ValueError('offline_NVML_wheel_unsafe_member')
            archive.extractall(target)
        # Subprocesses receive absolute paths; never rely on their future cwd.
        public_root = str(Path(__file__).resolve().parent.parent)
        pythonpath = ':'.join([str(target), public_root, os.environ.get('PYTHONPATH', '')]).rstrip(':')
        audit = {'wheel':WHEEL_NAME, 'version':VERSION, 'sha256':digest, 'source':SOURCE,
                 'site':str(target), 'offline':True, 'shared_environment_modified':False,
                 'no_CUDA_context_created':True}
        (output/'dependency.json').write_text(json.dumps(audit, indent=2))
        (output/'env.sh').write_text(f'export PYTHONPATH={shlex.quote(pythonpath)}\n')
        return audit
    except BaseException as exc:
        (output/'failure.json').write_text(json.dumps({'reason':str(exc), 'type':type(exc).__name__},indent=2))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    audit = stage(args.output_dir)
    print('PASS_OFFLINE_NVML_DEPENDENCY',audit['version'],audit['sha256'],flush=True)
