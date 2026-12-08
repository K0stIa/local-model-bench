"""Bubblewrap isolation: fail closed, no home/network, bounded process/resources.

This is a local defense-in-depth test sandbox, not a VM or a claim that an
unpatched host kernel is safe against arbitrary hostile machine code.
"""
import os, pathlib, resource, shutil, signal, subprocess, tempfile, time, secrets, sysconfig, functools

from .status import KILL_CODES, Status, execution_status

def _limits(cpu_seconds=5, memory_mib=512):
    resource.setrlimit(resource.RLIMIT_CPU,(cpu_seconds,cpu_seconds))
    resource.setrlimit(resource.RLIMIT_AS,(memory_mib*1024**2,memory_mib*1024**2))
    resource.setrlimit(resource.RLIMIT_FSIZE,(1024**2,1024**2))
    resource.setrlimit(resource.RLIMIT_NOFILE,(64,64))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))

def execute(source, timeout=8, cpu_seconds=5, memory_mib=512, *, reference_ready=None):
    """Execute code and report the outcome, including any reference setup failure."""
    if type(memory_mib) is not int or not 128 <= memory_mib <= 1024:
        raise ValueError("Memory limit must be an integer from 128 to 1024 MiB")
    if type(cpu_seconds) is not int or not 1 <= cpu_seconds <= 60:
        raise ValueError("CPU limit must be an integer from 1 to 60 seconds")
    if not 0 < timeout <= 90:
        raise ValueError("Wall timeout must be positive and at most 90 seconds")
    if not shutil.which('bwrap'): raise RuntimeError('bubblewrap required; no unsafe fallback')
    with tempfile.TemporaryDirectory(prefix='modelbench-') as folder:
        p=pathlib.Path(folder); marker='BENCH_COMPLETE_'+secrets.token_hex(24)
        started='BENCH_STARTED_'+secrets.token_hex(24)
        bootstrap='import resource\nresource.setrlimit(resource.RLIMIT_NPROC,(0,0))\nprint('+repr(started)+',flush=True)\nexec(compile('+repr(source)+', \"candidate\", \"exec\"))\nprint('+repr(marker)+')\n'
        (p/'candidate.py').write_text(bootstrap)
        command=['bwrap','--unshare-all','--die-with-parent','--new-session','--cap-drop','ALL',
                 '--ro-bind','/usr','/usr','--ro-bind','/lib','/lib']
        if pathlib.Path('/lib64').exists(): command += ['--ro-bind','/lib64','/lib64']
        command += ['--proc','/proc','--dir','/dev','--dev-bind','/dev/null','/dev/null','--dev-bind','/dev/urandom','/dev/urandom','--size',str(16*1024**2),'--tmpfs','/tmp','--dir','/work',
                    '--ro-bind',str(p/'candidate.py'),'/work/candidate.py',
                    '--remount-ro','/','--chdir','/work','--clearenv','--setenv','PATH','/usr/bin',
                    '--setenv','HOME','/tmp',
                    '--setenv','OPENBLAS_NUM_THREADS','1','--setenv','OMP_NUM_THREADS','1',
                    '--setenv','LD_LIBRARY_PATH',':'.join('/usr/lib/'+sysconfig.get_config_var('MULTIARCH')+'/'+x for x in ('blas','lapack')),
                    '/usr/bin/python3','-I','-B','/work/candidate.py']
        start=time.monotonic(); timed_out=False
        with open(p/'stdout','wb') as out,open(p/'stderr','wb') as err:
            proc=subprocess.Popen(command,stdout=out,stderr=err,preexec_fn=functools.partial(_limits,cpu_seconds,memory_mib),start_new_session=True)
            try: proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out=True
                os.killpg(proc.pid,signal.SIGKILL); proc.wait()
        stderr=(p/'stderr').read_bytes()[-16000:].decode(errors='replace')
        stdout=(p/'stdout').read_text(errors='replace')
        result = {'returncode': proc.returncode, 'timeout': timed_out,
                  'wall_s': round(time.monotonic()-start, 4),
                  'cpu_limit_s': cpu_seconds,
                  'stdout': stdout[:16000], 'stderr': stderr}
        if reference_ready is not None:
            result['reference_ready'] = reference_ready in stdout.splitlines()
        if started not in stdout:
            result.update(status=Status.INFRA_ERROR, status_reason='sandbox_not_started')
        elif result.get('reference_ready') is False:
            result.update(status=Status.INFRA_ERROR, status_reason='reference_not_ready')
        else:
            result['status'] = execution_status(
                passed=proc.returncode == 0 and marker in stdout,
                returncode=proc.returncode, timeout=timed_out, stderr=stderr,
                wall_s=result['wall_s'], cpu_limit_s=cpu_seconds,
            )
            if result['status'] == Status.TIMEOUT_CPU and proc.returncode in KILL_CODES:
                result['status_reason'] = 'cpu_limit_reached'
            if proc.returncode in KILL_CODES and result['status'] == Status.UNKNOWN:
                result['status_reason'] = 'ambiguous_sigkill'
        result['passed'] = result['status'] == Status.PASS
        return result
