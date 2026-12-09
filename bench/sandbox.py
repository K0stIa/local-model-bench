"""Bubblewrap isolation: fail closed, no home/network, bounded process/resources.

This is a local defense-in-depth test sandbox, not a VM or a claim that an
unpatched host kernel is safe against arbitrary hostile machine code.
"""
import os, pathlib, re, resource, shutil, signal, subprocess, tempfile, time, secrets, sysconfig, functools
from selectors import DefaultSelector, EVENT_READ

from .status import KILL_CODES, Status, execution_status

# The trusted HumanEval+ reference uses stdout to return compressed data.
# Normal grading keeps its existing file-backed stdout and limits.
REFERENCE_CAPTURE_LIMIT = 128 * 1024**2
OTHER_STDOUT_LIMIT = 1024**2
_BASE64_BYTES = re.compile(rb'[A-Za-z0-9+/=]*')
_BASE64_PAYLOAD = re.compile(rb'[A-Za-z0-9+/]+={0,2}')


class _CandidateCapture:
    def __init__(self, prefix):
        self.prefix = prefix
        self.chunks = bytearray()
        self.diagnostics = bytearray()
        self.pending = bytearray()
        self.noise = False
        self.separator = False

    def _diagnose(self, data):
        remaining = OTHER_STDOUT_LIMIT - len(self.diagnostics)
        self.diagnostics.extend(data[:remaining])
        if len(data) > remaining:
            raise ValueError('candidate diagnostics exceed stdout limit')

    def extend(self, data):
        fields = data.split(b'\n')
        for index, field in enumerate(fields):
            ended = index < len(fields) - 1
            if not self.noise:
                # A malformed chunk can buffer up to 128 MiB before reclassification as noise hits the 1 MiB cap.
                offset = max(0, len(self.prefix) - len(self.pending))
                self.pending.extend(field)
                if (not self.pending.startswith(self.prefix[:len(self.pending)])
                        or not _BASE64_BYTES.fullmatch(field, min(offset, len(field)))):
                    self.noise = True
                    self._flush_separator()
                    self._diagnose(self.pending)
                    self.pending.clear()
                elif (ended and (len(self.pending) - len(self.prefix)) % 4 == 0
                      and _BASE64_PAYLOAD.fullmatch(self.pending, len(self.prefix))):
                    if len(self.chunks) + len(self.pending) + 1 > REFERENCE_CAPTURE_LIMIT:
                        raise ValueError('candidate chunks exceed capture limit')
                    self.chunks.extend(self.pending)
                    self.chunks.append(10)
                    self.pending.clear()
                    self.separator = False
                    continue
                elif len(self.chunks) + len(self.pending) > REFERENCE_CAPTURE_LIMIT:
                    raise ValueError('candidate chunks exceed capture limit')
            else:
                self._diagnose(field)
            if ended:
                self._flush_separator()
                if self.noise or self.pending:
                    self._diagnose(self.pending)
                    self._diagnose(b'\n')
                else:
                    # An empty line immediately before a chunk is its framing.
                    self.separator = True
                self.pending.clear()
                self.noise = False

    def _flush_separator(self):
        if self.separator:
            self._diagnose(b'\n')
            self.separator = False

    def finish(self):
        # A killed producer can leave a large, incomplete chunk on the pipe.
        # Finishing capture must preserve the process outcome.
        if not self.pending.startswith(self.prefix):
            remaining = OTHER_STDOUT_LIMIT - len(self.diagnostics)
            suffix = (b'\n' if self.separator else b'') + self.pending
            self.diagnostics.extend(suffix[:remaining])
        self.separator = False
        self.pending.clear()


def _read_reference_stdout(pipe, output, deadline):
    with DefaultSelector() as selector:
        selector.register(pipe, EVENT_READ)
        while selector.select(max(0, deadline - time.monotonic())):
            chunk = os.read(pipe.fileno(), 65536)
            if not chunk:
                return
            output.extend(chunk)
            if isinstance(output, bytearray) and len(output) > REFERENCE_CAPTURE_LIMIT:
                raise ValueError('reference output exceeds capture limit')
            if time.monotonic() >= deadline:
                break
    raise subprocess.TimeoutExpired('reference output', 0)


def _limits(cpu_seconds=5, memory_mib=512):
    resource.setrlimit(resource.RLIMIT_CPU,(cpu_seconds,cpu_seconds))
    resource.setrlimit(resource.RLIMIT_AS,(memory_mib*1024**2,memory_mib*1024**2))
    resource.setrlimit(resource.RLIMIT_FSIZE,(1024**2,1024**2))
    resource.setrlimit(resource.RLIMIT_NOFILE,(64,64))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))

def execute(source, timeout=8, cpu_seconds=5, memory_mib=512, *, reference_ready=None,
            capture_reference=False, capture_failure=(Status.INFRA_ERROR, 'reference_failed'),
            files=None, candidate_chunk_prefix=None):
    """Execute code and report the outcome, including any reference setup failure.

    With capture_reference the whole stdout is returned as captured_stdout (bounded); exceeding
    the bound is reported as capture_failure (status, reason). With candidate_chunk_prefix,
    captured_stdout holds only chunk records and other stdout has its own limit. `files` maps
    plain names to bytes that appear read-only as /work/<name>.
    """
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
        extra = []
        for name, data in (files or {}).items():
            if not name.isidentifier() and not name.replace('.', '').isalnum():
                raise ValueError(f'invalid sandbox file name {name!r}')
            (p/'files').mkdir(exist_ok=True)
            (p/'files'/name).write_bytes(data)
            extra += ['--ro-bind', str(p/'files'/name), f'/work/{name}']
        command=['bwrap','--unshare-all','--die-with-parent','--new-session','--cap-drop','ALL',
                 '--ro-bind','/usr','/usr','--ro-bind','/lib','/lib']
        if pathlib.Path('/lib64').exists(): command += ['--ro-bind','/lib64','/lib64']
        command += ['--proc','/proc','--dir','/dev','--dev-bind','/dev/null','/dev/null','--dev-bind','/dev/urandom','/dev/urandom','--size',str(16*1024**2),'--tmpfs','/tmp','--dir','/work',
                    '--ro-bind',str(p/'candidate.py'),'/work/candidate.py',*extra,
                    '--remount-ro','/','--chdir','/work','--clearenv','--setenv','PATH','/usr/bin',
                    '--setenv','HOME','/tmp',
                    '--setenv','OPENBLAS_NUM_THREADS','1','--setenv','OMP_NUM_THREADS','1',
                    '--setenv','LD_LIBRARY_PATH',':'.join('/usr/lib/'+sysconfig.get_config_var('MULTIARCH')+'/'+x for x in ('blas','lapack')),
                    '/usr/bin/python3','-I','-B','/work/candidate.py']
        start=time.monotonic(); timed_out=False
        captured = bytearray() if capture_reference else None
        candidate_capture = (_CandidateCapture(candidate_chunk_prefix)
                             if capture_reference and candidate_chunk_prefix else None)
        capture_error = None
        with open(p/'stdout','wb') as out,open(p/'stderr','wb') as err:
            proc=subprocess.Popen(command,stdout=subprocess.PIPE if capture_reference else out,stderr=err,preexec_fn=functools.partial(_limits,cpu_seconds,memory_mib),start_new_session=True)
            try:
                if capture_reference:
                    try:
                        _read_reference_stdout(proc.stdout, candidate_capture or captured, start + timeout)
                    except subprocess.TimeoutExpired:
                        if candidate_capture is not None:
                            candidate_capture.finish()
                        raise
                    if candidate_capture is not None:
                        candidate_capture.finish()
                    # The capture helper raises on timeout; only EOF gets reaping grace.
                    proc.wait(timeout=max(1.0, start + timeout - time.monotonic()))
                else:
                    proc.wait(timeout=timeout)
            except (subprocess.TimeoutExpired, ValueError, OSError) as exc:
                timed_out = isinstance(exc, subprocess.TimeoutExpired)
                if not timed_out:
                    if not capture_reference:
                        raise
                    capture_error = exc
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            finally:
                if capture_reference:
                    proc.stdout.close()
        stderr=(p/'stderr').read_bytes()[-16000:].decode(errors='replace')
        if candidate_capture is not None:
            captured = candidate_capture.chunks
            diagnostic = candidate_capture.diagnostics
            stdout = diagnostic[:16000].decode(errors='replace')
            has_marker = marker.encode() in diagnostic
            has_started = started.encode() in diagnostic
            ready = reference_ready is None or reference_ready.encode() in diagnostic.split(b'\n')
        else:
            if capture_reference:
                stdout = captured[:16000].decode(errors='replace')
                has_marker = marker.encode() in captured
            else:
                stdout = (p/'stdout').read_text(errors='replace')
                has_marker = marker in stdout
            has_started = started in stdout
            ready = reference_ready is None or reference_ready in stdout.splitlines()
        result = {'returncode': proc.returncode, 'timeout': timed_out,
                  'wall_s': round(time.monotonic()-start, 4),
                  'cpu_limit_s': cpu_seconds,
                  'stdout': stdout[:16000], 'stderr': stderr}
        if reference_ready is not None:
            result['reference_ready'] = ready
        if capture_reference:
            result['captured_stdout'] = captured
        if isinstance(capture_error, OSError):
            result.update(status=Status.INFRA_ERROR, status_reason='capture_failed', stderr=str(capture_error))
        elif capture_error is not None:
            result.update(status=capture_failure[0], status_reason=capture_failure[1], stderr=str(capture_error))
        elif not has_started:
            result.update(status=Status.INFRA_ERROR, status_reason='sandbox_not_started')
        elif result.get('reference_ready') is False:
            result.update(status=Status.INFRA_ERROR, status_reason='reference_not_ready')
        else:
            result['status'] = execution_status(
                passed=proc.returncode == 0 and has_marker,
                returncode=proc.returncode, timeout=timed_out, stderr=stderr,
                wall_s=result['wall_s'], cpu_limit_s=cpu_seconds,
            )
            if result['status'] == Status.TIMEOUT_CPU and proc.returncode in KILL_CODES:
                result['status_reason'] = 'cpu_limit_reached'
            if proc.returncode in KILL_CODES and result['status'] == Status.UNKNOWN:
                result['status_reason'] = 'ambiguous_sigkill'
        result['passed'] = result['status'] == Status.PASS
        return result
