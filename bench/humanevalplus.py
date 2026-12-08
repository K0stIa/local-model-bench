"""Full HumanEval+ inputs with sandboxed differential evaluation.

Adapted chat protocol and fixed OS limits, not the official EvalPlus runner.
"""
import base64
import fcntl
import gzip
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import re
import tempfile
import zlib

from . import reference_values
from .core import extract_code
from .sandbox import execute
from .status import Status

ROOT = Path(__file__).resolve().parent.parent
SHA256 = '272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101'
PROTOCOL = 'humanevalplus-full-inputs-chat-differential-v2'
REFERENCE_READY = 'REFERENCE_READY'
REFERENCE_PAYLOAD = b'REFERENCE_PAYLOAD '
CANDIDATE_PAYLOAD = b'CANDIDATE_PAYLOAD '
CHUNK = re.compile(re.escape(CANDIDATE_PAYLOAD) + rb'([A-Za-z0-9+/=]+)\n')
UNSUPPORTED = 'UNSUPPORTED'
JUDGE_VERDICT = 'JUDGE_VERDICT '
CACHE_FORMAT = 1
CACHE_DIR = ROOT / '.cache' / 'humanevalplus'
LIMITS = dict(timeout=90, cpu_seconds=60, memory_mib=1024)
VALUE_CODEC = Path(reference_values.__file__).read_text(encoding='utf-8')


def load():
    blob = (ROOT/'data/humanevalplus/HumanEvalPlus.jsonl.gz').read_bytes()
    if hashlib.sha256(blob).hexdigest() != SHA256:
        raise ValueError('HumanEvalPlus source hash mismatch')
    rows = [json.loads(line) for line in gzip.decompress(blob).splitlines()]
    if len(rows) != 164 or sum(len(r['base_input'])+len(r['plus_input']) for r in rows) != 124253:
        raise ValueError('HumanEvalPlus full coverage mismatch')
    return [{'id':r['task_id'], 'kind':'humanevalplus', 'protocol':PROTOCOL,
             'messages':[{'role':'user','content':'Complete this Python function. Return the complete runnable function including its signature and necessary imports, without Markdown or prose.\n'+r['prompt']}],
             'source':r} for r in rows]


ORACLE = '''
def is_floats(x):
    if isinstance(x, float): return True
    if isinstance(x, (list, tuple)) and x:
        return all(isinstance(i, float) for i in x)
    if isinstance(x, np.ndarray): return x.dtype in (np.float32, np.float64)
    return False

def compare(out, expected, atol):
    exact = out == expected
    if atol == 0 and is_floats(expected): atol = 1e-6
    if not exact and atol != 0:
        assert type(out) == type(expected)
        if isinstance(expected, (list,tuple)): assert len(out)==len(expected)
        assert np.allclose(out,expected,rtol=1e-7,atol=atol)
    else: assert exact
    return atol
'''


def _generator_digest():
    """Hash of the code that produces cached outputs: the value codec and the reference template."""
    return hashlib.sha256((VALUE_CODEC + _GENERATOR_SOURCE).encode('utf-8')).hexdigest()


def _cache_key(task_id, serialized_inputs):
    identity = reference_values.encode(
        [task_id, SHA256, PROTOCOL, CACHE_FORMAT, _generator_digest(), serialized_inputs],
    )
    return hashlib.sha256(identity.encode('ascii')).hexdigest()


def _read_cache(path, key):
    try:
        header, _, payload = path.read_bytes().partition(b'\n')
    except FileNotFoundError:
        return None
    if header == f'{key} {hashlib.sha256(payload).hexdigest()}'.encode('ascii') and payload:
        return payload
    return None


def _write_cache(path, key, payload):
    digest = hashlib.sha256(payload).hexdigest()
    temp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temp:
            temp.write(f'{key} {digest}\n'.encode('ascii'))
            temp.write(payload)
        os.replace(temp.name, path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def _reference_failure(reason, execution=None, detail=None):
    execution = dict(execution or {})
    execution.setdefault('stdout', '')
    execution.setdefault('stderr', '')
    if detail:
        execution['stderr'] = detail
    if execution.get('status'):
        execution['reference_status'] = execution['status']
    execution.update(status=Status.INFRA_ERROR, status_reason=reason, passed=False)
    return None, execution


def _generate_reference(row, serialized_inputs, count):
    source = VALUE_CODEC + f'''
import base64, contextlib, copy, gzip, io, sys

inputs = decode({serialized_inputs!r})
reference = {{}}
packed = io.BytesIO()
with contextlib.redirect_stdout(sys.stderr):
    exec(compile({row['prompt'] + row['canonical_solution']!r}, "reference", "exec"), reference)
    solve = reference[{row['entry_point']!r}]
    with gzip.GzipFile(fileobj=packed, mode='wb', compresslevel=4, mtime=0) as stream:
        for args in inputs:
            expected = solve(*copy.deepcopy(args))
            stream.write(encode(expected).encode('ascii') + b'\\n')
print({REFERENCE_PAYLOAD.decode('ascii')!r} + base64.b64encode(packed.getvalue()).decode('ascii'))
'''
    execution = execute(source, **LIMITS, capture_reference=True)
    captured = execution.pop('captured_stdout', None)
    # Reference data travels outside the truncated diagnostic stdout field.
    execution.pop('stdout', None)
    if not execution['passed']:
        reason = ('reference_not_ready' if execution.get('status_reason') == 'sandbox_not_started'
                  else 'reference_failed')
        return _reference_failure(reason, execution)

    try:
        _, marker, remainder = (captured or b'').partition(REFERENCE_PAYLOAD)
        if not marker:
            raise ValueError('missing reference payload')
        payload = base64.b64decode(remainder.split(b'\n', 1)[0], validate=True)
        if not payload.startswith(b'\x1f\x8b'):
            raise ValueError('invalid compressed reference payload')
        with gzip.GzipFile(fileobj=io.BytesIO(payload)) as stream:
            if sum(1 for _ in stream) != count:
                raise ValueError('incorrect reference output count')
    except (EOFError, OSError, ValueError, zlib.error) as error:
        return _reference_failure('reference_not_ready', execution, str(error))
    return payload, None


_GENERATOR_SOURCE = inspect.getsource(_generate_reference)


def _reference_outputs(row, serialized_inputs, count, key):
    directory = Path(os.environ.get('BENCH_HUMANEVALPLUS_CACHE_DIR') or CACHE_DIR)
    path = directory / f'{key}.ref'
    try:
        payload = _read_cache(path, key)
        if payload is not None:
            return payload, None
        directory.mkdir(parents=True, exist_ok=True)
        with path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            payload = _read_cache(path, key)
            if payload is not None:
                return payload, None
            payload, failure = _generate_reference(row, serialized_inputs, count)
            if failure is None:
                try:
                    _write_cache(path, key, payload)
                except OSError:
                    # The validated payload is still usable for this attempt.
                    pass
            return payload, failure
    except (OSError, RuntimeError) as error:
        return _reference_failure('reference_not_ready', detail=str(error))


NORMALIZE = '''
import numpy as np

def normalize(value):
    """Plain JSON-able twin of a candidate output: numpy scalars and subclasses become base types."""
    if isinstance(value, np.generic): value = value.item()
    if isinstance(value, bool): return bool(value)
    if isinstance(value, int): return int(value)
    if isinstance(value, float): return float(value)
    if isinstance(value, str): return str(value)
    if isinstance(value, bytes): return bytes(value)
    if isinstance(value, tuple): return tuple(normalize(item) for item in value)
    if isinstance(value, list): return [normalize(item) for item in value]
    if isinstance(value, dict): return {normalize(key): normalize(item) for key, item in value.items()}
    return value
'''


def _candidate_source(row, serialized_inputs, code):
    """Runs the candidate and streams its encoded outputs; it never sees expected values.

    The compressed output stream is flushed after every input, so a crash or timeout still leaves
    every earlier output for the judge (a wrong answer before the failure stays `wrong_answer`).
    """
    return VALUE_CODEC + NORMALIZE + f'''
import base64, copy, gzip

inputs = decode({serialized_inputs!r})
entry = {row['entry_point']!r}


class Sink:
    def write(self, data):
        if data:
            print({CANDIDATE_PAYLOAD.decode('ascii')!r} + base64.b64encode(data).decode('ascii'), flush=True)
        return len(data)

    def flush(self):
        pass


print({REFERENCE_READY!r}, flush=True)
candidate = {{}}
exec(compile({code!r}, "candidate", "exec"), candidate)
with gzip.GzipFile(fileobj=Sink(), mode='wb', compresslevel=4, mtime=0) as stream:
    for args in inputs:
        out = candidate[entry](*copy.deepcopy(args))
        try:
            line = encode(normalize(out))
        except Exception:
            line = {UNSUPPORTED!r}
        stream.write(line.encode('ascii') + b'\\n')
        stream.flush()
'''


def _find_zero_source(row, serialized_inputs, code):
    return VALUE_CODEC + f'''
import copy, math

inputs = decode({serialized_inputs!r})
atol = {row['atol']!r}
print({REFERENCE_READY!r}, flush=True)
candidate = {{}}
exec(compile({code!r}, "candidate", "exec"), candidate)
for args in inputs:
    out = candidate[{row['entry_point']!r}](*copy.deepcopy(args))
    assert abs(sum(coeff * math.pow(out, j) for j, coeff in enumerate(args[0]))) <= atol
'''


def _judge_source(row):
    """Trusted comparison in its own sandbox run: it never executes candidate code.

    The expected and produced streams arrive as read-only files and are read line by line; a
    candidate line is bounded relative to the expected one to limit decompression while allowing
    equal values with different encodings. The produced stream may be a truncated prefix (the candidate crashed or timed out):
    the verdict is then `prefix` when every produced line matched and `fail` on the first mismatch.
    """
    return VALUE_CODEC + ORACLE + f'''
import gzip, numpy as np

atol = {row['atol']!r}
try:
    expected = gzip.open('/work/expected.gz', 'rb')
    produced = gzip.open('/work/produced.gz', 'rb')
    verdict = 'pass'
    for want in expected:
        try:
            got = produced.readline(8 * len(want) + 65536)
        except EOFError:
            got = b''
        if not got:
            verdict = 'prefix'
            break
        assert got.endswith(b'\\n') and got != {(UNSUPPORTED + chr(10)).encode('ascii')!r}
        atol = compare(decode(got), decode(want), atol)
        del want, got
    if verdict == 'pass':
        try:
            assert produced.read(1) == b''
        except EOFError:
            pass
except Exception:
    verdict = 'fail'
print({JUDGE_VERDICT!r} + verdict)
'''


def _candidate_outputs(captured, expected):
    """Concatenated compressed output chunks the candidate printed; ValueError if malformed."""
    chunks = CHUNK.findall(captured)
    produced = b''.join(base64.b64decode(chunk, validate=True) for chunk in chunks)
    if len(produced) > 4 * len(expected) + 2**20:
        raise ValueError('candidate output payload is too large')
    return produced


CANDIDATE_FAILURES = frozenset({Status.TIMEOUT_CPU, Status.TIMEOUT_WALL, Status.RUNTIME_ERROR, Status.OOM})


def _judge(row, expected, produced):
    judge = execute(_judge_source(row), **LIMITS, files={'expected.gz': expected, 'produced.gz': produced})
    verdicts = [line[len(JUDGE_VERDICT):] for line in (judge.get('stdout') or '').splitlines()
                if line.startswith(JUDGE_VERDICT)]
    summary = {key: judge.get(key) for key in ('returncode', 'wall_s', 'status')}
    if not judge['passed'] or len(verdicts) != 1 or verdicts[0] not in ('pass', 'prefix', 'fail'):
        return None, dict(summary, stderr=judge.get('stderr', ''))
    return verdicts[0], summary


def _differential_grade(row, serialized_inputs, code, expected):
    execution = execute(_candidate_source(row, serialized_inputs, code), **LIMITS,
                        reference_ready=REFERENCE_READY, capture_reference=True,
                        capture_failure=(Status.RUNTIME_ERROR, 'output_limit_exceeded'))
    captured = execution.pop('captured_stdout', None) or b''
    # Keep the candidate's own diagnostics without the output chunks.
    execution['stdout'] = CHUNK.sub(b'', captured)[:16000].decode(errors='replace')
    started = execution['status'] != Status.INFRA_ERROR
    if not started or (not execution['passed'] and execution['status'] not in CANDIDATE_FAILURES):
        return execution
    try:
        produced = _candidate_outputs(captured, expected)
    except ValueError as error:
        if execution['passed']:
            execution.update(status=Status.WRONG_ANSWER, status_reason='invalid_candidate_output',
                             passed=False, stderr=(execution.get('stderr') or '') + f'\n{error}')
        return execution
    if not execution['passed'] and not produced:
        return execution
    verdict, judge = _judge(row, expected, produced)
    if verdict is None:
        execution.update(status=Status.INFRA_ERROR, status_reason='judge_failed', passed=False, judge=judge)
        return execution
    execution['judge'] = judge
    if execution['passed']:
        passed = verdict == 'pass'
        execution.update(status=Status.PASS if passed else Status.WRONG_ANSWER, passed=passed)
        execution.pop('status_reason', None)
        if verdict == 'prefix':
            execution['status_reason'] = 'missing_outputs'
    elif verdict == 'fail':
        # The old in-process comparison raised at the first mismatch, before any later failure.
        execution.update(status=Status.WRONG_ANSWER, status_reason='wrong_before_failure')
    return execution


def grade(task, msg):
    row = task['source']
    code, strict = extract_code(msg.get('content') or '')
    inputs = row['base_input'] + row['plus_input']
    serialized_inputs = reference_values.encode(inputs)
    key = payload_sha256 = None
    if row['entry_point'] == 'find_zero':
        execution = execute(_find_zero_source(row, serialized_inputs, code), **LIMITS,
                            reference_ready=REFERENCE_READY)
    else:
        key = _cache_key(task['id'], serialized_inputs)
        payload, execution = _reference_outputs(row, serialized_inputs, len(inputs), key)
        if execution is None:
            payload_sha256 = hashlib.sha256(payload).hexdigest()
            execution = _differential_grade(row, serialized_inputs, code, payload)
    return {
        'status': execution['status'],
        'functional_pass': execution['passed'],
        'strict_pass': execution['passed'] and strict,
        'execution': execution,
        'input_cases': len(inputs),
        'reference_cache_key': key,
        'reference_payload_sha256': payload_sha256,
    }
