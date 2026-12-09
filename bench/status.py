"""Attempt statuses and shared pass@1 accounting."""
from enum import StrEnum
import re
import signal


class Status(StrEnum):
    PASS = 'pass'
    WRONG_ANSWER = 'wrong_answer'
    RUNTIME_ERROR = 'runtime_error'
    TIMEOUT_CPU = 'timeout_cpu'
    TIMEOUT_WALL = 'timeout_wall'
    OOM = 'oom'
    INFRA_ERROR = 'infra_error'
    TRUNCATED = 'truncated'
    FORMAT_ERROR = 'format_error'
    UNKNOWN = 'unknown'


EXCLUDED = (Status.INFRA_ERROR, Status.TIMEOUT_CPU, Status.TIMEOUT_WALL)
KILL_CODES = (-signal.SIGKILL, 128 + signal.SIGKILL)
PYTHON_ERRORS = {
    'AssertionError': Status.WRONG_ANSWER,
    'MemoryError': Status.OOM,
    'numpy.core._exceptions._ArrayMemoryError': Status.OOM,
    'numpy._core._exceptions._ArrayMemoryError': Status.OOM,
    'SyntaxError': Status.FORMAT_ERROR,
    'IndentationError': Status.FORMAT_ERROR,
    'TabError': Status.FORMAT_ERROR,
}


_EXCEPTION_LINE = re.compile(r'^([A-Za-z_][\w.]*)(?::|$)')


_FRAME_LINE = re.compile(r'^\s+File ".*", line \d+')


def _python_error_status(stderr, *, require_traceback=False):
    """Map the exception line of a Python traceback to a status.

    The sandbox keeps only the tail of stderr, so the "Traceback" header may
    be cut off. The exception line is the first unindented line after the
    last ``File "...", line N`` frame (skipping its indented source and caret
    lines); exception messages may continue on further, even indented, lines.
    Without any frame the first non-empty line is used, unless
    ``require_traceback`` asks for frame evidence (used for killed processes).
    """
    lines = [line for line in (stderr or '').splitlines() if line.strip()]
    frames = [i for i, line in enumerate(lines) if _FRAME_LINE.match(line)]
    if frames:
        tail = [line for line in lines[frames[-1] + 1:]]
        while tail and tail[0][0].isspace():
            tail.pop(0)
    elif require_traceback:
        return None
    else:
        tail = lines
    if not tail:
        return None
    match = _EXCEPTION_LINE.match(tail[0])
    return PYTHON_ERRORS.get(match.group(1)) if match else None


# RLIMIT_CPU is set with soft == hard, so the kernel kills with SIGKILL.
# The sandboxed process cannot create threads or processes (RLIMIT_NPROC=0),
# and wall_s starts before Popen, so its CPU time cannot exceed wall_s. A
# SIGKILL that arrives only after wall_s reached the CPU budget is attributed
# to the CPU limit. A faster SIGKILL keeps the cause `unknown`.
#
# Legacy HumanEval+ rows (identified by `input_cases`) predate `cpu_limit_s`;
# that grader has always run with a fixed 60 s CPU limit.
HUMANEVALPLUS_CPU_LIMIT_S = 60


def execution_status(*, passed, returncode, timeout, stderr, wall_s=None, cpu_limit_s=None):
    """Classify a candidate-phase execution from the available evidence."""
    if timeout:
        return Status.TIMEOUT_WALL
    if passed:
        return Status.PASS
    if returncode in (-signal.SIGXCPU, 128 + signal.SIGXCPU):
        return Status.TIMEOUT_CPU
    if returncode in KILL_CODES:
        if _python_error_status(stderr, require_traceback=True) == Status.OOM:
            return Status.OOM
        if wall_s is not None and cpu_limit_s and wall_s >= cpu_limit_s:
            return Status.TIMEOUT_CPU
        return Status.UNKNOWN
    # Old traces may retain the exit code but omit stderr.
    if returncode is None or (returncode == 1 and stderr is None):
        return Status.UNKNOWN
    if returncode == 1:
        return _python_error_status(stderr) or Status.RUNTIME_ERROR
    return Status.RUNTIME_ERROR


def is_reference_failure(execution):
    return ('reference' in execution or 'reference_status' in execution
            or execution.get('status_reason') in ('reference_failed', 'reference_not_ready'))


def candidate_execution(score):
    """Read candidate evidence without attributing either trace format's reference exits to it."""
    execution = score.get('execution') or {}
    return {} if is_reference_failure(execution) else execution


def result_status(row):
    """Read a recorded status or infer it from fields available in legacy JSONL."""
    score = row.get('score', {})
    if 'status' in score:
        try:
            return Status(score['status'])
        except ValueError:
            return Status.UNKNOWN
    if 'error' in row:
        return Status.INFRA_ERROR
    if row.get('finish_reason') == 'length' or score.get('truncated'):
        return Status.TRUNCATED
    if score.get('functional_pass'):
        return Status.PASS
    execution = score.get('execution') or {}
    if is_reference_failure(execution):
        return Status.INFRA_ERROR
    cpu_limit_s = execution.get('cpu_limit_s')
    if cpu_limit_s is None and 'input_cases' in score:
        cpu_limit_s = HUMANEVALPLUS_CPU_LIMIT_S
    return execution_status(passed=False, returncode=execution.get('returncode'),
                            timeout=execution.get('timeout'), stderr=execution.get('stderr'),
                            wall_s=execution.get('wall_s'), cpu_limit_s=cpu_limit_s)


def status_metrics(rows):
    """Count each attempt once and expose both pass@1 denominators."""
    counts = dict.fromkeys(Status, 0)
    for row in rows:
        counts[result_status(row)] += 1
    attempted = sum(counts.values())
    included = attempted - sum(counts[status] for status in EXCLUDED)
    passed = counts[Status.PASS]
    return {
        **counts,
        'pass_at_1_denominator_with_exclusions': included,
        'pass_at_1_with_exclusions': passed / included if included else None,
        'pass_at_1_without_exclusions': passed / attempted if attempted else None,
    }
