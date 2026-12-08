"""Local-only model benchmark. Generated code runs in bubblewrap."""
import argparse
import datetime
import hashlib
import itertools
import json
import pathlib
import platform
import time

from .client import DEFAULT_SAMPLING_SEED, build_body, complete, count_tokens, ensure_idle, validate_endpoint
from .core import select_tasks
from .metadata import git_state, source_digest
from .metrics import ESTIMATE_LABEL, build_token_estimate, suite_efficiency, task_account, turn_account
from .suites import grade, load_suite

SUITES = ('custom', 'humaneval', 'humanevalplus', 'bfcl', 'assist-mini')


def _report(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    scores = [row for row in rows if row.get('type') == 'result']
    efficiency = suite_efficiency(scores)
    payload = {
        'attempted': len(scores),
        'functional': sum(bool(row.get('score', {}).get('functional_pass')) for row in scores),
        'strict': sum(bool(row.get('score', {}).get('strict_pass')) for row in scores),
        'errors': sum('error' in row for row in scores),
        'truncated': sum(row.get('finish_reason') == 'length' for row in scores),
        'wall_seconds': sum(row['wall_s'] for row in scores),
        'tokens': efficiency['tokens'],
        'time': efficiency['time'],
    }
    print(json.dumps(payload, indent=2))


def _parse_sampling_seeds(value):
    try:
        seeds = [int(part) for part in value.split(',')]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('expected a comma-separated list of integers') from exc
    if len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError('sampling seeds must be unique')
    return seeds


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Local-only model benchmark; generated code runs in bubblewrap')
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run')
    run.add_argument('--endpoint', required=True)
    run.add_argument('--model', required=True)
    run.add_argument('--suite', choices=SUITES, default='custom')
    run.add_argument('--limit', type=int, default=20)
    run.add_argument(
        '--seed', type=int,
        help='Legacy seed (deprecated). Selects tasks and supplies the missing seed when paired with a split seed flag.',
    )
    run.add_argument('--selection-seed', type=int, help='Seed for task selection (default: 42)')
    run.add_argument(
        '--sampling-seeds', type=_parse_sampling_seeds, metavar='SEED[,SEED...]',
        help='Comma-separated sampling seeds (default: profile seed or 42)',
    )
    run.add_argument('--repeat', type=int, default=1)
    run.add_argument('--profile', type=pathlib.Path, required=True)
    run.add_argument('--output', type=pathlib.Path, required=True)
    run.add_argument('--timeout', type=float, default=120)
    run.add_argument('--budget', type=float, default=1200)
    run.add_argument('--task', action='append', help='Exact task id, repeat to choose multiple')
    run.add_argument('--runtime-manifest', type=pathlib.Path, help='Sanitized JSON manifest: GGUF hash/revision, runtime and server flags')
    run.add_argument('--dry-run', action='store_true')
    run.add_argument(
        '--estimate-tokens',
        action='store_true',
        help='When usage is missing, store a labeled /tokenize estimate. It is not counted as usage.',
    )
    listing = sub.add_parser('list')
    listing.add_argument('--suite', choices=SUITES, default='custom')
    report = sub.add_parser('report')
    report.add_argument('path', type=pathlib.Path)
    return parser.parse_args(argv)


def _preflight(tasks):
    # Import at call time so the sandbox probe can patch bench.sandbox.execute,
    # and so list/report do not load the execution helper.
    if not any(task['kind'] in ('code', 'humaneval', 'humanevalplus') for task in tasks):
        return
    from .sandbox import execute
    probe = 'import numpy as np\nassert np.allclose([1.0],[1.0])' if any(task['kind'] == 'humanevalplus' for task in tasks) else 'assert True'
    check = execute(probe)
    if not check['passed']:
        raise RuntimeError('Sandbox preflight failed: ' + check.get('stderr', ''))


def _estimate(endpoint, timeout, messages, assistant_message):
    def tokenize(text):
        return count_tokens(endpoint, text, timeout)

    try:
        return build_token_estimate(tokenize, messages, assistant_message)
    except Exception as exc:
        return {
            'source': 'tokenize',
            'label': ESTIMATE_LABEL,
            'error': str(exc),
            'prompt_tokens': None,
            'completion_tokens': None,
            'reasoning_tokens': None,
            'total_tokens': None,
        }


def _record_failure(record, started):
    if 'wall_s' in record:
        return
    account = task_account([turn_account(None, time.monotonic() - started)])
    record['wall_s'] = account['time']['wall_s']
    record['tokens'] = account['tokens']
    record['time'] = account['time']
    record['request_accounts'] = account['requests_detail']


def _resolve_seeds(args, profile):
    selection_seed = args.selection_seed if args.selection_seed is not None else args.seed
    if selection_seed is None:
        selection_seed = 42
    if args.sampling_seeds is not None:
        return selection_seed, args.sampling_seeds
    if args.selection_seed is not None and args.seed is not None:
        return selection_seed, [args.seed]
    # A legacy invocation used --seed for selection and the profile for requests.
    return selection_seed, [profile.get('seed', DEFAULT_SAMPLING_SEED)]


def _run(args):
    tasks = load_suite(args.suite)
    if args.task:
        wanted = set(args.task)
        known = {task['id'] for task in tasks}
        missing = wanted - known
        if missing:
            raise ValueError('Unknown task ids: ' + str(missing))
        tasks = [task for task in tasks if task['id'] in wanted]
    if args.repeat < 1 or args.timeout <= 0 or args.budget <= 0:
        raise ValueError('repeat/timeout/budget must be positive')
    endpoint = validate_endpoint(args.endpoint)
    profile = json.loads(args.profile.read_text())
    selection_seed, sampling_seeds = _resolve_seeds(args, profile)
    tasks = select_tasks(tasks, args.limit, selection_seed)
    for task in tasks:
        build_body(args.model, task, profile)
    if args.dry_run:
        print(json.dumps({
            'model': args.model,
            'tasks': [task['id'] for task in tasks],
            'selection_seed': selection_seed,
            'sampling_seeds': sampling_seeds,
            'repeat': args.repeat,
            'attempts': len(tasks) * len(sampling_seeds) * args.repeat,
            'profile': profile,
            'endpoint': endpoint,
        }, indent=2))
        return
    # Fail closed before spending inference time on an unusable execution backend.
    _preflight(tasks)
    ensure_idle(endpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    root = pathlib.Path(__file__).resolve().parent.parent
    runtime = json.loads(args.runtime_manifest.read_text()) if args.runtime_manifest else None
    protocol = tasks[0].get('protocol', args.suite + '-chat-v1') if tasks else args.suite + '-chat-v1'
    manifest = {
        'type': 'manifest',
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'model': args.model,
        'endpoint': endpoint,
        'suite': args.suite,
        'task_ids': [task['id'] for task in tasks],
        'profile': profile,
        'seed': selection_seed,
        'selection_seed': selection_seed,
        'sampling_seeds': sampling_seeds,
        'repeat': args.repeat,
        'timeout': args.timeout,
        'budget': args.budget,
        'python': platform.python_version(),
        'platform': platform.platform(),
        **git_state(root),
        'source_sha256': source_digest(root),
        'runtime_manifest': runtime,
        'runtime_manifest_sha256': hashlib.sha256(args.runtime_manifest.read_bytes()).hexdigest() if args.runtime_manifest else None,
        'protocol': protocol,
    }
    started = time.monotonic()
    with args.output.open('x') as handle:
        def emit(record):
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')
            handle.flush()

        emit(manifest)
        for repeat in range(args.repeat):
            for sampling_seed, task in itertools.product(sampling_seeds, tasks):
                if time.monotonic() - started >= args.budget:
                    emit({'type': 'stop', 'reason': 'time_budget'})
                    return
                prior = ensure_idle(endpoint)
                body = build_body(args.model, task, {**profile, 'seed': sampling_seed})
                tick = time.monotonic()
                record = {
                    'type': 'result',
                    'model': args.model,
                    'task': task['id'],
                    'sampling_seed': sampling_seed,
                    'repeat': repeat,
                    'loaded_before': prior,
                    'request': body,
                }
                try:
                    remaining = max(1, args.budget - (tick - started))
                    result = complete(endpoint, body, min(args.timeout, remaining))
                    # One request today. Further turns of the same task append here
                    # before task_account so wall time and tokens stay sums.
                    account = task_account([turn_account(result, time.monotonic() - tick)])
                    record['wall_s'] = account['time']['wall_s']
                    record['tokens'] = account['tokens']
                    record['time'] = account['time']
                    record['request_accounts'] = account['requests_detail']
                    record['response'] = result
                    choice = result['choices'][0]
                    record['finish_reason'] = choice.get('finish_reason')
                    record['score'] = grade(task, choice['message'])
                    if record['finish_reason'] == 'length':
                        record['score'].update(functional_pass=False, strict_pass=False, truncated=True)
                    if args.estimate_tokens and record['tokens']['source'] is None:
                        record['token_estimate'] = _estimate(
                            endpoint, args.timeout, body['messages'], choice.get('message'),
                        )
                except Exception as exc:
                    _record_failure(record, tick)
                    record['error'] = str(exc)
                emit(record)
                progress = {
                    'task': record.get('task'),
                    'sampling_seed': sampling_seed,
                    'repeat': record.get('repeat'),
                    'wall_s': record.get('wall_s'),
                    'total_tokens': record.get('tokens', {}).get('total_tokens'),
                    'score': record.get('score'),
                    'error': record.get('error'),
                }
                print(json.dumps(progress, ensure_ascii=False), flush=True)
                if 'error' in record:
                    emit({'type': 'stop', 'reason': 'error_requires_inspection'})
                    return


def main():
    args = _parse_args()
    if args.command == 'report':
        _report(args.path)
        return
    if args.command == 'list':
        for task in load_suite(args.suite):
            print(task['id'], task['kind'])
        return
    _run(args)


if __name__ == '__main__':
    main()
