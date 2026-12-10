"""Local-only model benchmark. Generated code runs in bubblewrap."""
import argparse
import datetime
import itertools
import json
import pathlib
import platform
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError

from .client import DEFAULT_SAMPLING_SEED, build_body, complete, count_tokens, ensure_idle, generation_settings, validate_endpoint
from .core import select_tasks
from .manifest import SCHEMA, dataset_digests, load_runtime_manifest, runtime_errors, schema_errors
from .metadata import git_state, source_digest
from .metrics import ESTIMATE_LABEL, build_token_estimate, grading_time, suite_efficiency, task_account, turn_account
from .reporting import WILSON_NOTE, format_rate_interval, pass_at_1_intervals
from .stats import summarize_seeds
from .status import Status, status_metrics
from .suites import grade, load_suite

# 0xFFFFFFFF is llama.cpp's LLAMA_DEFAULT_SEED (random), so it is excluded too.
MAX_SAMPLING_SEED = 2**32 - 2
SUITES = ('custom', 'humaneval', 'humanevalplus', 'bfcl', 'assist-mini')


def _report(path, output_format='json'):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    scores = [row for row in rows if row.get('type') == 'result']
    efficiency = suite_efficiency(scores)
    payload = {
        'attempted': len(scores),
        'functional': sum(bool(row.get('score', {}).get('functional_pass')) for row in scores),
        'strict': sum(bool(row.get('score', {}).get('strict_pass')) for row in scores),
        'errors': sum('error' in row for row in scores),
        'length_finishes': sum(row.get('finish_reason') == 'length' for row in scores),
        'wall_seconds': sum(row['wall_s'] for row in scores),
        'tokens': efficiency['tokens'],
        'time': efficiency['time'],
        **status_metrics(scores),
    }
    payload.update(pass_at_1_intervals(payload))
    seed_summary = payload['seed_summary'] = summarize_seeds(rows)
    if output_format == 'markdown':
        print(WILSON_NOTE)
        print('\n| Metric | Proportion |\n| --- | ---: |')
        for mode in ('without', 'with'):
            key = f'pass_at_1_{mode}_exclusions'
            cell = format_rate_interval(payload[key], payload[f'{key}_wilson_95'])
            print(f'| pass@1 {mode} exclusions | {cell} |')
        mean = seed_summary['mean']
        interval = seed_summary['bootstrap_ci']
        if interval is None:
            value = 'n/a' if mean is None else f'{mean:.4f}'
            reason = seed_summary['bootstrap_ci_unavailable_reason']
            cell = f'{value} (CI unavailable: {reason})'
        else:
            cell = format_rate_interval(mean, interval)
        print(f'\nMean functional pass@1 across seeds (95% task-bootstrap CI): {cell}')
        print(f'{seed_summary["n_tasks"]} retained tasks; '
              f'{seed_summary["bootstrap_draws_used"]}/{seed_summary["bootstrap_draws_requested"]} '
              f'usable draws. Method: {seed_summary["method"]}.')
        for item in seed_summary['per_seed']:
            seed = item['sampling_seed']
            label = seed if seed is not None else 'unknown'
            print(f'- Seed {label}: {item["pass_at_1"]:.4f} ({item["n_tasks"]} tasks)')
        sd = seed_summary['seed_sd']
        if sd is None:
            print('Model noise (between-seed SD and range): n/a')
        else:
            low, high = seed_summary['seed_range']
            print(f'Model noise (between-seed SD and range): {sd:.4f}, [{low:.4f}; {high:.4f}]')
    else:
        print(json.dumps(payload, indent=2))


def _is_timeout(exc):
    return isinstance(exc, TimeoutError) or (
        isinstance(exc, URLError) and not isinstance(exc, HTTPError)
        and isinstance(exc.reason, TimeoutError)
    )


def _compare(args):
    from dataclasses import asdict
    from math import comb
    from .stats import comparability_warnings, compare_runs, read_run

    if len(args.paths) < 2:
        args.error('compare requires at least two JSONL files')
    family_size = comb(len(args.paths), 2)
    family_size_source = 'implicit' if args.family_size is None else 'explicit'
    if args.family_size is not None and args.family_size != family_size:
        args.error(f'--family-size {args.family_size} does not match the unordered pair count '
                   f'of {family_size} from {len(args.paths)} input files; supply all files in the planned family')
    try:
        runs = [read_run(path) for path in args.paths]
        comparisons = compare_runs(runs, args.primary_seed)
    except (OSError, ValueError) as exc:
        args.error(str(exc))
    for warning in comparability_warnings(runs):
        print(f'warning: {warning}', file=sys.stderr)

    if args.json:
        bases = {'majority': 'task_majority_over_seeds_and_repeats', 'seed': 'task_majority_over_repeats'}
        runs_by_path = {str(run.path): run for run in runs}

        def budget_failures(path, seed):
            run = runs_by_path[path]
            if seed is None:
                return run.time_budget_failures
            return run.budget_failures_by_seed.get(seed, 0)

        print(json.dumps([dict(asdict(row), verdict=row.verdict, incomplete=row.incomplete,
                               unevaluable=row.unevaluable, test_basis=bases.get(row.analysis),
                               family_size=family_size if row.p is not None else None,
                               family_size_source=family_size_source,
                               time_budget_failures={'a': budget_failures(row.file_a, row.sampling_seed),
                                                     'b': budget_failures(row.file_b, row.sampling_seed)})
                          for row in comparisons], indent=2))
        return

    if family_size_source == 'implicit':
        print(f'note: Holm family size is {family_size} (implicit, from the supplied files); '
              'use --family-size to check the planned size', file=sys.stderr)
    for row in comparisons:
        label = f'seed {row.sampling_seed}' if row.sampling_seed is not None else row.analysis
        label += ' CLAIM' if row.role == 'claim' else ''
        label += ' sensitivity' if row.role == 'sensitivity' and row.analysis != 'mean' else ''
        if row.analysis == 'mean':
            label = 'mean Δ, descriptive'
        delta = f'{row.delta_pp:+.2f} pp' if row.delta_pp is not None else 'n/a'
        notes = []
        if not row.retained:
            notes.append('unevaluable')
        if row.incomplete:
            notes.append('underpowered / incomplete')
        note = f' ({", ".join(notes)})' if notes else ''
        counts = (f'b={row.b} c={row.c} p={row.p:.6g} p_holm={row.p_holm:.6g} '
                  if row.p is not None else '')
        print(f'{row.file_a} vs {row.file_b} [{label}] {counts}Δ={delta} '
              f'retained={row.retained} dropped={row.dropped} {row.verdict}{note}')


def _parse_sampling_seeds(value):
    try:
        seeds = [int(part) for part in value.split(',')]
    except ValueError as exc:
        raise argparse.ArgumentTypeError('expected a comma-separated list of integers') from exc
    if len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError('sampling seeds must be unique')
    # llama.cpp treats a negative seed (e.g. -1) as "pick a random seed", which
    # would make the attempt irreproducible.
    if any(not 0 <= seed <= MAX_SAMPLING_SEED for seed in seeds):
        raise argparse.ArgumentTypeError(f'sampling seeds must be integers from 0 to {MAX_SAMPLING_SEED}')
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
    run.add_argument('--require-full-manifest', action='store_true',
                     help='Reject incomplete run provenance before contacting the endpoint')
    run.add_argument('--dry-run', action='store_true')
    run.add_argument(
        '--estimate-tokens',
        action='store_true',
        help='When usage is missing, store a labeled /tokenize estimate. It is not counted as usage.',
    )
    warm = sub.add_parser('warm-cache', help='Generate sandbox reference payloads without a model')
    warm.add_argument('--suite', choices=SUITES, required=True)
    warm.add_argument('--limit', type=int, default=20)
    warm.add_argument('--seed', type=int, default=42)
    warm.add_argument('--cache-dir', type=pathlib.Path)
    listing = sub.add_parser('list')
    listing.add_argument('--suite', choices=SUITES, default='custom')
    report = sub.add_parser('report')
    report.add_argument('path', type=pathlib.Path)
    report.add_argument('--format', choices=('json', 'markdown'), default='json',
                        help='Output format (default: json)')
    compare = sub.add_parser('compare', help='Compare paired results with exact McNemar and Holm')
    compare.add_argument('paths', type=pathlib.Path, nargs='+', metavar='JSONL',
                         help='Two or more result files from the same suite')
    compare.add_argument('--json', action='store_true', help='Print comparisons as JSON')
    compare.add_argument('--family-size', type=int, metavar='N',
                         help='Require N unordered file pairs in each Holm family')
    compare.add_argument('--primary-seed', type=int, default=None,
                         help='Sampling seed whose rows are marked CLAIM (default: the manifests\' common '
                              'first seed, else 42, else the smallest seed)')
    matrix = sub.add_parser('report-matrix', help='Generate a publication comparison matrix')
    matrix.add_argument('paths', nargs='+', metavar='JSONL')
    matrix.add_argument('--family-size', type=int, metavar='N',
                        help='Require N unordered file pairs in the Holm family')
    matrix.add_argument('--primary-seed', type=int)
    matrix.add_argument('--format', choices=('markdown', 'json'), default='markdown')
    matrix.add_argument('--output', type=pathlib.Path)
    args = parser.parse_args(argv)
    args.error = parser.error
    return args


def _preflight(tasks):
    """Probe the sandbox and return the interpreter/NumPy versions it reports."""
    # Import at call time so the sandbox probe can patch bench.sandbox.execute,
    # and so list/report do not load the execution helper.
    if not any(task['kind'] in ('code', 'humaneval', 'humanevalplus') for task in tasks):
        return {}
    from .sandbox import execute
    uses_numpy = any(task['kind'] == 'humanevalplus' for task in tasks)
    probe = 'import numpy as np\nassert np.allclose([1.0],[1.0])' if uses_numpy else 'assert True'
    probe += '\nimport platform\nprint("sandbox_python", platform.python_version())'
    if uses_numpy:
        probe += '\nprint("numpy", np.__version__)'
    check = execute(probe)
    if not check['passed']:
        raise RuntimeError('Sandbox preflight failed: ' + check.get('stderr', ''))
    return dict(line.split(' ', 1) for line in check.get('stdout', '').splitlines()
                if line.startswith(('sandbox_python ', 'numpy ')))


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
    """Return (selection seed, sampling seeds).

    The deprecated --seed keeps its historical meaning (task selection only;
    the request seed comes from the profile) and cannot be combined with the
    split flags, so adding a flag never silently changes the request seed.
    """
    if args.seed is not None and (args.selection_seed is not None or args.sampling_seeds is not None):
        args.error('--seed is deprecated and cannot be combined with --selection-seed/--sampling-seeds')
    selection_seed = next((s for s in (args.selection_seed, args.seed) if s is not None), 42)
    if args.sampling_seeds is not None:
        return selection_seed, args.sampling_seeds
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
    runtime = runtime_sha256 = None
    if not args.dry_run or args.require_full_manifest:
        try:
            runtime, runtime_sha256 = load_runtime_manifest(args.runtime_manifest)
        except (OSError, ValueError) as error:
            args.error(f'cannot read --runtime-manifest: {error}')
        if args.require_full_manifest:
            if args.runtime_manifest is None:
                args.error('incomplete run manifest: --require-full-manifest needs --runtime-manifest')
            errors = runtime_errors(runtime)
            if errors:
                args.error('incomplete run manifest in --runtime-manifest: ' + ', '.join(errors))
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
    versions = _preflight(tasks)
    uses_sandbox = any(task['kind'] in ('code', 'humaneval', 'humanevalplus') for task in tasks)
    uses_numpy = any(task['kind'] == 'humanevalplus' for task in tasks)
    root = pathlib.Path(__file__).resolve().parent.parent
    task_ids = [task['id'] for task in tasks]
    # Effective request settings. With several sampling seeds the seed varies per
    # attempt, so `generation.seed` is null and `attempts[].seed` is authoritative.
    generation = generation_settings({**profile, 'seed': sampling_seeds[0]})
    if len(sampling_seeds) > 1:
        generation['seed'] = None
    protocol = tasks[0].get('protocol', args.suite + '-chat-v1') if tasks else args.suite + '-chat-v1'
    manifest = {
        'type': 'manifest',
        'manifest_version': 1,
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'model': args.model,
        'endpoint': endpoint,
        'suite': args.suite,
        'task_ids': task_ids,
        'profile': profile,
        'seed': selection_seed,
        'selection_seed': selection_seed,
        'sampling_seeds': sampling_seeds,
        'repeat': args.repeat,
        'timeout': args.timeout,
        'budget': args.budget,
        'generation': generation,
        'attempts': [{'task': task_id, 'repeat': repeat, 'seed': sampling_seed}
                     for repeat in range(args.repeat)
                     for sampling_seed, task_id in itertools.product(sampling_seeds, task_ids)],
        'dataset_sha256': dataset_digests(root),
        'python': platform.python_version(),
        'sandbox_python': versions.get('sandbox_python'),
        'numpy': versions.get('numpy'),
        'platform': platform.platform(),
        **git_state(root),
        'source_sha256': source_digest(root),
        'runtime_manifest': runtime,
        'runtime_manifest_sha256': runtime_sha256,
        'protocol': protocol,
    }
    errors = schema_errors(manifest, SCHEMA)
    for needed, key in ((uses_sandbox, 'sandbox_python'), (uses_numpy, 'numpy')):
        if needed and manifest[key] is None:
            errors.append(f'manifest.{key} version missing from sandbox preflight')
    if errors:
        message = 'incomplete run manifest: ' + ', '.join(errors)
        if args.require_full_manifest:
            args.error(message)
        print('warning: ' + message, file=sys.stderr)
    ensure_idle(endpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with args.output.open('x', encoding='utf-8') as handle:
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
                remaining = max(1, args.budget - (tick - started))
                request_timeout = min(args.timeout, remaining)
                request_pending = True
                try:
                    result = complete(endpoint, body, request_timeout)
                    request_pending = False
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
                    message = choice['message']
                    grading_started = time.monotonic()
                    try:
                        score = record['score'] = grade(task, message)
                    finally:
                        record['time'].update(grading_time(record['wall_s'], time.monotonic() - grading_started))
                    if score['status'] == Status.INFRA_ERROR:
                        execution = score.get('execution', {})
                        reason = score.get('status_reason') or execution.get('status_reason', 'Grader infrastructure failure')
                        stderr = execution.get('stderr') or execution.get('reference', {}).get('stderr') or ''
                        record['error'] = (reason + ' ' + stderr[-500:]).rstrip()
                    elif record['finish_reason'] == 'length':
                        score.update(functional_pass=False, strict_pass=False, truncated=True,
                                     status=Status.TRUNCATED)
                    if args.estimate_tokens and record['tokens']['source'] is None:
                        record['token_estimate'] = _estimate(
                            endpoint, args.timeout, body['messages'], choice.get('message'),
                        )
                except Exception as exc:
                    interrupted = None
                    if request_pending and request_timeout < args.timeout and _is_timeout(exc):
                        elapsed = time.monotonic() - started
                        if elapsed >= args.budget:
                            interrupted = {
                                'task': task['id'], 'sampling_seed': sampling_seed,
                                'repeat': repeat, 'elapsed_s': elapsed,
                                'request_timeout_s': request_timeout,
                            }
                    _record_failure(record, tick)
                    record['error'] = str(exc)
                    record['score'] = dict(functional_pass=False, strict_pass=False,
                                           status=Status.INFRA_ERROR)
                    if interrupted is not None:
                        record['score']['budget_interrupted'] = True
                        emit(record)
                        emit({'type': 'stop', 'reason': 'time_budget', 'interrupted': interrupted})
                        return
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


def _warm_cache(args):
    if args.suite != 'humanevalplus':
        print(f'{args.suite}: no cache needed')
        return 0

    from . import humanevalplus

    started = time.monotonic()
    directory = args.cache_dir if args.cache_dir is not None else humanevalplus.cache_directory()
    try:
        humanevalplus.prepare_cache(directory)
        with tempfile.TemporaryFile(dir=directory):
            pass
    except OSError as error:
        print(f'Cannot write reference cache {directory}: {error}', file=sys.stderr)
        return 1

    tasks = select_tasks(load_suite(args.suite), args.limit, args.seed)
    counts = dict.fromkeys(('generated', 'already cached', 'failed', 'no reference needed'), 0)
    for task in tasks:
        task_started = time.monotonic()
        outcome, failure = humanevalplus.warm_reference(task, directory)
        counts[outcome] += 1
        detail = ''
        if failure is not None:
            diagnostic = failure.get('stderr') or (failure.get('reference') or {}).get('stderr')
            detail = f": {failure['status_reason']}"
            if diagnostic:
                detail += f' ({diagnostic.strip()})'
        print(f"{task['id']}: {outcome} ({time.monotonic() - task_started:.3f}s){detail}", flush=True)
    summary = ', '.join(f'{name}={count}' for name, count in counts.items())
    print(f'Total: {summary}; wall={time.monotonic() - started:.3f}s')
    return int(counts['failed'] > 0)


def main():
    args = _parse_args()
    if args.command == 'warm-cache':
        return _warm_cache(args)
    if args.command == 'report':
        _report(args.path, args.format)
        return
    if args.command == 'list':
        for task in load_suite(args.suite):
            print(task['id'], task['kind'])
        return
    if args.command == 'compare':
        _compare(args)
        return
    if args.command == 'report-matrix':
        from .report_matrix import load_matrix, markdown_report

        try:
            if args.output and args.output.resolve() in {pathlib.Path(path).resolve() for path in args.paths}:
                raise ValueError('--output must differ from the result files')
            matrix = load_matrix(args.paths, args.primary_seed, family_size=args.family_size)
            if matrix['family_size_source'] == 'implicit':
                print(f"note: Holm family size is {matrix['family_size']} (implicit, from the supplied files); "
                      'use --family-size to check the planned size', file=sys.stderr)
            text = (json.dumps(matrix, indent=2, ensure_ascii=False) + '\n'
                    if args.format == 'json' else markdown_report(matrix))
            if args.output:
                args.output.write_text(text, encoding='utf-8')
            else:
                sys.stdout.write(text)
        except (OSError, ValueError) as exc:
            args.error(str(exc))
        return
    _run(args)


if __name__ == '__main__':
    sys.exit(main())
