"""Audit local complete or resumed traces; export only aggregate allowlisted data."""
import argparse
import collections
import hashlib
import json
import pathlib
import statistics
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from bench import bfcl
from bench.client import build_body
from bench.core import select_tasks
from bench.metrics import suite_efficiency
from bench.reporting import WILSON_NOTE, format_wilson_rate, pass_at_1_intervals, wilson_95_bounds
from bench.status import Status, candidate_execution, result_status, status_metrics
from bench.suites import load_suite

MODELS = ('qwen35', 'gemma26', 'laguna', 'gptoss20', 'qwen27', 'gemma12')
SUITES = {'humanevalplus': 164, 'bfcl': 100, 'assist-mini': 32}
RUNTIME_KEYS = ('model_file', 'sha256', 'size_bytes', 'runtime_version',
                'runtime_binary_sha256', 'backend', 'flags', 'kv', 'mtp',
                'reasoning_track', 'chat_template_caps', 'observed_context',
                'observed_slots', 'numpy', 'python', 'sandbox')

def apply_efficiency(summary, rows):
    """Attach token and time aggregates. Missing measurements stay null."""
    annotated = dict(summary)
    annotated.update(suite_efficiency(rows))
    return annotated


def validate_coverage(rows, expected):
    ids = [r['task'] for r in rows]
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError('Incomplete or duplicate task coverage')
    # Publication gate: any runner/transport error, including a recorded
    # infra_error, needs separate inspection before an aggregate is exported.
    if any('error' in r for r in rows):
        raise ValueError('Transport errors require separate inspection')


def score_metrics(rows):
    counts = {
        'attempted': len(rows),
        'functional': sum(r['score']['functional_pass'] for r in rows),
        'strict': sum(r['score']['strict_pass'] for r in rows),
        **status_metrics(rows),
    }
    counts.update(pass_at_1_intervals(counts))
    for key in ('functional', 'strict'):
        counts[f'{key}_wilson_95'] = wilson_95_bounds(counts[key], counts['attempted'])
    return counts


PROTOCOL_SUITE_NAMES = {'bfcl': 'BFCL', 'humanevalplus': 'HumanEval+'}


def audit(root):
    models = {}
    for name in MODELS:
        suites = {}
        all_rows = []
        for suite, count in SUITES.items():
            tasks = {t['id']: t for t in select_tasks(load_suite(suite), count, 42)}
            results, sources = [], []
            for path in sorted((root / name).glob('full-' + suite + '*.jsonl')):
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                manifest = rows[0]
                assert manifest['type'] == 'manifest'
                assert manifest['seed'] == 42 and manifest['repeat'] == 1
                assert manifest.get('selection_seed', 42) == 42
                assert manifest.get('sampling_seeds', [42]) == [42]
                protocol = manifest['protocol']
                if suite in PROTOCOL_SUITE_NAMES and sources:
                    expected_protocol = sources[0]['protocol']
                    if protocol != expected_protocol:
                        label = PROTOCOL_SUITE_NAMES[suite]
                        raise AssertionError(
                            f'{name}: mixed {label} protocols in {path.name}: {expected_protocol!r} and {protocol!r}')
                runtime, profile = manifest['runtime_manifest'], manifest['profile']
                expected_profile = ({'temperature': 0, 'seed': 42, 'max_tokens': 4096, 'reasoning_effort': 'low'}
                                    if name == 'gptoss20' else {'temperature': 0, 'seed': 42, 'max_tokens': 2048, 'chat_template_kwargs': {'enable_thinking': False}})
                assert profile == expected_profile
                part = [r for r in rows if r.get('type') == 'result']
                for row in part:
                    task = tasks[row['task']]
                    assert row['repeat'] == 0
                    assert row.get('sampling_seed', 42) == 42
                    assert row['request'] == build_body(name, task, profile)
                    if 'error' not in row:
                        assert pathlib.Path(row['response']['model']).name == runtime['model_file']
                    score = row['score']
                    assert type(score['functional_pass']) is bool and type(score['strict_pass']) is bool
                    assert not score['strict_pass'] or score['functional_pass']
                    if 'status' in score:
                        assert (result_status(row) == Status.PASS) == score['functional_pass']
                    assert row.get('finish_reason') != 'length' or not score['functional_pass']
                    if 'error' in row:
                        assert not score['functional_pass']
                    if suite == 'humanevalplus' and ('error' not in row or 'input_cases' in score):
                        source = task['source']
                        assert score['input_cases'] == len(source['base_input']) + len(source['plus_input'])
                results.extend(part)
                sources.append({'result_file_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                'attempted': len(part), 'git_commit': manifest['git_commit'],
                                'source_sha256': manifest['source_sha256'], 'protocol': protocol,
                                'request_timeout_s': manifest['timeout'], 'profile': profile,
                                'runtime': {k: runtime[k] for k in RUNTIME_KEYS if k in runtime}})
            validate_coverage(results, tasks)
            categories = collections.defaultdict(list)
            for row in results:
                task = tasks[row['task']]
                if 'category' in task:
                    categories[task['category']].append(row)
            measured = [r for r in results if 'error' not in r]
            failed = {r['task']: result_status(r) for r in results if not r['score']['functional_pass']}
            resource_exits = []
            for row in results:
                execution = candidate_execution(row['score'])
                if execution.get('returncode') not in (None, 0, 1):
                    resource_exits.append({
                        'task': row['task'], 'status': result_status(row),
                        'returncode': execution['returncode'], 'wall_s': execution['wall_s'],
                        'wall_timeout': execution['timeout'],
                    })
            all_rows.extend(results)
            suites[suite] = apply_efficiency({
                **score_metrics(results),
                'length_finishes': sum(r.get('finish_reason') == 'length' for r in results),
                'transport_or_runner_errors': sum('error' in r for r in results),
                'median_response_wall_s': statistics.median(r['wall_s'] for r in measured) if measured else None,
                'median_decode_tokens_s': statistics.median(
                    r['response']['timings']['predicted_per_second'] for r in measured
                ) if measured else None,
                'resource_limit_exits': resource_exits,
                'categories': {category: score_metrics(rows) for category, rows in categories.items()},
                'provenance': sources,
                'failed_task_ids': list(failed),
                'failed_task_statuses': failed,
            }, results)
        models[name] = {
            'suites': suites,
            'bfcl_protocol': suites['bfcl']['provenance'][0]['protocol'],
            'bfcl_common_60': sum(suites['bfcl']['categories'][c]['functional'] for c in ('simple_python', 'multiple', 'irrelevance')),
            **suite_efficiency(all_rows),
        }
    for suite in SUITES:
        if suite not in PROTOCOL_SUITE_NAMES:
            continue
        label = PROTOCOL_SUITE_NAMES[suite]
        protocols = {model['suites'][suite]['provenance'][0]['protocol'] for model in models.values()}
        if len(protocols) != 1:
            raise ValueError(f'Models use different {label} protocols: ' + ', '.join(sorted(protocols)))
    protocols = {model['bfcl_protocol'] for model in models.values()}
    return {'completed_models': list(MODELS), 'pending_models': [], 'full_attempts': 1776,
            'protocol': (BFCL_AST_LABEL if protocols and protocols <= bfcl.AST_PROTOCOLS else ADAPTED_LABEL),
            'raw_traces_published': False, 'models': models}

ADAPTED_LABEL = 'adapted public/synthetic; not official leaderboard scores'
BFCL_AST_LABEL = 'adapted public/synthetic benchmarks (BFCL graded with the official AST checker port, see bfcl_protocol); not official leaderboard scores'


def markdown_report(payload):
    """Render each suite and category with the same bounds as the JSON summary."""
    lines = [
        WILSON_NOTE,
        '',
        '| Model | Suite | Category | Functional | Strict | pass@1 without exclusions | pass@1 with exclusions |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: |',
    ]
    for model, result in payload['models'].items():
        for suite, summary in result['suites'].items():
            for category, counts in [('All tasks', summary), *summary['categories'].items()]:
                n = counts['attempted']
                rates = (
                    ('functional', counts['functional'] / n if n else None),
                    ('strict', counts['strict'] / n if n else None),
                    ('pass_at_1_without_exclusions', counts['pass_at_1_without_exclusions']),
                    ('pass_at_1_with_exclusions', counts['pass_at_1_with_exclusions']),
                )
                cells = [format_wilson_rate(rate, counts[f'{key}_wilson_95']) for key, rate in rates]
                lines.append('| ' + ' | '.join([model, suite, category, *cells]) + ' |')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', required=True, type=pathlib.Path)
    parser.add_argument('--output', required=True, type=pathlib.Path)
    parser.add_argument('--format', choices=('json', 'markdown'), default='json',
                        help='Output format (default: json)')
    args = parser.parse_args()
    payload = audit(args.input_root)
    output = markdown_report(payload) if args.format == 'markdown' else json.dumps(payload, indent=2) + '\n'
    args.output.write_text(output)
    print('Audited six complete models: 1776 full results; smoke excluded.')

if __name__ == '__main__':
    main()
