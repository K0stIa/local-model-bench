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
from bench.client import build_body
from bench.core import select_tasks
from bench.metrics import suite_efficiency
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
    if any('error' in r for r in rows):
        raise ValueError('Transport errors require separate inspection')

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
                runtime, profile = manifest['runtime_manifest'], manifest['profile']
                expected_profile = ({'temperature': 0, 'seed': 42, 'max_tokens': 4096, 'reasoning_effort': 'low'}
                                    if name == 'gptoss20' else {'temperature': 0, 'seed': 42, 'max_tokens': 2048, 'chat_template_kwargs': {'enable_thinking': False}})
                assert profile == expected_profile
                part = [r for r in rows if r.get('type') == 'result']
                for row in part:
                    assert row['repeat'] == 0 and 'error' not in row
                    assert row.get('sampling_seed', 42) == 42
                    assert row['request'] == build_body(name, tasks[row['task']], profile)
                    assert pathlib.Path(row['response']['model']).name == runtime['model_file']
                    score = row['score']
                    assert type(score['functional_pass']) is bool and type(score['strict_pass']) is bool
                    assert not score['strict_pass'] or score['functional_pass']
                    assert row['finish_reason'] != 'length' or not score['functional_pass']
                results.extend(part)
                sources.append({'result_file_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                'attempted': len(part), 'git_commit': manifest['git_commit'],
                                'source_sha256': manifest['source_sha256'], 'protocol': manifest['protocol'],
                                'request_timeout_s': manifest['timeout'], 'profile': profile,
                                'runtime': {k: runtime[k] for k in RUNTIME_KEYS if k in runtime}})
            validate_coverage(results, tasks)
            if suite == 'humanevalplus':
                assert sum(r['score']['input_cases'] for r in results) == 124253
            categories = collections.defaultdict(lambda: {'attempted': 0, 'functional': 0, 'strict': 0})
            for row in results:
                task = tasks[row['task']]
                if 'category' in task:
                    cat = categories[task['category']]
                    cat['attempted'] += 1
                    cat['functional'] += row['score']['functional_pass']
                    cat['strict'] += row['score']['strict_pass']
            all_rows.extend(results)
            suites[suite] = apply_efficiency({
                'attempted': count,
                'functional': sum(r['score']['functional_pass'] for r in results),
                'strict': sum(r['score']['strict_pass'] for r in results),
                'truncated': sum(r['finish_reason'] == 'length' for r in results),
                'transport_or_runner_errors': 0,
                'median_response_wall_s': statistics.median(r['wall_s'] for r in results),
                'median_decode_tokens_s': statistics.median(r['response']['timings']['predicted_per_second'] for r in results),
                'resource_limit_exits': [{'task': r['task'], 'returncode': r['score']['execution']['returncode'],
                                          'wall_s': r['score']['execution']['wall_s'], 'wall_timeout': r['score']['execution']['timeout']}
                                         for r in results if r['score'].get('execution', {}).get('returncode') not in (None, 0, 1)],
                'categories': dict(categories),
                'provenance': sources,
                'failed_task_ids': [r['task'] for r in results if not r['score']['functional_pass']],
            }, results)
        models[name] = {
            'suites': suites,
            'bfcl_common_60': sum(suites['bfcl']['categories'][c]['functional'] for c in ('simple_python', 'multiple', 'irrelevance')),
            **suite_efficiency(all_rows),
        }
    return {'completed_models': list(MODELS), 'pending_models': [], 'full_attempts': 1776,
            'protocol': 'adapted public/synthetic; not official leaderboard scores',
            'raw_traces_published': False, 'models': models}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', required=True, type=pathlib.Path)
    parser.add_argument('--output', required=True, type=pathlib.Path)
    args = parser.parse_args()
    payload = audit(args.input_root)
    args.output.write_text(json.dumps(payload, indent=2) + '\n')
    print('Audited six complete models: 1776 full results; smoke excluded.')

if __name__ == '__main__':
    main()
