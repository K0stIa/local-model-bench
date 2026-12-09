"""Compare recorded adapted BFCL verdicts with fresh AST verdicts from raw JSONL."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import bfcl
from .status import Status


def _records(path):
    protocol = None
    seed = 42
    with path.open(encoding='utf-8') as trace:
        for line_number, line in enumerate(trace, 1):
            if not line.strip():
                continue
            location = f'{path}:{line_number}'
            try:
                record = json.loads(line)
            except ValueError as exc:
                raise ValueError(f'{location}: {exc}') from exc
            if not isinstance(record, dict):
                raise ValueError(f'{location}: expected a JSON object')
            task_id = record.get('task')
            if record.get('type') == 'manifest':
                protocol = record.get('protocol')
                # Legacy rows were sampled with the profile's seed (42 when absent), not the
                # task-selection seed in `seed`.
                profile_seed = (record.get('profile') or {}).get('seed')
                seed = profile_seed if type(profile_seed) is int else 42
            if record.get('type') == 'result' and isinstance(task_id, str) and task_id.startswith('bfcl_'):
                yield location, record, protocol, seed


def _response_choice(record):
    if 'error' in record:
        return None
    try:
        choice = record['response']['choices'][0]
        if isinstance(choice['message'], dict):
            return choice
    except (KeyError, TypeError, IndexError):
        pass
    return None


def _table_row(*cells):
    return '| ' + ' | '.join(str(cell).replace('\\', '\\\\').replace('|', '\\|')
                             .replace('\r', ' ').replace('\n', ' ') for cell in cells) + ' |'


def disagreement_report(paths):
    """Return a Markdown summary and one row per disagreement across the traces."""
    tasks = {task['id']: task for task in bfcl.load()}
    counts = defaultdict(Counter)
    seen = set()
    disagreements = []
    for path in paths:
        for location, record, protocol, seed in _records(path):
            task_id = record['task']
            if task_id not in tasks:
                raise ValueError(f'{location}: unknown BFCL task {task_id!r}')
            model = record.get('model')
            if not isinstance(model, str) or not model:
                raise ValueError(f'{location}: missing model name')
            outcomes = counts[model]
            choice = _response_choice(record)
            if choice is None:
                outcomes['unusable'] += 1
                continue
            # Legacy rows have no sampling_seed; they were sampled with the run seed.
            key = (model, task_id, record.get('repeat'), record.get('sampling_seed', seed))
            if key in seen:
                outcomes['duplicate'] += 1
                continue
            seen.add(key)

            score = record.get('score')
            if not isinstance(score, dict):
                raise ValueError(f'{location}: missing recorded score')
            checked = bfcl.grade(tasks[task_id], choice['message'])
            error = checked['official_ast_error']
            if checked['status'] == Status.INFRA_ERROR:
                raise ValueError(f"{location}: {error['details'][0]}")
            finish = record.get('finish_reason')
            if finish is None:
                finish = choice.get('finish_reason')
            if finish == 'length' or score.get('truncated') or score.get('status') == Status.TRUNCATED:
                outcomes['truncated'] += 1
                continue
            # Only the fresh grade matters: a recorded checker exception may have
            # been fixed in the port since the trace was written.
            if isinstance(error, dict) and error.get('type') == 'checker_exception':
                outcomes['checker_exception'] += 1
                continue

            is_ast = bool(bfcl.AST_PROTOCOLS.intersection((protocol, score.get('protocol'))))
            if is_ast:
                fallback = checked['adapted_pass']
            else:
                fallback = score.get('functional_pass')
            adapted = score.get('adapted_pass', fallback)
            if type(adapted) is not bool:
                raise ValueError(f'{location}: missing recorded adapted verdict')
            official = checked['official_ast_pass']
            outcomes[adapted, official] += 1
            recorded_official = score.get('official_ast_pass')
            if is_ast and type(recorded_official) is bool and recorded_official != official:
                outcomes['official_ast_drift'] += 1
            if adapted != official:
                note = checked.get('official_ast_note')
                reason = (error['details'][0] if error
                          else 'Official AST accepted the response.' + (f' ({note})' if note else ''))
                disagreements.append(_table_row(model, task_id, record.get('repeat', ''),
                                                'pass' if adapted else 'fail',
                                                'pass' if official else 'fail', reason))

    if not counts:
        raise ValueError('No BFCL results found in the supplied traces')

    lines = [
        '## BFCL grader comparison', '',
        _table_row('Model', 'Compared', 'Both pass', 'Both fail', 'Adapted only', 'Official AST only',
                   'Truncated', 'No usable response', 'Duplicates', 'Checker exceptions', 'Official AST drift'),
        _table_row('---', *['---:'] * 10),
    ]
    for model, outcomes in sorted(counts.items()):
        verdicts = [outcomes[key] for key in ((True, True), (False, False), (True, False), (False, True))]
        lines.append(_table_row(model, sum(verdicts), *verdicts, outcomes['truncated'],
                                outcomes['unusable'], outcomes['duplicate'], outcomes['checker_exception'],
                                outcomes['official_ast_drift']))
    lines.extend(['', '### Disagreements', ''])
    if disagreements:
        lines.extend(['| Model | Task | Repeat | Adapted | Official AST | Reason |',
                      '| --- | --- | ---: | --- | --- | --- |', *disagreements])
    else:
        lines.append('No disagreements in the supplied traces.')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths', metavar='TRACE.jsonl', type=Path, nargs='+')
    args = parser.parse_args()
    try:
        report = disagreement_report(args.paths)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(report, end='')


if __name__ == '__main__':
    main()
