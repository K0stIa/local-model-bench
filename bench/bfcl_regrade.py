"""Compare recorded adapted BFCL verdicts with fresh AST verdicts from raw JSONL."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import bfcl
from .status import Status


def _records(path):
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
            if record.get('type') == 'result' and isinstance(task_id, str) and task_id.startswith('bfcl_'):
                yield location, record


def _compare(task, record):
    try:
        choice = record['response']['choices'][0]
        message = choice['message']
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError('missing raw response choices[0].message') from exc

    score = record.get('score')
    if not isinstance(score, dict):
        raise ValueError('missing recorded score')
    adapted = score.get('adapted_pass', score.get('functional_pass'))
    if type(adapted) is not bool:
        raise ValueError('missing recorded adapted verdict')

    checked = bfcl.grade(task, message)
    error = checked['official_ast_error']
    if checked['status'] == Status.INFRA_ERROR:
        raise ValueError(error['details'][0])
    finish = record.get('finish_reason', choice.get('finish_reason'))
    if finish == 'length' or score.get('truncated'):
        return False, False, ''
    reason = error['details'][0] if error else 'Official AST accepted the response.'
    return adapted, checked['official_ast_pass'], reason


def _table_row(*cells):
    return '| ' + ' | '.join(str(cell).replace('\\', '\\\\').replace('|', '\\|')
                             .replace('\r', ' ').replace('\n', ' ') for cell in cells) + ' |'


def disagreement_report(paths):
    """Return a Markdown summary and one row per disagreement across the traces."""
    tasks = {task['id']: task for task in bfcl.load()}
    counts = defaultdict(Counter)
    disagreements = []
    for path in paths:
        for location, record in _records(path):
            task_id = record['task']
            if task_id not in tasks:
                raise ValueError(f'{location}: unknown BFCL task {task_id!r}')
            model = record.get('model')
            if not isinstance(model, str) or not model:
                raise ValueError(f'{location}: missing model name')
            try:
                adapted, official, reason = _compare(tasks[task_id], record)
            except ValueError as exc:
                raise ValueError(f'{location}: {exc}') from exc
            counts[model][adapted, official] += 1
            if adapted != official:
                disagreements.append(_table_row(model, task_id, record.get('repeat', ''),
                                                'pass' if adapted else 'fail',
                                                'pass' if official else 'fail', reason))

    if not counts:
        raise ValueError('No BFCL results found in the supplied traces')

    lines = [
        '## BFCL grader comparison', '',
        '| Model | Compared | Both pass | Both fail | Adapted only | Official AST only |',
        '| --- | ---: | ---: | ---: | ---: | ---: |',
    ]
    for model, outcomes in sorted(counts.items()):
        lines.append(_table_row(model, outcomes.total(), outcomes[True, True], outcomes[False, False],
                                outcomes[True, False], outcomes[False, True]))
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
