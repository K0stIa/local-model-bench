"""Compare historical HumanEval+ JSONL scores with the current grader offline."""
import argparse
import json
from pathlib import Path

from .humanevalplus import SHA256, grade, load
from .status import Status, result_status


def _outcome(score, status):
    return {
        'status': status,
        'functional_pass': bool(score.get('functional_pass')),
        'strict_pass': bool(score.get('strict_pass')),
    }


def compare(paths, emit):
    """Emit one row per changed outcome or unavailable answer, then a summary."""
    tasks = {task['id']: task for task in load()}
    counts = dict(compared=0, changed=0, without_answer=0, new_infra_errors=0)
    for path in paths:
        with path.open(encoding='utf-8') as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get('type') == 'manifest':
                    if row.get('suite', 'humanevalplus') != 'humanevalplus':
                        raise ValueError(f'{path}:{line_number}: expected a HumanEval+ trace')
                    recorded_hash = (row.get('dataset_sha256') or {}).get('humanevalplus')
                    if recorded_hash is not None and recorded_hash != SHA256:
                        raise ValueError(f'{path}:{line_number}: HumanEval+ dataset hash differs')
                if row.get('type') != 'result':
                    continue
                attempt = {
                    'file': str(path), 'line': line_number, 'task': row['task'],
                    'model': row.get('model'), 'sampling_seed': row.get('sampling_seed'),
                    'repeat': row.get('repeat'),
                }
                if row['task'] not in tasks:
                    raise ValueError(f'{path}:{line_number}: unknown HumanEval+ task {row["task"]}')
                choices = (row.get('response') or {}).get('choices') or []
                if not choices or not isinstance(choices[0].get('message'), dict):
                    counts['without_answer'] += 1
                    emit(dict(type='without_answer', **attempt, error=row.get('error')))
                    continue
                old = row.get('score')
                if not isinstance(old, dict):
                    counts['without_answer'] += 1
                    emit(dict(type='missing_score', **attempt, error=row.get('error')))
                    continue
                new = grade(tasks[row['task']], choices[0]['message'])
                finish_reason = row.get('finish_reason', choices[0].get('finish_reason'))
                if new['status'] == Status.INFRA_ERROR:
                    counts['new_infra_errors'] += 1
                elif finish_reason == 'length':
                    new.update(status=Status.TRUNCATED, functional_pass=False, strict_pass=False)

                counts['compared'] += 1
                before, after = _outcome(old, result_status(row)), _outcome(new, new['status'])
                if before != after or new['status'] == Status.INFRA_ERROR:
                    changed = before != after
                    counts['changed'] += changed
                    emit(dict(
                        type='difference' if changed else 'infra_error', **attempt,
                        old=dict(before, execution=old.get('execution'), error=row.get('error')),
                        new=dict(after, execution=new.get('execution'),
                                 reference_cache_key=new.get('reference_cache_key'),
                                 reference_payload_sha256=new.get('reference_payload_sha256')),
                    ))
    emit(dict(type='summary', **counts))
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('traces', type=Path, nargs='+', help='historical HumanEval+ result JSONL files')
    args = parser.parse_args(argv)
    try:
        counts = compare(args.traces, lambda row: print(json.dumps(row)))
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')
    return int(not counts['compared'] or bool(counts['new_infra_errors']))


if __name__ == '__main__':
    raise SystemExit(main())
