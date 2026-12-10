"""Token and time accounting for benchmark attempts.

Token counts come from the OpenAI-compatible ``usage`` object. A missing
``usage`` object is null. Counts in llama.cpp ``timings`` are not a substitute:
``prompt_n`` can be only the tokens computed after a cache hit. A ``/tokenize``
estimate is stored separately and never copied into the usage fields.

Completion tokens include reasoning tokens when the server total proves they
were reported outside ``completion_tokens``:
``total_tokens == prompt_tokens + completion_tokens + reasoning_tokens``.
When the total already equals prompt plus completion, the reported completion
count is kept (OpenAI includes reasoning in that count). When the total is
absent or matches neither identity, the reported numbers are kept unchanged.
"""
import json
import math
import statistics

ESTIMATE_LABEL = (
    'tokenizer estimate via /tokenize; not server usage; '
    'raw text, not the rendered chat template'
)


def _whole_number(value):
    if isinstance(value, bool) or type(value) not in (int, float):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return int(value)


def _seconds(value):
    if isinstance(value, bool) or type(value) not in (int, float):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return float(value)


def _reasoning_count(usage):
    details = usage.get('completion_tokens_details')
    candidates = []
    if isinstance(details, dict):
        candidates.append(details.get('reasoning_tokens'))
        candidates.append(details.get('thinking_tokens'))
    candidates.append(usage.get('reasoning_tokens'))
    candidates.append(usage.get('thinking_tokens'))
    for value in candidates:
        parsed = _whole_number(value)
        if parsed is not None:
            return parsed
    return None


def usage_from_response(response):
    """Return token counts for one HTTP response.

    ``source`` is ``usage`` only when that object was present. Individual
    fields stay null when they are missing or not a whole number.
    """
    blank = {
        'prompt_tokens': None,
        'completion_tokens': None,
        'reasoning_tokens': None,
        'total_tokens': None,
        'source': None,
        'usage_consistent': None,
    }
    if not isinstance(response, dict):
        return blank
    usage = response.get('usage')
    if not isinstance(usage, dict):
        return blank
    prompt = _whole_number(usage.get('prompt_tokens'))
    completion = _whole_number(usage.get('completion_tokens'))
    total = _whole_number(usage.get('total_tokens'))
    reasoning = _reasoning_count(usage)
    consistent = None
    if prompt is not None and completion is not None and total is not None:
        separate = (
            reasoning is not None
            and reasoning > 0
            and total == prompt + completion + reasoning
        )
        if separate:
            completion += reasoning
            consistent = True
        elif total == prompt + completion and (reasoning is None or reasoning <= completion):
            consistent = True
        else:
            consistent = False
    return {
        'prompt_tokens': prompt,
        'completion_tokens': completion,
        'reasoning_tokens': reasoning,
        'total_tokens': total,
        'source': 'usage',
        'usage_consistent': consistent,
    }


def server_time_from_response(response):
    """Prefill and decode seconds from llama.cpp timings, else null."""
    timing = {'prefill_s': None, 'decode_s': None}
    if not isinstance(response, dict):
        return timing
    raw = response.get('timings')
    if not isinstance(raw, dict):
        return timing
    prompt_ms = _seconds(raw.get('prompt_ms'))
    predicted_ms = _seconds(raw.get('predicted_ms'))
    if prompt_ms is not None:
        timing['prefill_s'] = prompt_ms / 1000.0
    if predicted_ms is not None:
        timing['decode_s'] = predicted_ms / 1000.0
    return timing


def turn_account(response, wall_s):
    """Account for one request. ``wall_s`` is client-measured and may be null."""
    usage = usage_from_response(response)
    timing = server_time_from_response(response)
    return {
        'wall_s': _seconds(wall_s),
        'prefill_s': timing['prefill_s'],
        'decode_s': timing['decode_s'],
        'prompt_tokens': usage['prompt_tokens'],
        'completion_tokens': usage['completion_tokens'],
        'reasoning_tokens': usage['reasoning_tokens'],
        'total_tokens': usage['total_tokens'],
        'source': usage['source'],
        'usage_consistent': usage['usage_consistent'],
    }


def _sum_complete(values):
    if any(value is None for value in values):
        return None
    return sum(values)


def grading_time(wall_s, elapsed_s):
    grading_s = None if elapsed_s is None else round(elapsed_s, 4)
    return {
        'grading_s': grading_s,
        'total_task_s': None if wall_s is None or grading_s is None else round(wall_s + grading_s, 4),
    }


def task_account(turns):
    """Sum every request used to solve one task.

    A missing count on any request makes that task total null. A partial sum
    would understate the tokens or the time the task spent.
    """
    if not turns:
        raise ValueError('task has no requests')
    reasoning_values = [turn['reasoning_tokens'] for turn in turns]
    reasoning = None if any(value is None for value in reasoning_values) else sum(reasoning_values)
    sources = {turn['source'] for turn in turns}
    consistent_values = [turn['usage_consistent'] for turn in turns]
    if any(value is False for value in consistent_values):
        consistent = False
    elif any(value is None for value in consistent_values):
        consistent = None
    else:
        consistent = True
    wall = _sum_complete([turn['wall_s'] for turn in turns])
    prefill = _sum_complete([turn['prefill_s'] for turn in turns])
    decode = _sum_complete([turn['decode_s'] for turn in turns])
    has_server_time = prefill is not None or decode is not None
    return {
        'tokens': {
            'prompt_tokens': _sum_complete([turn['prompt_tokens'] for turn in turns]),
            'completion_tokens': _sum_complete([turn['completion_tokens'] for turn in turns]),
            'reasoning_tokens': reasoning,
            'total_tokens': _sum_complete([turn['total_tokens'] for turn in turns]),
            'source': 'usage' if sources == {'usage'} else None,
            'requests': len(turns),
            'usage_consistent': consistent,
        },
        'time': {
            'wall_s': None if wall is None else round(wall, 4),
            'prefill_s': None if prefill is None else round(prefill, 6),
            'decode_s': None if decode is None else round(decode, 6),
            'requests': len(turns),
            'prefill_decode_source': 'timings' if has_server_time else None,
            'grading_s': None,
            'total_task_s': None,
        },
        'requests_detail': [_public_turn(turn) for turn in turns],
    }


def _public_turn(turn):
    return {
        'wall_s': None if turn['wall_s'] is None else round(turn['wall_s'], 4),
        'prefill_s': None if turn['prefill_s'] is None else round(turn['prefill_s'], 6),
        'decode_s': None if turn['decode_s'] is None else round(turn['decode_s'], 6),
        'prompt_tokens': turn['prompt_tokens'],
        'completion_tokens': turn['completion_tokens'],
        'reasoning_tokens': turn['reasoning_tokens'],
        'total_tokens': turn['total_tokens'],
    }


def _is_result(row):
    return isinstance(row, dict) and row.get('type') in (None, 'result')


def _account_view(row):
    """Prefer the recorded task account. Legacy rows are read from usage.

    An explicit ``tokens`` or ``time`` object wins even when its counts are
    null. Re-reading ``response.usage`` would replace a multi-request sum
    with the last response, or invent counts the harness left null.
    """
    score = row.get('score')
    solved = bool(score.get('functional_pass')) if isinstance(score, dict) else False
    if 'tokens' in row or 'time' in row:
        tokens = row.get('tokens') if isinstance(row.get('tokens'), dict) else {}
        recorded_time = row.get('time') if isinstance(row.get('time'), dict) else {}
        wall = _seconds(recorded_time.get('wall_s') if 'wall_s' in recorded_time else row.get('wall_s'))
        grading = _seconds(recorded_time.get('grading_s'))
        return {
            'prompt_tokens': _whole_number(tokens.get('prompt_tokens')),
            'completion_tokens': _whole_number(tokens.get('completion_tokens')),
            'reasoning_tokens': _whole_number(tokens.get('reasoning_tokens')),
            'total_tokens': _whole_number(tokens.get('total_tokens')),
            'wall_s': wall,
            'grading_s': grading,
            'total_task_s': None if wall is None or grading is None else round(wall + grading, 4),
            'prefill_s': _seconds(recorded_time.get('prefill_s')),
            'decode_s': _seconds(recorded_time.get('decode_s')),
            'solved': solved,
        }
    response = row.get('response') if isinstance(row.get('response'), dict) else None
    usage = usage_from_response(response)
    timing = server_time_from_response(response)
    return {
        'prompt_tokens': usage['prompt_tokens'],
        'completion_tokens': usage['completion_tokens'],
        'reasoning_tokens': usage['reasoning_tokens'],
        'total_tokens': usage['total_tokens'],
        'wall_s': _seconds(row.get('wall_s')),
        'grading_s': None,
        'total_task_s': None,
        'prefill_s': timing['prefill_s'],
        'decode_s': timing['decode_s'],
        'solved': solved,
    }


def _if_complete(values, places=None):
    """Return (total, median), or (None, None) when any attempt is missing."""
    if not values or any(value is None for value in values):
        return None, None
    total = sum(values)
    median = statistics.median(values)
    if places is not None:
        total = round(total, places)
        median = round(median, places)
    return total, median


def _total_if_complete(values):
    total, _median = _if_complete(values)
    return total


def _per_solved(total, solved):
    if total is None or solved == 0:
        return None
    return round(total / solved, 4)


def suite_efficiency(rows):
    """Total, median, and per-solved token and time figures for one set of attempts.

    Repeats are separate attempts. Totals and medians are null when any
    attempt is missing that measurement. Per-solved figures divide a complete
    total by the number of functional passes.
    """
    views = [_account_view(row) for row in rows if _is_result(row)]
    attempts = len(views)
    solved = sum(1 for view in views if view['solved'])
    prompt_total = _total_if_complete([view['prompt_tokens'] for view in views])
    completion_total = _total_if_complete([view['completion_tokens'] for view in views])
    reasoning_total = _total_if_complete([view['reasoning_tokens'] for view in views])
    total_tokens, median_tokens = _if_complete([view['total_tokens'] for view in views])
    wall_total, wall_median = _if_complete([view['wall_s'] for view in views], 4)
    task_times = [view['total_task_s'] for view in views]
    with_task_time = sum(value is not None for value in task_times)
    task_total, task_median = _if_complete(task_times, 4)
    prefill_total, prefill_median = _if_complete([view['prefill_s'] for view in views], 6)
    decode_total, decode_median = _if_complete([view['decode_s'] for view in views], 6)
    with_usage = sum(
        1 for view in views
        if view['prompt_tokens'] is not None and view['completion_tokens'] is not None
    )
    return {
        'tokens': {
            'attempts': attempts,
            'attempts_with_usage': with_usage,
            'attempts_missing_usage': attempts - with_usage,
            'attempts_with_reasoning': sum(1 for view in views if view['reasoning_tokens'] is not None),
            'prompt_tokens_total': prompt_total,
            'completion_tokens_total': completion_total,
            'reasoning_tokens_total': reasoning_total,
            'total_tokens': total_tokens,
            'median_tokens_per_task': median_tokens,
            'tokens_per_solved_task': _per_solved(total_tokens, solved),
        },
        'time': {
            'attempts': attempts,
            'attempts_with_wall': sum(1 for view in views if view['wall_s'] is not None),
            'attempts_with_prefill': sum(1 for view in views if view['prefill_s'] is not None),
            'attempts_with_decode': sum(1 for view in views if view['decode_s'] is not None),
            'total_wall_s': wall_total,
            'median_wall_s': wall_median,
            'time_per_solved_task_s': _per_solved(wall_total, solved),
            'total_prefill_s': prefill_total,
            'median_prefill_s': prefill_median,
            'prefill_per_solved_task_s': _per_solved(prefill_total, solved),
            'total_decode_s': decode_total,
            'median_decode_s': decode_median,
            'decode_per_solved_task_s': _per_solved(decode_total, solved),
            **({
                'total_task_s_total': task_total,
                'median_total_task_s': task_median,
                'attempts_with_total_task': with_task_time,
            } if with_task_time else {}),
        },
    }


def format_metric(value):
    """Render a summary cell. Missing measurements are ``n/a``, not zero."""
    if value is None:
        return 'n/a'
    if isinstance(value, float):
        return f'{value:.4f}'.rstrip('0').rstrip('.') or '0'
    return str(value)


def efficiency_table(entries):
    """Markdown table of per-model, per-suite efficiency.

    ``entries`` is a list of ``(model, suite, suite_efficiency result)``.
    """
    header = (
        '| Model | Suite | Total tokens | Median tokens/task | Tokens/solved | '
        'Total time s | Median time s | Time/solved s | Prefill s | Decode s |'
    )
    separator = '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|'
    fields = (
        ('tokens', 'total_tokens'),
        ('tokens', 'median_tokens_per_task'),
        ('tokens', 'tokens_per_solved_task'),
        ('time', 'total_wall_s'),
        ('time', 'median_wall_s'),
        ('time', 'time_per_solved_task_s'),
        ('time', 'total_prefill_s'),
        ('time', 'total_decode_s'),
    )
    if any('total_task_s_total' in efficiency['time'] for _, _, efficiency in entries):
        header += ' Total task s | Median task s |'
        separator += '---:|---:|'
        fields += (('time', 'total_task_s_total'), ('time', 'median_total_task_s'))
    lines = [header, separator]
    for model, suite, efficiency in entries:
        cells = [str(model), str(suite)]
        for group, key in fields:
            cells.append(format_metric(efficiency[group].get(key)))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def _message_text(message):
    if not isinstance(message, dict):
        return ''
    content = message.get('content')
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get('text'), str):
                parts.append(part['text'])
        return '\n'.join(parts)
    return ''


def _assistant_parts(message):
    completion = _message_text(message)
    if not isinstance(message, dict):
        return completion, None
    tool_calls = message.get('tool_calls')
    if tool_calls:
        rendered = json.dumps(tool_calls, ensure_ascii=False, sort_keys=True)
        completion = rendered if not completion else completion + '\n' + rendered
    reasoning = message.get('reasoning_content')
    if not isinstance(reasoning, str) or reasoning == '':
        alternative = message.get('reasoning')
        reasoning = alternative if isinstance(alternative, str) and alternative else None
    return completion, reasoning


def build_token_estimate(tokenize, messages, assistant_message):
    """Estimate counts with an injected tokenizer.

    ``tokenize`` receives raw text and returns a whole-number count. The
    result is labeled and is not server usage. Reasoning text is counted on
    its own when the message carries it.
    """
    if not isinstance(messages, list):
        raise ValueError('messages must be a list')
    prompt_text = '\n'.join(_message_text(message) for message in messages)
    completion_text, reasoning_text = _assistant_parts(assistant_message)
    prompt_tokens = _whole_number(tokenize(prompt_text))
    completion_tokens = _whole_number(tokenize(completion_text))
    reasoning_tokens = None if reasoning_text is None else _whole_number(tokenize(reasoning_text))
    total = None
    if prompt_tokens is not None and completion_tokens is not None:
        total = prompt_tokens + completion_tokens + (reasoning_tokens or 0)
    return {
        'source': 'tokenize',
        'label': ESTIMATE_LABEL,
        'prompt_tokens': prompt_tokens,
        'completion_tokens': completion_tokens,
        'reasoning_tokens': reasoning_tokens,
        'total_tokens': total,
    }
