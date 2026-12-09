"""Build a publication matrix without changing the legacy report or compare output."""

from dataclasses import asdict
from functools import cache
from itertools import combinations
import json

from scripts.mde import minimum_detectable_effect

from .reporting import format_rate_interval, wilson_95_bounds
from .stats import (comparability_warnings, compare_runs, seed_interval_condition,
                    read_run, summarize_seeds)


DISCLAIMER = ('Intervals and tests describe tasks in this benchmark sample. '
              'This is a locally adapted protocol, separate from the official leaderboard.')
# Keep source text English while emitting the requested bilingual report labels.
NOT_ESTABLISHED = ('difference not established '
                   '(\u0440\u0456\u0437\u043d\u0438\u0446\u044f \u043d\u0435 '
                   '\u0434\u043e\u0432\u0435\u0434\u0435\u043d\u0430)')
LIMITATIONS = ('Sample-size limitations '
               '(\u041e\u0431\u043c\u0435\u0436\u0435\u043d\u043d\u044f '
               '\u0432\u0438\u0431\u0456\u0440\u043a\u0438)')
SCENARIOS = (0.1, 0.2, 0.3)


@cache
def _mde_pp(n, discordance):
    effect = minimum_detectable_effect(n, discordance) if n else None
    return None if effect is None else 100 * effect


def model_summary(run, rows):
    """Use a task-level Wilson count, or the existing multi-seed estimator."""
    if len(run.seeds) > 1:
        summary = summarize_seeds(rows)
        interval = summary['bootstrap_ci']
        return dict(pass_at_1=summary['mean'], n=summary['n_tasks'],
                    ci=list(interval) if interval is not None else None,
                    method='95% task-cluster bootstrap (seed-averaged)')
    tasks = {}
    for (task, _, _), outcome in run.attempts.items():
        if outcome is not None:
            tasks.setdefault(task, []).append(outcome)
    n = len(tasks)
    passes = sum(2 * sum(values) > len(values) for values in tasks.values())
    return dict(pass_at_1=passes / n if n else None, n=n,
                ci=wilson_95_bounds(passes, n), method='95% Wilson')


def build_matrix(runs, comparisons, summaries):
    """Combine run summaries and comparison rows into JSON-ready report data."""
    models = [dict(summary, id=f'M{i}', file=run.path.name)
              for i, (run, summary) in enumerate(zip(runs, summaries, strict=True), 1)]
    lookup = {str(run.path): (model['id'], run) for model, run in zip(models, runs)}
    claim, sensitivity, ranking = [], [], []
    for comparison in comparisons:
        a, run_a = lookup[comparison.file_a]
        b, run_b = lookup[comparison.file_b]
        fields = asdict(comparison)
        for key in ('file_a', 'file_b'):
            del fields[key]
        row = dict(fields, a=a, b_model=b, incomplete=comparison.incomplete,
                   unevaluable=comparison.unevaluable)
        status = 'not evaluable' if comparison.unevaluable else comparison.verdict
        if comparison.role != 'claim' and status == 'significant':
            status = 'sensitivity threshold met (non-claim)'
        if comparison.role == 'claim':
            interval = seed_interval_condition(run_a, run_b, comparison.sampling_seed)
            row['seed_interval'] = interval
            if status == 'significant' and interval['status'] == 'overlap':
                status = 'not established'
            if status == 'significant':
                ranking.append([a, b] if comparison.delta_pp > 0 else [b, a])
            n = comparison.retained
            fraction = (comparison.b + comparison.c) / n if n else None
            mde = _mde_pp(n, fraction) if n else None
            row.update(discordance=fraction, observed_mde_pp=mde,
                       gap_below_mde=(mde is not None and abs(comparison.delta_pp) < mde))
            claim.append(row)
        else:
            sensitivity.append(row)
        row['verdict'] = status
    ties = {frozenset((row['a'], row['b_model'])) for row in claim
            if row['verdict'] == 'not established'}
    groups = []
    remaining = {model['id'] for model in models}
    while remaining:
        group = {min(remaining)}
        while True:
            neighbors = {member for edge in ties if edge & group for member in edge}
            if neighbors <= group:
                break
            group.update(neighbors)
        remaining.difference_update(group)
        if len(group) > 1 and all(frozenset(pair) in ties for pair in combinations(group, 2)):
            groups.append(sorted(group))
    return dict(suite=next((run.suite for run in runs if run.suite), None), models=models,
                primary_seed=claim[0]['sampling_seed'] if claim else None,
                family_size=len(claim), pairs=claim, sensitivity=sensitivity,
                ranking=ranking, tie_groups=groups, warnings=comparability_warnings(runs),
                mde_scenarios=[dict(n=n, mde_pp=[_mde_pp(n, q) for q in SCENARIOS])
                               for n in sorted({row['retained'] for row in claim})])


def _cell(value):
    return str(value).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('|', '&#124;').replace('\n', ' ')


def _number(value):
    return 'n/a' if value is None else repr(value)


def markdown_report(data):
    """Render the sections defined by the publication template."""
    lines = ['# Benchmark comparison', '', DISCLAIMER, '',
             f"Suite: {_cell(data['suite'] or 'unspecified')}. Claim seed: {data['primary_seed']}. "
             f"Holm family: {data['family_size']} pairs.", '', '## Pass@1', '',
             '| ID | Model | Run file | n | Pass@1 [95% CI] | Method |',
             '| --- | --- | --- | ---: | ---: | --- |']
    for model in data['models']:
        rate = format_rate_interval(model['pass_at_1'], model['ci'])
        if model['ci'] is None and model['pass_at_1'] is not None:
            rate = f"{model['pass_at_1']:.4f} (CI unavailable)"
        name = _cell(model.get('model', model['file']))
        lines.append(f"| {model['id']} | {name} | {_cell(model['file'])} | {model['n']} | {rate} | {model['method']} |")
    for warning in data['warnings']:
        lines.extend(['', f'- {_cell(warning)}'])
    for heading, rows in [('Pairwise significance matrix', data['pairs']),
                          ('Sensitivity analyses (non-claim)', data['sensitivity'])]:
        if not rows:
            continue
        lines.extend(['', f'## {heading}', '',
                      '| A | B | Analysis | Seed | n | Dropped | b | c | Raw p | Holm p | Δ pp | Verdict | Seed interval condition |',
                      '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |'])
        for row in rows:
            verdict = {'not established': NOT_ESTABLISHED,
                       'descriptive': 'point estimate only; not tested'}.get(row['verdict'], row['verdict'])
            if row['incomplete']:
                verdict += '; underpowered / incomplete'
            fields = [row[key] for key in ('a', 'b_model', 'analysis', 'sampling_seed', 'retained',
                                          'dropped', 'b', 'c', 'p', 'p_holm', 'delta_pp')]
            cells = [value if isinstance(value, str) else _number(value) for value in fields]
            cells += [verdict, row.get('seed_interval', {}).get('status', '—')]
            lines.append('| ' + ' | '.join(cells) + ' |')
    lines.extend(['', '## Ranking', '', 'Arrows list established pairwise claims only.'])
    lines.extend(f'- {a} > {b}' for a, b in data['ranking'])
    lines.extend(f"- Tie group: {', '.join(group)} ({NOT_ESTABLISHED})" for group in data['tie_groups'])
    lines.extend(['', f'## {LIMITATIONS}', '',
                  'MDE in pp at 80% power for one exact test (α = 0.05). Holm and the seed '
                  'interval condition can reduce claim power.', '',
                  '| Retained paired tasks (n) | 10% | 20% | 30% |', '| ---: | ---: | ---: | ---: |'])
    for scenario in data['mde_scenarios']:
        values = [_number(value) if value is not None else 'unreachable' if scenario['n'] else 'n/a'
                  for value in scenario['mde_pp']]
        lines.append(f"| {scenario['n']} | {' | '.join(values)} |")
    lines.extend(['', '| A | B | n | Observed discordance (fraction) | MDE (pp) |',
                  '| --- | --- | ---: | ---: | ---: |'])
    for row in data['pairs']:
        lines.append(f"| {row['a']} | {row['b_model']} | {row['retained']} | "
                     f"{_number(row['discordance'])} | {_number(row['observed_mde_pp'])} |")
    for row in data['pairs']:
        if row['gap_below_mde']:
            lines.append(f"\n- {row['a']} / {row['b_model']}: observed gap {abs(row['delta_pp'])!r} pp "
                         f"is below the MDE {row['observed_mde_pp']!r} pp at the observed discordance "
                         '— a not-established verdict is NOT evidence of equality.')
    return '\n'.join(lines) + '\n'


def load_matrix(paths, primary_seed=None):
    """Read local JSONL inputs and build one suite's matrix."""
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError('provide one distinct result file per model')
    runs = [read_run(path) for path in paths]
    comparisons = compare_runs(runs, primary_seed, allow_unpaired=True)
    claim_seed = next(row.sampling_seed for row in comparisons if row.role == 'claim')
    sensitivity_runs = [read_run(path, exclude_ambiguous=True) for path in paths]
    for row in compare_runs(sensitivity_runs, claim_seed, allow_unpaired=True):
        if row.role == 'claim':
            row.role = 'sensitivity'
            row.analysis = 'ambiguous outcomes excluded'
            comparisons.append(row)
    summaries = []
    for run in runs:
        with run.path.open(encoding='utf-8') as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        summary = model_summary(run, rows)
        summary['model'] = next((row['model'] for row in rows if row.get('model')), run.path.name)
        summaries.append(summary)
    return build_matrix(runs, comparisons, summaries)
