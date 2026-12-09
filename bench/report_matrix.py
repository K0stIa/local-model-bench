"""Build a publication matrix without changing the legacy report or compare output."""

from collections import Counter
from dataclasses import asdict, replace
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
import json
from math import comb
from pathlib import Path
import re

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
def _load_mde():
    path = Path(__file__).resolve().parents[1] / 'scripts' / 'mde.py'
    if not path.is_file():
        raise ValueError('report-matrix requires scripts/mde.py in the repository')
    spec = spec_from_file_location('_bench_report_matrix_mde', path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cache
def _mde_pp(n, discordance, family_size=1):
    if not n:
        return None
    planner = _load_mde()
    effect = planner.minimum_detectable_effect(n, discordance, alpha=planner.ALPHA / family_size)
    return None if effect is None else 100 * effect


def model_summary(run):
    """Average task pass fractions within seeds, then weight seeds equally."""
    multi_seed = len(run.seeds) > 1
    counts = Counter((task, seed) for task, seed, _ in run.attempts)
    if multi_seed or any(count > 1 for count in counts.values()):
        method = ('95% task-cluster bootstrap (seed-averaged mean per-task pass fraction, pass@1)'
                  if multi_seed else '95% task-cluster bootstrap, mean per-task pass fraction (pass@1)')
        summary = summarize_seeds(
            dict(type='result', task=task, sampling_seed=seed, repeat=repeat,
                 score=dict(functional_pass=outcome, status='pass' if outcome else 'fail'))
            for (task, seed, repeat), outcome in run.attempts.items() if outcome is not None
        )
        interval = summary['bootstrap_ci']
        return dict(pass_at_1=summary['mean'], n=summary['n_tasks'],
                    ci=list(interval) if interval is not None else None,
                    method=method)
    retained = [outcome for outcome in run.attempts.values() if outcome is not None]
    n = len(retained)
    passes = sum(retained)
    return dict(pass_at_1=passes / n if n else None, n=n,
                ci=wilson_95_bounds(passes, n), method='95% Wilson (pass@1)')


def build_matrix(runs, comparisons, summaries, *, family_size_source='implicit'):
    """Combine display-labeled runs and comparison rows into JSON-ready report data."""
    models = [dict(summary, id=f'M{i}', file=str(run.path), time_budget_failures=run.time_budget_failures,
                   unrecorded=run.unrecorded)
              for i, (run, summary) in enumerate(zip(runs, summaries, strict=True), 1)]
    lookup = {str(run.path): (model['id'], run) for model, run in zip(models, runs)}
    family_size = sum(comparison.role == 'claim' for comparison in comparisons)
    claim, sensitivity, ranking = [], [], []
    for comparison in comparisons:
        a, run_a = lookup[comparison.file_a]
        b, run_b = lookup[comparison.file_b]
        fields = asdict(comparison)
        for key in ('file_a', 'file_b'):
            del fields[key]
        row = dict(fields, model_a=a, model_b=b, incomplete=comparison.incomplete,
                   unevaluable=comparison.unevaluable)
        status = 'not evaluable' if comparison.unevaluable else comparison.verdict
        if comparison.role != 'claim' and status == 'significant':
            status = 'sensitivity threshold met (non-claim)'
        if comparison.role == 'claim':
            interval = seed_interval_condition(run_a, run_b, comparison.sampling_seed)
            row['seed_interval'] = interval
            if status == 'significant':
                direction = 'a' if comparison.delta_pp > 0 else 'b'
                if interval['status'] == 'overlap':
                    status = 'not established'
                elif interval['status'] == 'separated' and interval['higher'] != direction:
                    row['seed_interval_direction_conflict'] = True
                    status = 'not established'
                else:
                    winner, loser = (a, b) if direction == 'a' else (b, a)
                    ranking.append(dict(winner=winner, loser=loser, incomplete=comparison.incomplete,
                                        dropped=comparison.dropped))
            n = comparison.retained
            fraction = (comparison.b + comparison.c) / n if n else None
            mde = _mde_pp(n, fraction) if n else None
            holm_mde = _mde_pp(n, fraction, family_size) if n and family_size > 1 else mde
            holm_unreachable = n > 0 and holm_mde is None
            row.update(discordance=fraction, observed_mde_pp=mde, mde_unreachable=n > 0 and mde is None,
                       observed_mde_holm_pp=holm_mde, mde_holm_unreachable=holm_unreachable,
                       gap_below_mde=(status == 'not established' and n > 0 and
                                      (holm_unreachable or abs(comparison.delta_pp) < holm_mde)))
            claim.append(row)
        else:
            sensitivity.append(row)
        row['verdict'] = status
    standing = {model['id']: dict(id=model['id'], beats=[], loses_to=[],
                                  not_established_vs=[], not_evaluable_vs=[])
                for model in models}
    for arrow in ranking:
        winner, loser = arrow['winner'], arrow['loser']
        standing[winner]['beats'].append(loser)
        standing[loser]['loses_to'].append(winner)
    for row in claim:
        a, b = row['model_a'], row['model_b']
        if row['verdict'] in ('not established', 'not evaluable'):
            key = row['verdict'].replace(' ', '_') + '_vs'
            standing[a][key].append(b)
            standing[b][key].append(a)
    for entry in standing.values():
        if entry['beats'] or entry['loses_to']:
            entry['label'] = 'established pairwise claim'
        elif entry['not_established_vs']:
            entry['label'] = f'no established difference from any compared model; {NOT_ESTABLISHED}'
        else:
            entry['label'] = 'no evaluable comparison'
    ties = {frozenset((a, b)) for a, entry in standing.items() for b in entry['not_established_vs']
            if set(entry['beats']) == set(standing[b]['beats'])
            and set(entry['loses_to']) == set(standing[b]['loses_to'])}
    groups, partial_ties = [], []
    remaining = set(standing)
    while remaining:
        group = {next(model for model in standing if model in remaining)}
        while True:
            neighbors = {member for edge in ties if edge & group for member in edge}
            if neighbors <= group:
                break
            group.update(neighbors)
        remaining.difference_update(group)
        if len(group) > 1:
            members = [model for model in standing if model in group]
            links = [[a, b] for a, b in combinations(members, 2) if frozenset((a, b)) in ties]
            if len(links) == comb(len(members), 2):
                groups.append(members)
            else:
                partial_ties.append(dict(models=members, linked_pairs=links))
    return dict(suite=next((run.suite for run in runs if run.suite), None), models=models,
                primary_seed=claim[0]['sampling_seed'] if claim else None,
                family_size=family_size, family_size_source=family_size_source,
                pairs=claim, sensitivity=sensitivity, ranking=ranking, standing=list(standing.values()),
                tie_groups=groups, partial_ties=partial_ties, warnings=comparability_warnings(runs),
                mde_scenarios=[dict(n=n, mde_pp=[_mde_pp(n, q) for q in SCENARIOS])
                               for n in sorted({row['retained'] for row in claim})])


def _cell(value):
    return str(value).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace('|', '&#124;').replace('\n', ' ')


def _number(value):
    return 'n/a' if value is None else format(value, '.6g')


def markdown_report(data):
    """Render the sections defined by the publication template."""
    lines = ['# Benchmark comparison', '', DISCLAIMER, '',
             f"Suite: {_cell(data['suite'] or 'unspecified')}. Claim seed: {data['primary_seed']}. "
             f"Holm family: {data['family_size']} pairs ({data['family_size_source']}).", '', '## Pass@1', '',
             '| ID | Model | Run file | n | Pass@1 [95% CI] | Method |',
             '| --- | --- | --- | ---: | ---: | --- |']
    for model in data['models']:
        rate = format_rate_interval(model['pass_at_1'], model['ci'])
        if model['ci'] is None and model['pass_at_1'] is not None:
            rate = f"{model['pass_at_1']:.4f} (CI unavailable)"
        name = _cell(model.get('model', model['file']))
        lines.append(f"| {model['id']} | {name} | {_cell(model['file'])} | {model['n']} | {rate} | {model['method']} |")
    for model in data['models']:
        counts = [f'{model[key]} {key}' for key in ('time_budget_failures', 'unrecorded') if model[key]]
        if counts:
            lines.extend(['', f"- {model['id']}: {', '.join(counts)}; scored FAIL in pass@1."])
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
            if row.get('seed_interval_direction_conflict'):
                verdict += '; seed intervals point the other way'
            if row['incomplete']:
                verdict += '; underpowered / incomplete'
            fields = [row[key] for key in ('model_a', 'model_b', 'analysis', 'sampling_seed', 'retained',
                                          'dropped', 'b', 'c', 'p', 'p_holm', 'delta_pp')]
            cells = [value if isinstance(value, str) else _number(value) for value in fields]
            cells += [verdict, row.get('seed_interval', {}).get('status', '—')]
            lines.append('| ' + ' | '.join(cells) + ' |')
    lines.extend(['', '## Ranking', '', 'Arrows list established pairwise claims only.'])
    for arrow in data['ranking']:
        line = f"- {arrow['winner']} > {arrow['loser']}"
        if arrow['incomplete']:
            line += f" (underpowered / incomplete: {arrow['dropped']} dropped)"
        lines.append(line)
    lines.extend(f"- Tie group: {', '.join(group)} ({NOT_ESTABLISHED})" for group in data['tie_groups'])
    for tie in data['partial_ties']:
        members = ', '.join(tie['models'])
        links = ', '.join(f'{a}~{b}' for a, b in tie['linked_pairs'])
        lines.append(f'- Partial tie (not every pair compared as not established): {members} '
                     f'(linked pairs: {links})')
    lines.extend(['', '### Standing', ''])
    for entry in data['standing']:
        details = [f'{text}: {", ".join(entry[key])}' for key, text in (
            ('beats', 'established vs'), ('loses_to', 'established against'),
            ('not_established_vs', 'not established vs'), ('not_evaluable_vs', 'not evaluable vs'),
        ) if entry[key]]
        lines.append(f"- {entry['id']}: {entry['label']}" + (f" ({'; '.join(details)})" if details else ''))
    lines.extend(['', f'## {LIMITATIONS}', '',
                  'MDE columns show planning values in pp at 80% power for an exact test. '
                  'The unadjusted level is alpha = 0.05; alpha/m is the conservative bound for '
                  'a claim within the Holm family of m pairs. The seed interval condition can '
                  'further reduce claim power.', '',
                  '| Retained paired tasks (n) | 10% | 20% | 30% |', '| ---: | ---: | ---: | ---: |'])
    for scenario in data['mde_scenarios']:
        values = [_number(value) if value is not None else 'unreachable' if scenario['n'] else 'n/a'
                  for value in scenario['mde_pp']]
        lines.append(f"| {scenario['n']} | {' | '.join(values)} |")
    lines.extend(['', '| A | B | n | Observed discordance (fraction) | MDE (pp) | MDE at alpha/m (pp) |',
                  '| --- | --- | ---: | ---: | ---: | ---: |'])
    notes = []
    for row in data['pairs']:
        mde = 'unreachable' if row['mde_unreachable'] else _number(row['observed_mde_pp'])
        holm = 'unreachable' if row['mde_holm_unreachable'] else _number(row['observed_mde_holm_pp'])
        lines.append(f"| {row['model_a']} | {row['model_b']} | {_number(row['retained'])} | "
                     f"{_number(row['discordance'])} | {mde} | {holm} |")
        if row['gap_below_mde']:
            detail = ('the Holm-level MDE is unreachable at the observed discordance'
                      if row['mde_holm_unreachable'] else
                      f"observed gap {_number(abs(row['delta_pp']))} pp is below the Holm-level MDE")
            unadjusted = mde if row['mde_unreachable'] else f'{mde} pp'
            adjusted = holm if row['mde_holm_unreachable'] else f'{holm} pp'
            notes.append(f"\n- {row['model_a']} / {row['model_b']}: {detail} "
                         f'(unadjusted MDE: {unadjusted}; Holm-level MDE: {adjusted}); '
                         'a not-established verdict is NOT evidence of equality.')
    lines.extend(notes)
    return '\n'.join(lines) + '\n'


def load_matrix(paths, primary_seed=None, *, family_size=None):
    """Read local JSONL inputs and build one suite's matrix."""
    paths = list(map(Path, paths))
    pair_count = comb(len(paths), 2)
    if family_size is not None and family_size != pair_count:
        raise ValueError(f'--family-size {family_size} does not match the unordered pair count '
                         f'of {pair_count} from {len(paths)} input files; '
                         'supply all files in the planned family')
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError('provide one distinct result file per model')
    labels = []
    used = set()
    basenames = {path.name for path in paths}
    for path in paths:
        label = path.name
        suffix = 2
        if label in used:
            while (label := f'{path.name} ({suffix})') in used or label in basenames:
                suffix += 1
        used.add(label)
        labels.append(Path(label))
    runs = [replace(read_run(path), path=label) for path, label in zip(paths, labels)]
    comparisons = compare_runs(runs, primary_seed, allow_unpaired=True)
    claim_seed = next((row.sampling_seed for row in comparisons if row.role == 'claim'), None)
    if claim_seed is None:
        raise ValueError('no sampling seed found in the supplied runs; cannot select a claim seed')
    sensitivity_runs = [replace(read_run(path, exclude_ambiguous=True), path=label)
                        for path, label in zip(paths, labels)]
    for row in compare_runs(sensitivity_runs, claim_seed, allow_unpaired=True):
        if row.role == 'claim':
            row.role = 'sensitivity'
            row.analysis = 'ambiguous outcomes excluded'
            comparisons.append(row)
    summaries = []
    model_names = []
    for path, run in zip(paths, runs):
        summary = model_summary(run)
        with path.open(encoding='utf-8') as stream:
            rows = (json.loads(line) for line in stream if line.strip())
            first = next(rows, {})
            name = first['model'] if 'model' in first else next(
                (row['model'] for row in rows if 'model' in row), None)
        basename = name
        if isinstance(name, str):
            if re.match(r'^[A-Za-z]:', name):
                basename = name[2:].replace('\\', '/')
            basename = basename.rstrip('/').rsplit('/', 1)[-1]
            if basename in ('', '.', '..'):
                basename = None
        model_names.append((name, basename or run.path.name))
        summaries.append(summary)
    basenames = {basename for _, basename in model_names if isinstance(basename, str)}
    used = {basename for name, basename in model_names if isinstance(basename, str) and name == basename}
    groups = {}
    keys = []
    for name, basename in model_names:
        original = name if isinstance(name, str) else ''
        keys.append((original, basename))
        if isinstance(basename, str) and name != basename:
            groups.setdefault(basename, set()).add(original)
    published = {}
    for basename, originals in groups.items():
        suffix = 2
        for original in sorted(originals):
            label = basename
            if label in used:
                while (label := f'{basename} ({suffix})') in used or label in basenames:
                    suffix += 1
            published[original, basename] = label
            used.add(label)
    for summary, key in zip(summaries, keys):
        summary['model'] = published.get(key, key[1])
    source = 'implicit' if family_size is None else 'explicit'
    return build_matrix(runs, comparisons, summaries, family_size_source=source)
