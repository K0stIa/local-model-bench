"""Export only aggregate metrics, never requests, responses, logs or host paths."""
import argparse
import json
import math
import pathlib
import statistics
import sys

if not __package__:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from bench.client import DEFAULT_SAMPLING_SEED
from bench.metrics import suite_efficiency
from bench.reporting import pass_at_1_intervals
from bench.status import candidate_execution, status_metrics

GROUPS={'coding':'code_','agents':'agent_','humaneval':'HumanEval/'}
def distribution(values):
    v=[x for x in values if type(x) in (int,float) and math.isfinite(x)]
    return {'n':len(v),'min':min(v),'median':statistics.median(v),'max':max(v)} if v else {'n':0}
def _response_number(row, group, key):
    response = row.get('response')
    if not isinstance(response, dict):
        return None
    nested = response.get(group)
    if not isinstance(nested, dict):
        return None
    return nested.get(key)


def _attempt_key(row):
    request = row.get('request')
    legacy_seed = request.get('seed') if isinstance(request, dict) else None
    return row['task'], row.get('sampling_seed', legacy_seed), row.get('repeat', 0)


def summarize(rows):
    output = {}
    for name, prefix in GROUPS.items():
        selected = [row for row in rows if row['task'].startswith(prefix)]
        if len({_attempt_key(row) for row in selected}) != len(selected):
            raise ValueError('Duplicate attempt with the same task, sampling seed, and repeat')
        output[name] = {
            'attempted': len(selected),
            'functional': sum(bool(row.get('score', {}).get('functional_pass')) for row in selected),
            'strict': sum(bool(row.get('score', {}).get('strict_pass')) for row in selected),
            'length_finishes': sum(row.get('finish_reason') == 'length' for row in selected),
            'errors': sum('error' in row for row in selected),
            'execution_timeouts': sum(bool(candidate_execution(row.get('score', {})).get('timeout')) for row in selected),
            'wall_seconds': distribution([row.get('wall_s') for row in selected]),
            'prefill_tokens_per_second': distribution([_response_number(row, 'timings', 'prompt_per_second') for row in selected]),
            'decode_tokens_per_second': distribution([_response_number(row, 'timings', 'predicted_per_second') for row in selected]),
            'prompt_tokens': distribution([_response_number(row, 'usage', 'prompt_tokens') for row in selected]),
            'completion_tokens': distribution([_response_number(row, 'usage', 'completion_tokens') for row in selected]),
        }
        output[name].update(suite_efficiency(selected))
        output[name].update(status_metrics(selected))
        output[name].update(pass_at_1_intervals(output[name]))
    return output

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-root',required=True);p.add_argument('--output',required=True);p.add_argument('--include-native',action='store_true');a=p.parse_args()
    names=['qwen35-english','devstral-english','glm-english','laguna-english','twil-english']
    if a.include_native:names.append('twil-native')
    models={};matched=[]
    for name in names:
        rows=[];manifests=[]
        for file in sorted((pathlib.Path(a.input_root)/name).glob('*.jsonl')):
            data=[json.loads(line) for line in file.read_text().splitlines()]
            rows.extend(r for r in data if r.get('type')=='result');manifests.extend(r for r in data if r.get('type')=='manifest')
        if len({row['task'] for row in rows}) != len(rows):
            raise ValueError('Duplicate task in matched comparison')
        summary=summarize(rows)
        if [summary[g]['attempted'] for g in GROUPS]!=[9,10,10]:raise ValueError('Incomplete run: '+name)
        if len(manifests)!=2:raise ValueError('Expected custom + HumanEval manifests')
        effective_profiles = []
        for m in manifests:
            profile = m['profile']
            profile_seed = profile.get('seed', DEFAULT_SAMPLING_SEED)
            sampling_seeds = m.get('sampling_seeds', [profile_seed])
            if len(sampling_seeds) != 1 or m.get('repeat', 1) != 1:
                raise ValueError('Matched comparison requires one sampling seed and one repeat')
            if sampling_seeds[0] != profile_seed:
                profile = {**profile, 'seed': sampling_seeds[0]}
            effective_profiles.append(profile)
            if name != 'twil-native':
                selection_seed = m.get('selection_seed', m['seed'])
                matched.append((profile, m['source_sha256'], selection_seed, m['timeout']))
        if len({profile.get('seed', DEFAULT_SAMPLING_SEED) for profile in effective_profiles}) != 1:
            raise ValueError('Sampling seed mismatch between suites for ' + name)
        models[name] = {
            'metrics': summary,
            'profile': effective_profiles[0],
            'source_sha256': manifests[0]['source_sha256'],
            'task_ids': sorted(row['task'] for row in rows),
        }
    if any(x!=matched[0] for x in matched):raise ValueError('Practical profile/source/seed/timeout mismatch')
    result={'protocol':'matched-English-chat-v1','repeats':1,'models':models,
            'limitations':['Small smoke suite, not official HumanEval pass@1.','Timing distributions span different tasks and outputs; not repeated fixed-workload performance trials.','Prefix cache, tokenization and response length affect timings.','Native4096 is a separate budget and sampling track.']}
    with open(a.output,'x') as f:json.dump(result,f,indent=2);f.write('\n')
if __name__=='__main__':main()
