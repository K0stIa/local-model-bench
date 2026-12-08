import argparse,datetime,json,pathlib,platform,sys,time
from .client import validate_endpoint,ensure_idle,build_body,complete,generation_settings
from .core import select_tasks
from .suites import load_suite,grade
from .metadata import source_digest,git_state
from .manifest import SCHEMA,dataset_digests,load_runtime_manifest,runtime_errors,schema_errors

def main():
    p=argparse.ArgumentParser(description='Local-only model benchmark; generated code runs in bubblewrap')
    sub=p.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run');run.add_argument('--endpoint',required=True);run.add_argument('--model',required=True)
    run.add_argument('--suite',choices=['custom','humaneval','humanevalplus','bfcl','assist-mini'],default='custom');run.add_argument('--limit',type=int,default=20)
    run.add_argument('--seed',type=int,default=42);run.add_argument('--repeat',type=int,default=1)
    run.add_argument('--profile',type=pathlib.Path,required=True);run.add_argument('--output',type=pathlib.Path,required=True)
    run.add_argument('--timeout',type=float,default=120);run.add_argument('--budget',type=float,default=1200)
    run.add_argument('--task',action='append',help='Exact task id, repeat to choose multiple')
    run.add_argument('--runtime-manifest',type=pathlib.Path,help='Sanitized JSON manifest: GGUF hash/revision, runtime and server flags')
    run.add_argument('--require-full-manifest', action='store_true',
                     help='Reject incomplete run provenance before contacting the endpoint')
    run.add_argument('--dry-run',action='store_true')
    ls=sub.add_parser('list');ls.add_argument('--suite',choices=['custom','humaneval','humanevalplus','bfcl','assist-mini'],default='custom')
    report=sub.add_parser('report');report.add_argument('path',type=pathlib.Path)
    args=p.parse_args()
    if args.command=='report':
        rows=[json.loads(x) for x in args.path.read_text().splitlines()]
        scores=[r for r in rows if r.get('type')=='result']
        print(json.dumps({'attempted':len(scores),'functional':sum(r.get('score',{}).get('functional_pass',False) for r in scores),'strict':sum(r.get('score',{}).get('strict_pass',False) for r in scores),'errors':sum('error' in r for r in scores),'truncated':sum(r.get('finish_reason')=='length' for r in scores),'wall_seconds':sum(r['wall_s'] for r in scores)},indent=2));return
    tasks=load_suite(args.suite)
    if args.command=='list':
        for t in tasks:print(t['id'],t['kind'])
        return
    if args.task:
        wanted=set(args.task);known={t['id'] for t in tasks}
        if wanted-known:raise ValueError('Unknown task ids: '+str(wanted-known))
        tasks=[t for t in tasks if t['id'] in wanted]
    tasks=select_tasks(tasks,args.limit,args.seed)
    if args.repeat<1 or args.timeout<=0 or args.budget<=0:raise ValueError('repeat/timeout/budget must be positive')
    endpoint=validate_endpoint(args.endpoint);profile=json.loads(args.profile.read_text())
    for task in tasks:build_body(args.model,task,profile)
    if not args.dry_run or args.require_full_manifest:
        try:
            runtime, runtime_sha256 = load_runtime_manifest(args.runtime_manifest)
        except (OSError, ValueError) as error:
            p.error(f'cannot read --runtime-manifest: {error}')
        if args.require_full_manifest:
            if args.runtime_manifest is None:
                p.error('incomplete run manifest: --require-full-manifest needs --runtime-manifest')
            errors = runtime_errors(runtime)
            if errors:
                p.error('incomplete run manifest in --runtime-manifest: ' + ', '.join(errors))
    if args.dry_run:
        print(json.dumps({'model':args.model,'tasks':[t['id'] for t in tasks],'repeat':args.repeat,'profile':profile,'endpoint':endpoint},indent=2));return

    uses_sandbox = any(t['kind'] in ('code', 'humaneval', 'humanevalplus') for t in tasks)
    uses_numpy = any(t['kind'] == 'humanevalplus' for t in tasks)
    versions = {}
    # Fail closed before spending inference time on an unusable execution backend.
    if uses_sandbox:
        from .sandbox import execute
        probe = 'import numpy as np\nassert np.allclose([1.0],[1.0])' if uses_numpy else 'assert True'
        probe += '\nimport platform\nprint("sandbox_python", platform.python_version())'
        if uses_numpy:
            probe += '\nprint("numpy", np.__version__)'
        check=execute(probe)
        if not check['passed']:raise RuntimeError('Sandbox preflight failed: '+check.get('stderr',''))
        versions = dict(line.split(' ', 1) for line in check.get('stdout', '').splitlines()
                        if line.startswith(('sandbox_python ', 'numpy ')))

    root = pathlib.Path(__file__).resolve().parent.parent
    task_ids = [t['id'] for t in tasks]
    generation = generation_settings(profile)
    manifest = {
        'type': 'manifest', 'manifest_version': 1,
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'model': args.model, 'endpoint': endpoint, 'suite': args.suite, 'task_ids': task_ids,
        'profile': profile, 'seed': args.seed, 'repeat': args.repeat,
        'timeout': args.timeout, 'budget': args.budget,
        'protocol': tasks[0].get('protocol', args.suite + '-chat-v1') if tasks else args.suite + '-chat-v1',
        'generation': generation,
        'attempts': [{'task': task_id, 'repeat': repeat, 'seed': generation['seed']}
                     for repeat in range(args.repeat) for task_id in task_ids],
        'runtime_manifest': runtime, 'runtime_manifest_sha256': runtime_sha256,
        'dataset_sha256': dataset_digests(root), 'python': platform.python_version(),
        'sandbox_python': versions.get('sandbox_python'), 'numpy': versions.get('numpy'),
        'platform': platform.platform(), **git_state(root), 'source_sha256': source_digest(root),
    }
    errors = schema_errors(manifest, SCHEMA)
    for needed, key in ((uses_sandbox, 'sandbox_python'), (uses_numpy, 'numpy')):
        if needed and manifest[key] is None:
            errors.append(f'manifest.{key} version missing from sandbox preflight')
    if errors:
        message = 'incomplete run manifest: ' + ', '.join(errors)
        if args.require_full_manifest:
            p.error(message)
        print('warning: ' + message, file=sys.stderr)

    ensure_idle(endpoint)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    with args.output.open('x', encoding='utf-8') as f:
        def emit(record):f.write(json.dumps(record,ensure_ascii=False)+'\n');f.flush()
        emit(manifest)
        for repeat in range(args.repeat):
            for task in tasks:
                if time.monotonic()-start>=args.budget:emit({'type':'stop','reason':'time_budget'});return
                prior=ensure_idle(endpoint);body=build_body(args.model,task,profile);tick=time.monotonic()
                rec={'type':'result','model':args.model,'task':task['id'],'repeat':repeat,'loaded_before':prior,'request':body}
                try:
                    result=complete(endpoint,body,min(args.timeout,max(1,args.budget-(tick-start))))
                    rec['wall_s']=round(time.monotonic()-tick,4);rec['response']=result
                    choice=result['choices'][0];rec['finish_reason']=choice.get('finish_reason')
                    rec['score']=grade(task,choice['message'])
                    if rec['finish_reason']=='length':rec['score'].update(functional_pass=False,strict_pass=False,truncated=True)
                except Exception as e:
                    rec['wall_s']=round(time.monotonic()-tick,4);rec['error']=str(e)
                emit(rec);print(json.dumps({k:rec.get(k) for k in ['task','repeat','wall_s','score','error']},ensure_ascii=False),flush=True)
                if 'error' in rec:emit({'type':'stop','reason':'error_requires_inspection'});return
if __name__=='__main__':main()
