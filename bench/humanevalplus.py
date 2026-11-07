"""Full HumanEval+ inputs with sandboxed differential evaluation.

Adapted chat protocol and fixed OS limits, not the official EvalPlus runner.
"""
import gzip
import hashlib
import json
from pathlib import Path
from .core import extract_code
from .sandbox import execute

ROOT = Path(__file__).resolve().parent.parent
SHA256 = '272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101'
PROTOCOL = 'humanevalplus-full-inputs-chat-differential-v1'


def load():
    blob = (ROOT/'data/humanevalplus/HumanEvalPlus.jsonl.gz').read_bytes()
    if hashlib.sha256(blob).hexdigest() != SHA256:
        raise ValueError('HumanEvalPlus source hash mismatch')
    rows = [json.loads(line) for line in gzip.decompress(blob).splitlines()]
    if len(rows) != 164 or sum(len(r['base_input'])+len(r['plus_input']) for r in rows) != 124253:
        raise ValueError('HumanEvalPlus full coverage mismatch')
    return [{'id':r['task_id'], 'kind':'humanevalplus', 'protocol':PROTOCOL,
             'messages':[{'role':'user','content':'Complete this Python function. Return the complete runnable function including its signature and necessary imports, without Markdown or prose.\n'+r['prompt']}],
             'source':r} for r in rows]


ORACLE = '''
def is_floats(x):
    if isinstance(x, float): return True
    if isinstance(x, (list, tuple)) and x:
        return all(isinstance(i, float) for i in x)
    if isinstance(x, np.ndarray): return x.dtype in (np.float32, np.float64)
    return False

def compare(out, expected, atol):
    exact = out == expected
    if atol == 0 and is_floats(expected): atol = 1e-6
    if not exact and atol != 0:
        assert type(out) == type(expected)
        if isinstance(expected, (list,tuple)): assert len(out)==len(expected)
        assert np.allclose(out,expected,rtol=1e-7,atol=atol)
    else: assert exact
    return atol
'''


def grade(task, msg):
    row = task['source']
    code, strict = extract_code(msg.get('content') or '')
    inputs = row['base_input']+row['plus_input']
    source = 'import copy, math, numpy as np\n'+ORACLE
    source += 'inputs='+repr(inputs)+'\nentry='+repr(row['entry_point'])+'\natol='+repr(row['atol'])+'\n'
    if row['entry_point'] != 'find_zero':
        source += 'reference={}\nexec(compile('+repr(row['prompt']+row['canonical_solution'])+',"reference","exec"),reference)\n'
        source += 'expected=[reference[entry](*copy.deepcopy(inp)) for inp in inputs]\n'
    source += 'print("REFERENCE_READY",flush=True)\ncandidate={}\nexec(compile('+repr(code)+',"candidate","exec"),candidate)\n'
    source += 'for i,inp in enumerate(inputs):\n    out=candidate[entry](*copy.deepcopy(inp))\n'
    if row['entry_point'] == 'find_zero':
        source += '    assert abs(sum(coeff*math.pow(out,j) for j,coeff in enumerate(inp[0]))) <= atol\n'
    else:
        source += '    atol=compare(out,expected[i],atol)\n'
    score = execute(source, timeout=90, cpu_seconds=60, memory_mib=1024)
    if 'REFERENCE_READY' not in score['stdout']:
        raise RuntimeError('HumanEvalPlus reference setup failed: '+str({k:v for k,v in score.items() if k!='stderr'})+' '+score['stderr'][-500:])
    return {'functional_pass':score['passed'], 'strict_pass':score['passed'] and strict,
            'execution':score, 'input_cases':len(inputs)}
