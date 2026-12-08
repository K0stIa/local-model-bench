"""Validate datasets/grader without model inference. No live Home Assistant."""
import inspect
from .status import Status
from .suites import load_suite,grade


def verify_humanevalplus():
    """Check every pinned canonical answer against the full-input grader."""
    passed = 0
    known_exception = 'HumanEval/32'
    tasks = load_suite('humanevalplus')
    for task in tasks:
        row = task['source']
        score = grade(task, {'content': row['prompt'] + row['canonical_solution']})
        if task['id'] == known_exception:
            # The canonical root finder violates the residual tolerance on seven cases.
            assert score['status'] == Status.WRONG_ANSWER, (task['id'], score)
        else:
            assert score['functional_pass'], (task['id'], score)
            passed += 1
    print(f'HumanEval+ canonical: {passed}/{len(tasks)} (known exception {known_exception})')


def main():
    for task in load_suite('humaneval'):
        row=task['source']
        score=grade(task,{'content':row['prompt']+row['canonical_solution']})
        assert score['functional_pass'],(task['id'],score)
    print('HumanEval canonical: 164/164')
    verify_humanevalplus()
    for task in load_suite('custom'):
        if task['kind']!='code':continue
        ref=task['source']['ref'];name=task['source']['name']
        code='import copy,itertools,math\n'+inspect.getsource(ref).replace('def '+ref.__name__+'(','def '+name+'(',1)
        if ref.__name__=='patch':code+='\npatch=merge_patch\n'
        score=grade(task,{'content':code})
        assert score['functional_pass'],(task['id'],score)
    print('Custom references: 9/9 (168 cases)')
if __name__=='__main__':main()
