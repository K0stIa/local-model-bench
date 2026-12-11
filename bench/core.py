import random
from collections.abc import Iterable, Mapping
from typing import TypeVar, cast

from .seeds import SelectionSeed

_Task = TypeVar('_Task', bound=Mapping[str, object])

def extract_code(text: str) -> tuple[str, bool]:
    text=text.strip()
    if text.startswith('```') and text.endswith('```'):
        return '\n'.join(text.splitlines()[1:-1]), False
    return text, True

def select_tasks(tasks: Iterable[_Task], limit: int, seed: SelectionSeed) -> list[_Task]:
    if limit < 1: raise ValueError('limit must be positive')
    ordered = sorted(tasks, key=lambda t: cast(str, t['id']))
    random.Random(seed).shuffle(ordered)
    return ordered[:limit]
