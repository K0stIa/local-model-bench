from itertools import product
from typing import NewType

SelectionSeed = NewType('SelectionSeed', int)
SamplingSeed = NewType('SamplingSeed', int)
DEFAULT_SELECTION_SEED = SelectionSeed(42)
DEFAULT_SAMPLING_SEED = SamplingSeed(42)
MAX_SAMPLING_SEED = 2**31 - 1


def make_selection_seed(value: int) -> SelectionSeed:
    return SelectionSeed(value)


def make_sampling_seed(value: int) -> SamplingSeed:
    if type(value) is not int or not 0 <= value <= MAX_SAMPLING_SEED:
        raise ValueError(f'sampling seeds must be integers from 0 to {MAX_SAMPLING_SEED}')
    return SamplingSeed(value)


def parse_sampling_seeds(value: str) -> list[SamplingSeed]:
    try:
        values = [int(part) for part in value.split(',')]
    except ValueError as exc:
        raise ValueError('expected a comma-separated list of integers') from exc
    seeds = [make_sampling_seed(value) for value in values]
    if len(set(seeds)) != len(seeds):
        raise ValueError('sampling seeds must be unique')
    return seeds


def resolve_seeds(
    *, legacy_seed: int | None = None, selection_seed: int | None = None,
    sampling_seeds: list[SamplingSeed] | None = None, profile_seed: int | None = None,
) -> tuple[SelectionSeed, list[SamplingSeed]]:
    if legacy_seed is not None and (selection_seed is not None or sampling_seeds is not None):
        raise ValueError('--seed is deprecated and cannot be combined with --selection-seed/--sampling-seeds')
    selected = selection_seed if selection_seed is not None else legacy_seed
    selection = DEFAULT_SELECTION_SEED if selected is None else make_selection_seed(selected)
    if sampling_seeds is None:
        sampling_seeds = [DEFAULT_SAMPLING_SEED if profile_seed is None else make_sampling_seed(profile_seed)]
    return selection, sampling_seeds


def build_attempt_plan(task_ids: list[str], sampling_seeds: list[SamplingSeed], repeat: int) -> list[dict[str, object]]:
    return [
        {'task': task_id, 'repeat': index, 'sampling_seed': seed, 'seed': seed}
        for index in range(repeat)
        for seed, task_id in product(sampling_seeds, task_ids)
    ]
