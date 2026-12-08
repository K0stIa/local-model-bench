"""Build operator-supplied runtime provenance and validate run manifests."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from . import assist_mini


SCHEMA = json.loads(Path(__file__).with_name('manifest_schema.json').read_text())
DATASET_FILES = {
    'humaneval': 'data/humaneval/HumanEval.jsonl.gz',
    'humanevalplus': 'data/humanevalplus/HumanEvalPlus.jsonl.gz',
    'bfcl': 'data/bfcl/subset.jsonl',
}
JSON_TYPES = {
    'object': (dict,), 'array': (list,), 'string': (str,), 'integer': (int,),
    'number': (int, float), 'boolean': (bool,), 'null': (type(None),),
}


def schema_errors(value, schema, *, definition=None, path='manifest'):
    """Check the local definitions, types, and constraints used by this schema."""
    errors = []

    def check(item, rule, location):
        if '$ref' in rule:
            rule = schema['$defs'][rule['$ref'].removeprefix('#/$defs/')]
        types = rule['type']
        if isinstance(types, str):
            types = [types]
        item_type = type(item)
        if item_type is float and 'integer' in types and item.is_integer():
            item_type = int
        if not any(item_type in JSON_TYPES[kind] for kind in types):
            errors.append(f'{location} must be {" or ".join(types)}')
            return
        if 'const' in rule and item != rule['const']:
            errors.append(f'{location} must be {rule["const"]!r}')
        if isinstance(item, dict):
            for key in rule.get('required', []):
                if key not in item:
                    errors.append(f'{location}.{key} is missing')
            for key, child in rule.get('properties', {}).items():
                if key in item:
                    check(item[key], child, f'{location}.{key}')
        elif isinstance(item, list) and 'items' in rule:
            for index, child in enumerate(item):
                check(child, rule['items'], f'{location}[{index}]')
        elif isinstance(item, str):
            if len(item) < rule.get('minLength', 0):
                errors.append(f'{location} must be nonempty')
            if 'pattern' in rule and not re.fullmatch(rule['pattern'], item):
                errors.append(f'{location} must match {rule["pattern"]}')
        elif type(item) in (int, float):
            if (isinstance(item, float) and not math.isfinite(item)
                    or 'minimum' in rule and item < rule['minimum']
                    or 'exclusiveMinimum' in rule and item <= rule['exclusiveMinimum']):
                errors.append(f'{location} is outside the allowed range')

    rule = schema if definition is None else schema['$defs'][definition]
    check(value, rule, path)
    if not errors:
        try:
            json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
        except (TypeError, ValueError):
            errors.append(f'{path} must be representable as JSON')
    return errors


def runtime_errors(runtime):
    return schema_errors(runtime, SCHEMA, definition='runtime', path='runtime_manifest')


def load_runtime_manifest(path):
    """Read and hash the same bytes that will be embedded in the run."""
    if path is None:
        return None, None
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def fingerprint(path):
    """Return the SHA256 and byte count without loading the file into memory."""
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    return digest.hexdigest(), size


def dataset_digests(root):
    digests = {}
    for name, path in DATASET_FILES.items():
        try:
            digests[name], _ = fingerprint(root / path)
        except FileNotFoundError:
            continue
    fixtures = json.dumps(assist_mini.load(), ensure_ascii=False, sort_keys=True,
                          separators=(',', ':')).encode('utf-8')
    digests['assist-mini'] = hashlib.sha256(fixtures).hexdigest()
    return digests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    build = commands.add_parser('build', help='Write a validated runtime manifest to stdout')
    build.add_argument('--gguf', type=Path, required=True)
    build.add_argument('--server-bin', type=Path, required=True)
    build.add_argument('--config', type=Path, required=True, help='Sanitized runtime settings JSON')
    args = parser.parse_args()
    try:
        config = json.loads(args.config.read_text())
        if not isinstance(config, dict):
            raise ValueError('runtime settings must be a JSON object')
        sha256, size_bytes = fingerprint(args.gguf)
        binary_sha256, _ = fingerprint(args.server_bin)
        runtime = {
            **config, 'model_file': args.gguf.name, 'sha256': sha256,
            'size_bytes': size_bytes, 'runtime_binary_sha256': binary_sha256,
        }
        errors = runtime_errors(runtime)
        if errors:
            raise ValueError(', '.join(errors))
        output = json.dumps(runtime, sort_keys=True, indent=2, allow_nan=False)
    except (OSError, ValueError) as error:
        build.error(str(error))
    print(output)


if __name__ == '__main__':
    main()
