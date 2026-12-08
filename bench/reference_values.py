"""Lossless JSON values shared by the HumanEval+ reference and candidate."""
import json
import math
import struct


def _pack(value):
    kind = type(value)
    if kind is float:
        if math.isfinite(value):
            return value
        return {'float': struct.pack('>d', value).hex()}
    if kind is int:
        return value if -(2**63) <= value < 2**63 else {'int': hex(value)}
    if kind in (str, bool, type(None)):
        return value
    if kind is list:
        return [_pack(item) for item in value]
    if kind is tuple:
        return {'tuple': [_pack(item) for item in value]}
    if kind is dict:
        return {'dict': [[_pack(key), _pack(item)] for key, item in value.items()]}
    if kind is bytes:
        return {'bytes': value.hex()}
    raise TypeError(f'Unsupported reference value type: {kind.__name__}')


def _unpack_tag(tagged):
    (tag, value), = tagged.items()
    if tag == 'float':
        return struct.unpack('>d', bytes.fromhex(value))[0]
    if tag == 'int':
        return int(value, 16)
    if tag == 'tuple':
        return tuple(value)
    if tag == 'dict':
        return dict(value)
    if tag == 'bytes':
        return bytes.fromhex(value)
    raise ValueError(f'Unknown reference value tag: {tag}')


def encode(value):
    return json.dumps(_pack(value), ensure_ascii=True, allow_nan=False, separators=(',', ':'))


def decode(serialized):
    return json.loads(serialized, object_hook=_unpack_tag)
