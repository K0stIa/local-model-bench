"""Lossless JSON values shared by the HumanEval+ reference and candidate."""
import json
import math
import struct


def _pack(value):
    kind = type(value)
    if (not issubclass(kind, (str, bytes))
            and type.__getattribute__(kind, '__module__') != 'builtins'
            and any(type.__getattribute__(base, '__module__') == 'numpy'
                    for base in type.__getattribute__(kind, '__mro__'))):
        import numpy as np

        if isinstance(value, np.generic) and value.dtype.kind in 'biufcMm':
            dtype = value.dtype
            return {'numpy': [dtype.char, dtype.str, value.tobytes().hex()]}
        raise TypeError('Unsupported NumPy reference value')
    if issubclass(kind, float):
        value = float.__float__(value)
        if math.isfinite(value):
            return value
        return {'float': struct.pack('>d', value).hex()}
    if kind is bool or value is None:
        return value
    if issubclass(kind, int):
        value = int.__int__(value)
        return value if -(2**63) <= value < 2**63 else {'int': hex(value)}
    if issubclass(kind, str):
        return str.__str__(value)
    if issubclass(kind, list):
        return [_pack(item) for item in list.__iter__(value)]
    if issubclass(kind, tuple):
        return {'tuple': [_pack(item) for item in tuple.__iter__(value)]}
    if issubclass(kind, dict):
        return {'dict': [[_pack(key), _pack(item)] for key, item in dict.items(value)]}
    if issubclass(kind, bytes):
        return {'bytes': bytes.hex(value)}
    for base in (set, frozenset):
        if issubclass(kind, base):
            items = [_pack(item) for item in base.__iter__(value)]
            return {base.__name__: sorted(items, key=json.dumps)}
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
    if tag == 'set':
        return set(value)
    if tag == 'frozenset':
        return frozenset(value)
    if tag == 'bytes':
        return bytes.fromhex(value)
    if tag == 'numpy':
        import numpy as np

        dtype_char, dtype_spec, raw = value
        if (type(dtype_char) is not str or len(dtype_char) != 1
                or type(dtype_spec) is not str or len(dtype_spec) > 32):
            raise ValueError('Invalid NumPy scalar dtype')
        dtype = np.dtype(dtype_spec if dtype_char in 'Mm' else dtype_char)
        if dtype.kind not in 'biufcMm' or dtype.char != dtype_char or dtype.str != dtype_spec:
            raise ValueError('Unsupported NumPy scalar dtype')
        data = bytes.fromhex(raw)
        if len(data) != dtype.itemsize:
            raise ValueError('Incorrect NumPy scalar byte length')
        return np.frombuffer(data, dtype=dtype)[0]
    raise ValueError(f'Unknown reference value tag: {tag}')


def encode(value):
    return json.dumps(_pack(value), ensure_ascii=True, allow_nan=False, separators=(',', ':'))


def decode(serialized):
    return json.loads(serialized, object_hook=_unpack_tag)
