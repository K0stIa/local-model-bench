"""Offline checks for typed differential outputs and separate stdout budgets."""
import gzip
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from bench import humanevalplus as hep, reference_values, sandbox
from bench.status import Status

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, 'NumPy is required for scalar tests')
class TypedOutputTests(unittest.TestCase):
    def test_codec_preserves_numpy_scalar_classes_and_bytes(self):
        for value in (np.float64(-0.0), np.float32(0.125), np.int64(-2), np.longlong(-2),
                      np.bool_(True), np.uint64(2**64 - 1), np.complex64(1 + 2j)):
            with self.subTest(kind=type(value)):
                result, = reference_values.decode(reference_values.encode([value]))
                self.assertIs(type(result), type(value))
                self.assertEqual(result.tobytes(), value.tobytes())

    def test_numpy_void_and_object_array_remain_unsupported(self):
        # NumPy object indexing yields the underlying Python object, not an np.generic.
        for value in (np.void(b'a'), np.array([object()], dtype=object), np.object_(object())):
            with self.subTest(kind=type(value)), self.assertRaises(TypeError):
                reference_values.encode(value)

    def test_judge_compares_exactly_before_same_type_tolerance(self):
        strings = list(np.array(['a', 'skip', 'b'])[[True, False, True]])
        self.assertEqual(reference_values.decode(reference_values.encode(strings)), ['a', 'b'])
        self.assertIs(type(reference_values.decode(reference_values.encode(strings[0]))), str)
        self.assertIs(type(reference_values.decode(reference_values.encode(np.bytes_(b'a')))), bytes)
        def payload(value):
            return gzip.compress(reference_values.encode(value).encode('ascii') + b'\n')

        from contextlib import redirect_stdout
        from io import StringIO

        with tempfile.TemporaryDirectory() as folder:
            for want, got, atol, verdict in (
                (['a', 'b'], strings, 0, 'pass'),
                (b'a', np.bytes_(b'a'), 0, 'pass'),
                ({'a': [b'b', 'c']}, {np.str_('a'): [np.bytes_(b'b'), np.str_('c')]}, 0, 'pass'),
                (1.0, np.float64(1.0), 0, 'pass'),
                (1.0, np.float64(1.0000001), 0, 'fail'),
                (np.float64(1.0), np.float64(1.0000001), 0, 'pass'),
                (np.float32(1.0), np.float64(1.0001), 0.001, 'fail'),
                (np.float32(1.0), np.float32(1.0001), 0.001, 'pass'),
                (np.float32(1.0), np.float32(1.01), 0.001, 'fail'),
                (np.int64(1), np.bool_(True), 0, 'pass'),
                (np.int64(1), np.int64(2), 0, 'fail'),
            ):
                with self.subTest(want=type(want), got=type(got), value=got, atol=atol):
                    source = hep._judge_source({'atol': atol}).replace('/work/', folder + '/')
                    (Path(folder) / 'expected.gz').write_bytes(payload(want))
                    (Path(folder) / 'produced.gz').write_bytes(payload(got))
                    output = StringIO()
                    with redirect_stdout(output):
                        exec(source, {})
                    self.assertEqual(output.getvalue().strip(), hep.JUDGE_VERDICT + verdict)

    def test_candidate_wire_preserves_numpy_and_newline_less_diagnostics(self):
        from contextlib import redirect_stdout
        from io import StringIO

        code = 'import numpy as np\ndef solve():\n    print("msg", end="")\n    return np.float64(1.0001)'
        candidate = hep._candidate_source({'entry_point': 'solve'}, '[[]]', code)
        output = StringIO()
        with redirect_stdout(output):
            exec(candidate, {})
        captured = output.getvalue().encode()
        self.assertIn(b'msg\n', captured)
        wire = hep._candidate_outputs(captured, b'')
        self.assertIs(type(reference_values.decode(gzip.decompress(wire))), np.float64)


class GeneratorIdentityTests(unittest.TestCase):
    def test_provenance_pins_current_v3_protocol(self):
        provenance = json.loads((hep.ROOT / 'data/humanevalplus/PROVENANCE.json').read_text())
        self.assertEqual(provenance['protocol'], hep.PROTOCOL)
        self.assertEqual(hep.PROTOCOL, 'humanevalplus-full-inputs-chat-differential-v3')

    def test_generator_digest_tracks_codec_and_reference_template(self):
        digest = hep._generator_digest()
        for name in ('VALUE_CODEC', '_GENERATOR_SOURCE'):
            with self.subTest(name=name), patch.object(hep, name, getattr(hep, name) + '\n'):
                self.assertNotEqual(hep._generator_digest(), digest)


class FakeLauncherTests(unittest.TestCase):
    def capture(self, body, chunk_limit):
        def launch(command, *, stdout, **kwargs):
            self.assertEqual(stdout, sandbox.subprocess.PIPE)
            boot = Path(command[command.index('/work/candidate.py') - 1]).read_text()
            start, complete = [line.rsplit("'", 2)[1].encode() for line in boot.splitlines()
                               if line.startswith("print('BENCH_")]
            read_fd, write_fd = os.pipe()

            def write():
                try:
                    with os.fdopen(write_fd, 'wb') as output:
                        output.write(start + b'\n' + b'REFERENCE_READY\n' + body + complete + b'\n')
                except BrokenPipeError:
                    pass

            writer = threading.Thread(target=write)
            writer.start()
            self.addCleanup(writer.join, 5)
            return SimpleNamespace(pid=-1, stdout=os.fdopen(read_fd, 'rb'), returncode=0,
                                   wait=lambda timeout=None: 0)

        with (patch.object(sandbox.shutil, 'which', return_value='bwrap'),
              patch.object(sandbox.subprocess, 'Popen', side_effect=launch),
              patch.object(sandbox.os, 'killpg') as kill,
              patch.object(sandbox, 'REFERENCE_CAPTURE_LIMIT', chunk_limit)):
            result = sandbox.execute('pass', capture_reference=True, reference_ready=hep.REFERENCE_READY,
                                     candidate_chunk_prefix=hep.CANDIDATE_PAYLOAD,
                                     capture_failure=(Status.RUNTIME_ERROR, 'output_limit_exceeded'))
        self.assertEqual(kill.called, not result['passed'])
        return result

    def test_valid_chunks_interspersed_with_noisy_stdout_over_one_mib(self):
        frame = hep.CANDIDATE_PAYLOAD + b'YQ==\n'
        result = self.capture(frame + b'x' * 1024**2 + b'\n' + frame, 1024)
        self.assertEqual(result['status_reason'], 'output_limit_exceeded')
        self.assertIn('diagnostics', result['stderr'])
        self.assertEqual(result['captured_stdout'], frame)

    def test_chunks_over_capture_limit_with_short_diagnostics(self):
        frame = hep.CANDIDATE_PAYLOAD + b'A' * 131072 + b'\n'
        result = self.capture(b'hello\n' + frame, 65536)
        self.assertEqual(result['status_reason'], 'output_limit_exceeded')
        self.assertIn('chunks', result['stderr'])
        self.assertIn('hello', result['stdout'])

    def test_both_under_limits_even_when_combined_exceed_chunk_limit(self):
        frame = hep.CANDIDATE_PAYLOAD + b'A' * 131072 + b'\n'
        result = self.capture(frame + b'hello\n' + b'x' * 900000 + b'\n', len(frame))
        self.assertEqual(result['status'], Status.PASS)
        self.assertIn('hello', result['stdout'])
        self.assertNotIn('CANDIDATE_PAYLOAD', result['stdout'])
        self.assertEqual(result['captured_stdout'], frame)
