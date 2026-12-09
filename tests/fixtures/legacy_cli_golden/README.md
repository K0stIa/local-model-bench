# Legacy CLI byte goldens

These files capture the byte outputs of `bench compare`, `bench report`, and
`scripts/summarize_expanded.py` from the tree of `origin/main` commit
`a1659a96a9d1d242c41da3e53540e51e09eaab2f`, using
`tests/fixtures/independent_audit/raw`. The absolute path to that input fixture
is stored as `@RAW@`.

To regenerate, run from the current worktree root. The helper runs the exact
commands (including flags, fixture ordering, and the expanded-summary fixture
wrapper) used by `test_legacy_cli_byte_goldens_from_origin_main`, with the
archived tree as their working directory.

```sh
tmp=$(mktemp -d)
git archive a1659a96a9d1d242c41da3e53540e51e09eaab2f | tar -x -C "$tmp"
python3 -B - "$tmp" <<'PY'
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from tests.test_report_matrix import FIXTURES, legacy_outputs

goldens = FIXTURES.parent.parent / 'legacy_cli_golden'
with TemporaryDirectory() as output:
    for name, data in legacy_outputs(Path(sys.argv[1]), Path(output)).items():
        (goldens / name).write_bytes(data.replace(os.fsencode(FIXTURES.resolve()), b'@RAW@'))
PY
```
