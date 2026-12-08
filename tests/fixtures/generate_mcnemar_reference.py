"""Print the McNemar exact p-value fixture used by tests/test_stats.py.

Needs scipy and statsmodels (not project dependencies):
    python3 -m venv /tmp/sv && /tmp/sv/bin/pip install scipy statsmodels
    /tmp/sv/bin/python tests/fixtures/generate_mcnemar_reference.py
"""
from scipy.stats import binomtest
from statsmodels.stats.contingency_tables import mcnemar

PAIRS = [(0, 0), (0, 1), (1, 0), (3, 14), (5, 5), (0, 12), (2, 9), (10, 25), (17, 30), (40, 41),
         (100, 160), (0, 40), (7, 8)]
for b, c in PAIRS:
    p = mcnemar([[0, b], [c, 0]], exact=True).pvalue
    q = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    assert abs(p - q) < 1e-12, (b, c, p, q)
    print(f'({b}, {c}, {float(p)!r}),')
