"""Report fields and display for Wilson intervals."""

from .stats import wilson_interval


WILSON_NOTE = 'Brackets show the 95% Wilson score interval for a proportion over tasks; with several seeds or repeats the pooled attempts are treated as independent, so the interval is too narrow.'


def wilson_95_bounds(successes, n):
    """Return JSON-ready Wilson bounds for a count and denominator."""
    interval = wilson_interval(successes, n)
    return None if interval is None else list(interval)


def pass_at_1_intervals(metrics):
    """Return bounds for the two existing status-based pass@1 rates."""
    passes = metrics['pass']
    return {
        'pass_at_1_without_exclusions_wilson_95': wilson_95_bounds(passes, metrics['attempted']),
        'pass_at_1_with_exclusions_wilson_95': wilson_95_bounds(
            passes, metrics['pass_at_1_denominator_with_exclusions'],
        ),
    }


def format_rate_interval(rate, interval):
    """Format a proportion and interval for Markdown."""
    if interval is None:
        return 'n/a'
    low, high = interval
    return f'{rate:.4f} [{low:.4f}; {high:.4f}]'


def format_wilson_rate(rate, interval):
    """Format Wilson bounds using the shared interval display."""
    return format_rate_interval(rate, interval)
