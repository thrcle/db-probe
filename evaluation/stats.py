"""Question-level paired bootstrap."""
import numpy as np

SEED = 20261026
RESAMPLES = 10_000


def paired_bootstrap(a, b) -> tuple[float, float, float]:
    """Difference a − b in EX (percentage points) with its 95% percentile interval."""
    d = np.asarray(a, float) - np.asarray(b, float)
    picks = np.random.default_rng(SEED).integers(0, len(d), size=(RESAMPLES, len(d)))
    means = d[picks].mean(1)
    return 100 * d.mean(), 100 * np.percentile(means, 2.5), 100 * np.percentile(means, 97.5)
