"""Stage 4 helper tests: effect size and band summary."""
import numpy as np

from src.analysis.frequency import band, cohens_d


def test_cohens_d_sign_and_size():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, (4000, 2))
    b = np.column_stack([rng.normal(1, 1, 4000), rng.normal(0, 1, 4000)])
    d = cohens_d(a, b)
    assert abs(d[0] - 1) < 0.1 and abs(d[1]) < 0.1   # shifted by one std -> d ~ 1; same -> d ~ 0


def test_band_skips_dc_and_shows_gaps():
    rows = [{"ring_k": k, "cohens_d": d} for k, d in enumerate([5, 0, 1, 1, 0, 0.9, 0.1])]
    assert band(rows) == "k = 2-3, 5"   # ring 0 (DC) ignored even though |d| is large
