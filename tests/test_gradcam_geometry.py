"""P3-1 fix: Grad-CAM cells are placed at their receptive-field centres (no torch needed).

Run: pytest tests/test_gradcam_geometry.py -q
"""
import numpy as np
import pytest

from src.explain.geometry import cell_centres, resize_matrix, upsample


def test_cifake_cnn_centres():
    c = cell_centres(2, 32)
    assert len(c) == 13                                    # 32 -> 30 -> 15 -> 13
    np.testing.assert_allclose(c, 2 * np.arange(13) + 3.5)  # cell j sees pixels 2j..2j+7
    assert len(cell_centres(1, 32)) == 30 and cell_centres(1, 32)[0] == 1.0
    with pytest.raises(ValueError):
        cell_centres(0)


def test_matrix_rows_sum_to_one_and_hit_centres():
    M = resize_matrix(cell_centres(), 32)
    assert M.shape == (32, 13)
    np.testing.assert_allclose(M.sum(axis=1), 1.0)
    assert np.all(M >= 0)
    # pixels 3 and 4 lie half-way around the centre 3.5 of cell 0 -> clamped / shared
    np.testing.assert_allclose(M[:4, 0], 1.0)              # x = 0..3 all take cell 0 (no centre before 3.5)
    np.testing.assert_allclose(M[4, :2], [0.75, 0.25])     # x = 4: 0.5 px after centre 3.5, jump 2
    np.testing.assert_allclose(M[28:, 12], 1.0)            # x = 28..31 take cell 12 (centre 27.5)


def test_single_cell_lands_on_its_receptive_field():
    """A map with only cell (j, j) active must peak at pixels 2j+3 / 2j+4, not where plain resizing puts it."""
    M = resize_matrix(cell_centres(), 32)
    for j in [0, 6, 12]:
        cam = np.zeros((1, 13, 13)); cam[0, j, j] = 1.0
        out = upsample(cam, M)[0]
        rows = np.flatnonzero(np.isclose(out.max(axis=1), out.max()))
        assert set(range(2 * j + 3, 2 * j + 5)) & set(rows)
    centre = np.zeros((1, 13, 13)); centre[0, 6, 6] = 1.0
    out = upsample(centre, M)[0]
    np.testing.assert_allclose(out, out[::-1, ::-1])       # the middle cell stays symmetric


def test_constant_map_stays_constant():
    out = upsample(np.full((2, 13, 13), 0.7), resize_matrix(cell_centres(), 32))
    np.testing.assert_allclose(out, 0.7)
