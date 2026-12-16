"""Stage 7 (P3-1 fix): put each Grad-CAM cell back over the pixels it actually looks at.

WHY: the last conv map of the CIFAKE CNN is 13x13 for a 32x32 image. Plain bilinear resizing
(F.interpolate, align_corners=False) spreads the 13 cells evenly over the 32 pixels, so cell 0
lands at pixel ~0.7 and cell 12 at ~30.3. But cell j really looks at input pixels 2j .. 2j+7
(receptive field 8x8), whose centre is pixel 2j + 3.5: the 13 centres run from 3.5 to 27.5.
Plain resizing therefore stretches the map about 3 px outward on every side (~10% of the image).

HOW: follow one cell's centre back through the network. Two numbers describe where cell j sits
in input pixel coordinates:  centre(j) = start + j * jump.
  - a 3x3 "valid" convolution (stride 1) moves the start by (3 - 1) / 2 * jump = 1 * jump
  - a 2x2 max pool (stride 2) moves the start by (2 - 1) / 2 * jump = 0.5 * jump and doubles jump
For CifakeCNN (conv, pool, conv; Grad-CAM after the 2nd conv + ReLU, before the 2nd pool):
  conv1: start 1, jump 1;  pool1: start 1.5, jump 2;  conv2: start 3.5, jump 2  ->  2j + 3.5.
Each output pixel x is then linearly interpolated between the two cells whose centres surround
it; pixels outside the first/last centre (x < 3.5 or x > 27.5) take the nearest cell's value
(no cell is centred there, so nothing better is known). This is written as a (32, 13) matrix M,
so a map is resized by  cam32 = M @ cam13 @ M.T  (separable: rows, then columns).

Pure numpy, no torch: tested in tests/test_gradcam_geometry.py.
"""
import numpy as np

CONV_KERNEL = 3
POOL_SIZE = 2


def cell_centres(n_conv: int = 2, in_size: int = 32, kernel: int = CONV_KERNEL, pool: int = POOL_SIZE) -> np.ndarray:
    """Input-pixel centre of every cell of the LAST conv map (after its ReLU, before its pool)
    of a network made of n_conv blocks (valid conv kernel x kernel + max pool pool x pool)."""
    if n_conv < 1:
        raise ValueError("n_conv must be >= 1")
    start, jump, size = 0.0, 1.0, in_size
    for layer in range(n_conv):
        start += (kernel - 1) / 2 * jump          # valid conv: first output centred (k-1)/2 pixels in
        size = size - kernel + 1
        if layer < n_conv - 1:                    # the pool after the LAST conv is not part of the map
            start += (pool - 1) / 2 * jump
            jump *= pool
            size //= pool
    if size < 1:
        raise ValueError("input too small for this many layers")
    return start + jump * np.arange(size)


def resize_matrix(centres: np.ndarray, out_size: int = 32) -> np.ndarray:
    """(out_size, len(centres)) matrix: row x holds the linear-interpolation weights of the two
    cells whose centres surround pixel x (clamped to the first/last cell outside them).
    Every row sums to 1, so a constant map stays constant."""
    centres = np.asarray(centres, dtype=np.float64)
    n = len(centres)
    pos = np.interp(np.arange(out_size, dtype=np.float64), centres, np.arange(n, dtype=np.float64))
    lo = np.floor(pos).astype(int).clip(0, n - 1)
    hi = (lo + 1).clip(0, n - 1)
    w_hi = pos - lo
    M = np.zeros((out_size, n))
    np.add.at(M, (np.arange(out_size), lo), 1.0 - w_hi)
    np.add.at(M, (np.arange(out_size), hi), w_hi)
    return M


def upsample(cams: np.ndarray, M: np.ndarray) -> np.ndarray:
    """(N, n, n) maps -> (N, out, out) with the receptive-field-aligned matrix M."""
    return np.einsum("xi,nij,yj->nxy", M, cams, M)
