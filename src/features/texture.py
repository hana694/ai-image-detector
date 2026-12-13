"""Stage 3.5: GLCM texture features.

GLCM = grey-level co-occurrence matrix: for every pair of neighbouring pixels
(distance 1, in 4 directions) count how often grey level i sits next to grey level j.
From that matrix four classic Haralick statistics summarise local texture:
  contrast     - large when neighbours differ a lot (sharp, busy texture)
  homogeneity  - large when neighbours are similar (smooth regions)
  energy       - large when few grey-level pairs dominate (uniform texture)
  correlation  - how linearly predictable a pixel is from its neighbour
"""
import numpy as np
from skimage.feature import graycomatrix, graycoprops

FEATURE_NAMES = ["glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation"]
LEVELS = 32  # quantise 256 grey levels to 32: a 32x32 image has only ~1k pixel pairs per
             # direction, far too few to fill a 256x256 matrix; 32x32 bins gives stable counts
ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]  # 0, 45, 90, 135 degrees


def texture_features(gray: np.ndarray) -> np.ndarray:
    """gray: float image in [0, 1]. Returns the 4 properties, each averaged over the 4 angles
    (averaging makes them independent of texture orientation)."""
    q = np.clip((gray * LEVELS).astype(np.int64), 0, LEVELS - 1).astype(np.uint8)
    glcm = graycomatrix(q, distances=[1], angles=ANGLES, levels=LEVELS,
                        symmetric=True, normed=True)
    props = ["contrast", "homogeneity", "energy", "correlation"]
    values = [graycoprops(glcm, p).mean() for p in props]
    # correlation is undefined (0/0) for a perfectly flat image; report 0 instead of NaN
    return np.nan_to_num(np.array(values, dtype=np.float32), nan=0.0)
