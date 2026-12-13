"""Stage 6.6 tests: the CNN goes through the robustness runner like any detector, and the
hypothesis rule of HYPOTHESIS.md is applied correctly (synthetic data, CPU, no dataset needed).

Run: pytest tests/test_stage6_6.py -q
"""
import numpy as np

from src.attacks import all_attacks
from src.eval.robustness import hypothesis_preview, run_robustness
from src.models.cnn import CNNDetector, CifakeCNN


def test_cnn_detectors_run_through_the_runner():
    rng = np.random.default_rng(0)
    images = rng.integers(0, 256, size=(20, 32, 32, 3), dtype=np.uint8)
    labels = np.arange(20) % 2
    dets = [CNNDetector(CifakeCNN(), name, device="cpu") for name in ("cnn_reference", "cnn_seed1")]
    attacks = [a for a in all_attacks() if a.name in ("clean", "jpeg_q50", "blur_s1.0")]
    rows = run_robustness(dets, images, labels, attacks=attacks, log=lambda m: None)
    assert len(rows) == 6 and {r["model"] for r in rows} == {"cnn_reference", "cnn_seed1"}
    for r in rows:
        assert 0 <= r["accuracy"] <= 1
        assert (r["acc_drop_vs_clean"] == 0) if r["attack"] == "clean" else np.isfinite(r["acc_drop_vs_clean"])


def test_hypothesis_rule():
    # falsified if SVM drop <= CNN mean drop (HYPOTHESIS.md)
    assert "supported" in hypothesis_preview(0.0583, [0.02, 0.03, 0.025])
    assert "falsified" in hypothesis_preview(0.01, [0.02, 0.03, 0.025])
    assert "falsified" in hypothesis_preview(0.025, [0.02, 0.03, 0.025])     # equal -> falsified
    assert "preview" in hypothesis_preview(0.05, [0.01])
