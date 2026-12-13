"""Stage 5B.2: the CIFAKE CNN (Bird & Lotfi, IEEE Access 2024), reproduced in PyTorch (D1).

Which network: the paper's headline 92.98% (abstract, conclusion, Table 2) is the feature
extractor with 2 convolutional layers of 128 filters, followed directly by the sigmoid
output ("All feature extractors scored relatively highly without the need for dense
layers"). Team decision 2026-12-13 (Habiba): reproduce exactly that network. The paper's
Figure 5 network (2 x 32 filters + Dense 64, 93.55% in Table 7) can be built with
CifakeCNN(conv_filters=(32, 32), dense_units=(64,)), but is not our reference.

Layer by layer for a 32x32x3 input (all settings + which ones the paper leaves unstated:
docs/paper_settings.md):
  Rescale     uint8 0..255 -> float 0..1 (Keras Rescaling(1/255), "Rescale" in Figure 5)
  Conv2D 128  3x3 kernel, stride 1, no padding, ReLU   32x32x3   -> 30x30x128
  MaxPool     2x2                                       30x30x128 -> 15x15x128
  Conv2D 128  3x3 kernel, stride 1, no padding, ReLU   15x15x128 -> 13x13x128
  MaxPool     2x2                                       13x13x128 -> 6x6x128
  Flatten                                               -> 4,608 values
  Dense 1     sigmoid -> P(FAKE)                        -> 1 value
155,777 trainable parameters.

Labels: the paper codes FAKE = 0, REAL = 1; we code FAKE = 1 (project rule), so the single
sigmoid output is P(fake). With one sigmoid unit and binary cross-entropy this is the same
model with the sign of the last layer flipped, so it changes nothing.

The network returns the LOGIT z (the value before the sigmoid); P(fake) = sigmoid(z). Training
uses BCEWithLogitsLoss = sigmoid + binary cross-entropy in one numerically stable step, and
Grad-CAM (Stage 7) needs the logit, not the probability.

Keras defaults reproduced explicitly (TensorFlow is what the paper used):
  - weights: Glorot (Xavier) uniform, biases: zeros  -> keras_init()
  - Adam: learning rate 0.001, beta1 0.9, beta2 0.999, epsilon 1e-7 (PyTorch's default
    epsilon is 1e-8, so it is set by hand) -> KERAS_ADAM
  - batch size 32 (Keras model.fit default) -> BATCH_SIZE
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.models.common import sha256_of

CNN_NAME = "cnn_reference"            # exact name: CNN colour in the figures, \RN{...@cnn@...} report keys
PAPER_CONV_FILTERS = (128, 128)       # Table 2: 2 layers x 128 filters = 92.98%
PAPER_DENSE_UNITS = ()                # no hidden dense layer in that network
KERNEL_SIZE = 3                       # ASSUMED (unstated); the usual Keras Conv2D choice (3, 3)
POOL_SIZE = 2                         # ASSUMED size; Keras MaxPooling2D default (2, 2)
KERAS_ADAM = {"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-7}   # ASSUMED: Keras Adam defaults
BATCH_SIZE = 32                       # ASSUMED: Keras fit() default
EVAL_BATCH = 1000                     # inference only; fixed so every run gives identical numbers
CNN_MANIFEST = "cnn_models.json"      # results/: config, seeds, files, SHA-256, reference seed


class CifakeCNN(nn.Module):
    """Conv(3x3, ReLU) + MaxPool(2x2) per entry of conv_filters, Flatten, optional ReLU dense
    layers, and one output unit (the logit of FAKE)."""

    def __init__(self, conv_filters=PAPER_CONV_FILTERS, dense_units=PAPER_DENSE_UNITS, in_size: int = 32):
        super().__init__()
        self.config = {"conv_filters": list(conv_filters), "dense_units": list(dense_units), "in_size": in_size}
        layers, channels, size = [], 3, in_size
        for f in conv_filters:
            # padding=0 = Keras padding='valid' ("stride = 1 and no padding" in the paper)
            layers += [nn.Conv2d(channels, f, KERNEL_SIZE, stride=1, padding=0), nn.ReLU(),
                       nn.MaxPool2d(POOL_SIZE)]
            channels, size = f, (size - KERNEL_SIZE + 1) // POOL_SIZE
        self.features = nn.Sequential(*layers)
        head, n = [nn.Flatten()], channels * size * size
        for u in dense_units:
            head += [nn.Linear(n, u), nn.ReLU()]
            n = u
        head.append(nn.Linear(n, 1))
        self.classifier = nn.Sequential(*head)
        keras_init(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: float (N, 3, 32, 32) in [0, 1] -> logit of FAKE, shape (N,)."""
        return self.classifier(self.features(x)).squeeze(1)

    @property
    def gradcam_layer(self) -> nn.Module:
        """The ReLU after the last convolution (Stage 7 hooks it). In Keras, Conv2D(activation='relu')
        outputs the activated map, so 'last conv layer' there = conv + ReLU here: 13x13x128."""
        idx = max(i for i, m in enumerate(self.features) if isinstance(m, nn.Conv2d))
        return self.features[idx + 1]


def keras_init(model: nn.Module) -> None:
    """Keras defaults: kernel_initializer='glorot_uniform', bias_initializer='zeros'.
    Glorot uniform draws from U(-a, a), a = sqrt(6 / (fan_in + fan_out)); for a conv layer
    fan = kernel_h * kernel_w * channels, the same rule PyTorch's xavier_uniform_ uses.
    (PyTorch's own default is Kaiming-uniform weights and non-zero biases, so this matters.)"""
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def check_images(images) -> np.ndarray:
    images = np.asarray(images)
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != (32, 32, 3):
        raise ValueError(f"expected uint8 (N, 32, 32, 3), got {images.dtype} {images.shape}")
    return images


def to_input(batch: torch.Tensor) -> torch.Tensor:
    """uint8 (N, 32, 32, 3) tensor (any device) -> float (N, 3, 32, 32) in [0, 1].
    The ONE normalisation used in training, validation, the Detector and Grad-CAM: /255 only
    (Keras Rescaling(1/255)), no mean/std standardisation (the paper names only 'Rescale')."""
    return batch.permute(0, 3, 1, 2).float().div(255.0)


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CNNDetector:
    """Detector interface (Stage 6): name + predict_proba(uint8 (N, 32, 32, 3)) -> P(fake) (N,).
    Normalises exactly as in training, eval mode, no gradients, fixed batches; CPU or GPU."""

    def __init__(self, model: CifakeCNN, name: str = CNN_NAME, device=None, batch_size: int = EVAL_BATCH):
        self.device = torch.device(device) if device is not None else default_device()
        self.model = model.to(self.device).eval()
        self.name, self.batch_size = name, batch_size

    @torch.no_grad()
    def predict_proba(self, images) -> np.ndarray:
        images = check_images(images)
        self.model.eval()
        out = []
        for i in range(0, len(images), self.batch_size):
            x = to_input(torch.from_numpy(images[i:i + self.batch_size]).to(self.device))
            out.append(torch.sigmoid(self.model(x)).double().cpu())
        p = torch.cat(out).numpy() if out else np.empty(0)
        return np.clip(p, 0.0, 1.0)


# ---------------- saving / loading (weights live in Drive weights/, never in git) ----------------

def save_cnn(model: CifakeCNN, path: Path, **info) -> None:
    """state_dict + architecture config (+ info such as seed, epoch). Written to a temporary
    file first and then renamed, so a disconnect mid-write never leaves a broken file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"state_dict": state, "config": model.config, **info}, tmp)
    tmp.replace(path)


def load_cnn(path: Path, expected_sha256: str = None, device=None) -> CifakeCNN:
    """Rebuild the network from its saved config and load the weights; refuses a file whose
    SHA-256 differs from the recorded one. weights_only=True: no arbitrary code is unpickled."""
    path = Path(path)
    if expected_sha256 is not None and sha256_of(path) != expected_sha256:
        raise ValueError(f"{path.name}: SHA-256 does not match the recorded value")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    model = CifakeCNN(tuple(cfg["conv_filters"]), tuple(cfg["dense_units"]), cfg["in_size"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device if device is not None else default_device()).eval()


def load_cnn_detector(weights_dir: Path, results_dir: Path, seed=None, device=None) -> CNNDetector:
    """The reference checkpoint (median validation seed, D10) as CNNDetector 'cnn_reference';
    with seed=s, that seed's model as 'cnn_seed{s}' (for the 3-seed hypothesis file, Q8).
    Files and SHA-256 come from results/cnn_models.json (written by src/train.py)."""
    info = json.loads((Path(results_dir) / CNN_MANIFEST).read_text())
    s = info["reference_seed"] if seed is None else seed
    entry = info["seeds"][str(s)]
    model = load_cnn(Path(weights_dir) / entry["file"], entry["sha256"], device)
    return CNNDetector(model, CNN_NAME if seed is None else f"cnn_seed{s}", device)
