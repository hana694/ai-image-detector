# Stage 5B.1 — The CIFAKE paper's CNN: what it states and what we had to assume

Paper: J. J. Bird and A. Lotfi, "CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images", IEEE Access 12 (2024); preprint arXiv:2303.14126. The paper used TensorFlow ("All TensorFlow seeds were set to 1 for replicability"). We use PyTorch (D1), so every Keras/TensorFlow default the paper relies on is written down here and set explicitly in `src/models/cnn.py` / `src/train.py`.

## 1. Which network is "the best CNN" (decision, 2026-12-13, Habiba)
The paper runs two searches:
1. **Feature extractor** (Tables 2–6): 1, 2 or 3 convolutional layers × 16, 32, 64 or 128 filters, **with no dense layers** ("All feature extractors scored relatively highly without the need for dense layers to process the feature maps"). The highest accuracy is **92.98% for 2 layers of 128 filters** (Table 2; loss 0.221; precision 0.948, recall 0.909, F1 0.928 in Tables 4–6).
2. **Dense head** (Tables 7–11): the *lowest-loss* extractor (2 × 32 filters, 92.93%) is extended with 1–3 dense layers of 32–4,096 units; best 93.55% with one layer of 64 units. Figure 5 draws this network ("An example of one of the final model architectures following hyperparameter search").

The abstract and the conclusion name **92.98%** as the result, which is also our pre-registered target (D9, HYPOTHESIS.md). We therefore reproduce **the network that produced 92.98%: 2 × Conv(128) with no hidden dense layer**. The Figure 5 network can be built with `CifakeCNN(conv_filters=(32, 32), dense_units=(64,))`, but it is not our reference. The paper does not reconcile the two numbers; this inconsistency is stated in the report.

## 2. Topology (input 32 × 32 × 3)
| # | Layer | Output shape | Parameters | Source |
|---|---|---|---|---|
| 0 | Rescale ×1/255 | 32×32×3 | 0 | Stated ("Rescale" in Figure 5); factor 1/255 ASSUMED (Keras `Rescaling(1./255)`) |
| 1 | Conv2D, 128 filters, 3×3, stride 1, no padding, ReLU | 30×30×128 | 3,584 | Filters, layers, ReLU, stride 1, no padding: STATED. Kernel 3×3: ASSUMED |
| 2 | MaxPool 2×2 | 15×15×128 | 0 | "pooling" STATED, "Max Pool" in Figure 5; size 2×2 ASSUMED (Keras default) |
| 3 | Conv2D, 128 filters, 3×3, stride 1, no padding, ReLU | 13×13×128 | 147,584 | as row 1 |
| 4 | MaxPool 2×2 | 6×6×128 | 0 | as row 2 |
| 5 | Flatten | 4,608 | 0 | STATED ("flatten the output") |
| 6 | Dense 1, sigmoid | 1 | 4,609 | STATED (single sigmoid output, binary task) |
| | **Total** | | **155,777** | checked in `tests/test_cnn.py` |

## 3. Training settings
| Setting | Paper | Our value | Status |
|---|---|---|---|
| Framework | TensorFlow | PyTorch 2.14.1 (D1) | deviation by team decision |
| Loss | binary cross-entropy | `BCEWithLogitsLoss` (sigmoid + BCE in one stable step) | STATED; mathematically the same |
| Labels | FAKE = 0, REAL = 1 | FAKE = 1, REAL = 0 (project rule) | the sigmoid then outputs P(fake); with one sigmoid unit and BCE this only flips the sign of the last layer |
| Optimiser | not stated | Adam | ASSUMED (the usual Keras choice) |
| Adam settings | not stated | lr 0.001, β1 0.9, β2 0.999, ε 1e-7 | ASSUMED Keras defaults; PyTorch's default ε is 1e-8, so ε is set explicitly |
| Weight initialisation | not stated | Glorot (Xavier) uniform weights, zero biases | ASSUMED Keras defaults; PyTorch's own default (Kaiming uniform, non-zero bias) is replaced |
| Batch size | not stated | 32 | ASSUMED Keras `fit()` default |
| Epochs | not stated | early stopping on validation loss, patience 5, at most 50 epochs; best-epoch weights kept | ASSUMED (the paper selects models by loss; Keras `EarlyStopping(restore_best_weights=True)` behaviour) |
| Dropout, batch norm, augmentation, weight decay | not mentioned | none | not mentioned → not used |
| Input normalisation | "Rescale" | ×1/255, no mean/std standardisation | ASSUMED factor |
| Channel order | Keras channels-last | PyTorch channels-first | no effect: the network is trained from scratch |
| Training data | 100,000 images (CIFAKE train), 20,000 test | 90,000 train; 10,000 validation (our frozen split) used for early stopping and model choice | deviation: the paper describes no validation split, yet its tables are labelled "validation" |
| Seeds | all TensorFlow seeds = 1 | 3 seeds (0, 1, 2), mean ± std (D10) | deviation by design; seed 1 is among ours |
| Hardware | 1 × RTX 3080 Ti | Colab T4 | no effect on the method |
| Decision threshold | not stated | 0.5 on P(fake) | ASSUMED (standard for a sigmoid output) |

## 4. Results the paper reports (for 5B.5 and 8A)
| Network | Accuracy | Precision | Recall | F1 | Loss | Table |
|---|---|---|---|---|---|---|
| 2 × Conv128, no dense (**our target**) | **92.98%** | 0.948 | 0.909 | 0.928 | 0.221 | 2, 4–6 (loss in text) |
| 2 × Conv32 + Dense 64 (Figure 5) | 93.55% | 0.925 | 0.948 | 0.936 | — | 7, 9–11 |

The paper calls its tables "validation" but describes only a train/test division, so it is unclear whether 92.98% is a test or a validation number. D9 compares our **validation** mean with it in 5B.5, and our **test** mean again in Stage 8A.

## 5. Settings we had to assume (for the report and 5B.5)
Kernel size 3×3; pooling size 2×2; rescale factor 1/255; Adam with lr 0.001, β1 0.9, β2 0.999, ε 1e-7; Glorot-uniform initialisation with zero biases; batch size 32; number of epochs (replaced by early stopping on validation loss, patience 5, max 50); threshold 0.5; no dropout or augmentation.
