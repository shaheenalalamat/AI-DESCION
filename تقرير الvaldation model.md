# Stage 1: Data Engineering & Input-Validation Gatekeeper (`EFGatekeeper`)

## 1. System Overview & Role in the Pipeline
In an automated clinical Left Ventricular Ejection Fraction (LVEF) estimation pipeline, passing corrupted, static, or non-echocardiogram (Out-of-Domain) inputs directly into a spatiotemporal regression model leads to unreliable predictions. To prevent silent failures, **Stage 1** implements a lightweight, two-tier input-validation module (**`EFGatekeeper`**) positioned immediately before the Stage 2 EF regression model:

1. **Temporal Heartbeat-Motion Verification (Rule-Based Filter):** Rejects frozen or static video clips lacking cardiac cycle motion prior to neural network inference.
2. **Spatial Quality & Domain Verification (Deep Learning Classifier):** Evaluates sampled frames using a fine-tuned **MobileNetV2** binary classifier (`1 = Valid Echocardiogram`, `0 = Invalid / Corrupted / Non-Echo`).

---

## 2. Data Preparation & Caching Pipeline (`echonet_cache`)
The EchoNet-Dynamic dataset was preprocessed, standardized to $112 \times 112$ single-channel grayscale frames (`uint8`), and serialized into contiguous memory-mapped NumPy arrays (`mmap_mode="r"`) alongside a metadata index (`cache_index.csv`) to enable zero-overhead random access without RAM exhaustion.

| Dataset Split | Cached File | Total Frames | Frame Resolution | Data Type |
| :--- | :--- | :---: | :---: | :---: |
| **Training Set** | `frames_train.npy` | 659,561 | $112 \times 112$ | `uint8` (Grayscale) |
| **Validation Set** | `frames_val.npy` | 114,737 | $112 \times 112$ | `uint8` (Grayscale) |
| **Test Set** | `frames_test.npy` | 113,560 | $112 \times 112$ | `uint8` (Grayscale) |
| **Total Cached** | `echonet_cache` | **887,858** | $112 \times 112$ | `uint8` (Grayscale) |

---

## 3. Gatekeeper Dataset Synthesis & Augmentation Strategy
To ensure balanced learning and strict boundary separation, `GatekeeperDataset` generates balanced mini-batches on the fly (**50% Valid** vs. **50% Invalid**, distributed equally at **12.5%** across four negative categories):

* **Positive Class (`Label = 1` — Valid Echocardiograms):** Clean echocardiogram frames augmented with mild, clinically realistic variations: brightness/contrast/gamma jitter ($\gamma \in [0.80, 1.25]$, gain $\in [0.85, 1.20]$), minor spatial shifts ($\pm 4\text{ px}$), small rotations ($\pm 5^\circ$), and scale jitter ($0.95\text{--}1.05$).
* **Negative Class (`Label = 0` — Invalid / Rejected Inputs):**
  * **Category 1 — Severe Blur:** Heavy Gaussian blur ($\sigma \in [3.5, 8.0]$), directional motion blur ($14\text{--}40\text{ px}$ streak), and combined Gaussian + motion blur.
  * **Category 2 — Noise & Ultrasound Artefacts:** Multiplicative Rayleigh/exponential speckle noise, heavy additive Gaussian noise, salt-and-pepper corruption ($10\%\text{--}40\%$), horizontal scanline dropout, and combined speckle + scanlines.
  * **Category 3 — Exposure & Occlusion:** Severe underexposure (near-black frames), overexposure (washed-out white frames), and large rectangular black occlusions covering $\ge 25\%$ of the frame area.
  * **Category 4 — Out-of-Domain (OOD) Non-Echo:** Geometric orientation errors ($90^\circ, 180^\circ, 270^\circ$ rotations and vertical flips inverting the apical ultrasound cone), photographic negatives, synthetic shapes/gradients/noise textures, and **1,504 real external non-echo images** (`1,052` train / `226` validation / `226` test) sampled from 26,016 external medical and natural images (chest X-rays, brain MRI scans, and natural objects) with strict dataset-level split isolation to prevent data leakage.

---

## 4. Model Architecture & Training Configuration
* **Backbone Architecture:** `MobileNetV2` (`2.23M` trainable parameters) initialized with pretrained `ImageNet1K_V1` weights.
* **In-Model Preprocessing:** Single-channel grayscale tensors $(B, 1, 112, 112) \in [0, 1]$ are expanded to 3 channels and standardized using ImageNet statistics ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$) inside the model forward pass for self-contained deployment.
* **Classification Head:** Replaced with `Dropout(0.2)` followed by a single linear output neuron (`1 logit`) trained with `BCEWithLogitsLoss`.
* **Two-Phase Transfer Learning Schedule:**
  * **Hardware & Precision:** NVIDIA Tesla T4 GPU with Automatic Mixed Precision (`AMP` FP16).
  * **Schedule:** 8 epochs $\times$ 200 steps/epoch $\times$ batch size 128 (`204,800` training samples).
  * **Phase 1 (Epoch 1 — Head Warm-Up):** Backbone frozen (`BatchNorm` kept in `eval` mode); classifier head trained at $\text{LR}_{\text{head}} = 2 \times 10^{-3}$.
  * **Phase 2 (Epochs 2–8 — Full Fine-Tuning):** End-to-end fine-tuning using `AdamW` ($\text{LR}_{\text{backbone}} = 4 \times 10^{-4}$, $\text{LR}_{\text{head}} = 2 \times 10^{-3}$, weight decay $10^{-2}$), `CosineAnnealingLR`, and gradient norm clipping (`max_norm = 2.0`).

---

## 5. Experimental Results & Evaluation

### A. Frame-Level Classification Performance
Evaluated on fixed, leak-free splits of **4,000 validation frames** and **10,000 held-out test frames** (50% valid / 50% invalid at decision threshold `0.50`):

| Evaluation Split | Total Frames | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Confusion Matrix (`TN / FP / FN / TP`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation (Best Epoch 8)** | 4,000 | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.00000** | `2000 / 0 / 0 / 2000` |
| **Held-Out Test Set** | 10,000 | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.00000** | `5000 / 0 / 0 / 5000` |

Across all 10,000 test frames, the classifier achieved **100.00% accuracy** across every individual category and all 20 sub-types (`n = 5,000` valid echoes, `n = 1,250` blur, `n = 1,250` noise/scanlines, `n = 1,250` exposure/occlusion, and `n = 1,250` OOD non-echo).

### B. Temporal Motion Calibration & Clip-Level Validation
1. **Motion Threshold Calibration:** Measured across 300 real validation clips ($L = 32$, sampling period $2$), mean inter-frame pixel difference $\text{mean}(|I_{t+1} - I_t|)$ ranged from a minimum of `4.93` (1st percentile `6.56`, median `11.13`, max `18.06`), establishing a conservative frozen-video rejection threshold of **`motion_threshold = 1.00`**.
2. **End-to-End Video Clip Evaluation:** Tested on **120 held-out test clips** using the production decision rule (`motion >= 1.00`, 6-frame mean $P(\text{valid}) \ge 0.85$, and single-frame minimum $P(\text{valid}) \ge 0.50$):

| Clip Test Scenario (120 Held-Out Test Videos) | Accepted (%) | Rejected by Motion Rule (%) | Rejected by CNN (%) |
| :--- | :---: | :---: | :---: |
| **Clean Real Echocardiogram Clips** | **100.0%** | 0.0% | 0.0% |
| **Corrupted: Severe Blur** | **0.0%** | 0.0% | **100.0%** |
| **Corrupted: Noise / Scanline Artefacts** | **0.0%** | 0.0% | **100.0%** |
| **Corrupted: Exposure / Occlusion** | **0.0%** | 0.0% | **100.0%** |
| **Corrupted: OOD Non-Echo** | **0.0%** | 0.0% | **100.0%** |
| **Frozen Video (Static Repeated Frame)** | **0.0%** | **100.0%** | 0.0% |

Sensitivity analysis across probability thresholds from `0.50` to `0.95` confirmed **100.0% acceptance** of clean clips and **0.0% acceptance** of all invalid clip categories across the entire threshold range.

### C. Visual Validation Report (`ef_gatekeeper_validation_report.png`)
Qualitative verification on 48 unseen test samples confirms sharp probability separation between valid and invalid inputs:
* **Valid Echoes (Row 1):** Real apical four-chamber ultrasound views are accepted with $P(\text{valid}) = 1.000$.
* **Degraded Echoes (Rows 2–4):** Motion-blurred, speckle-noisy, scanline-corrupted, over/under-exposed, and occluded echocardiograms are rejected with $P(\text{valid}) = 0.000$.
* **Out-of-Domain Inputs (Rows 5–6):** Geometric distortions (inverted cones, shapes, gradients) as well as external chest X-rays, human portraits, and natural photographs are rejected with $P(\text{valid}) = 0.000$.

---

## 6. Deployment Artifacts & Stage 2 Integration Interface
Stage 1 exports three production-ready artifacts:
* **`ef_gatekeeper.py`**: Self-contained inference wrapper (`EFGatekeeper` class) supporting both Arabic (`lang="ar"`) and English (`lang="en"`) diagnostic feedback messages.
* **`ef_gatekeeper_mobilenetv2.pth`**: Trained PyTorch model weights and calibrated thresholds (`9.1 MB`).
* **`ef_gatekeeper.onnx`**: Exported ONNX computation graph for cross-platform deployment.

### Stage 2 Pipeline Integration Example
```python
from ef_gatekeeper import EFGatekeeper

gatekeeper = EFGatekeeper(weights_path="ef_gatekeeper_mobilenetv2.pth", lang="ar")
is_valid, confidence, message = gatekeeper.validate_video(video_uint8, threshold=0.85)  # shape: (L, 112, 112)

if is_valid:
    # Forward validated clip to Stage 2 EF Regression Model
    ef_prediction = ef_model.predict(video_uint8)
else:
    # Block inference and return descriptive rejection reason
    print(message)
```