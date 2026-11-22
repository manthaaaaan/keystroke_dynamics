# AI-Enhanced Authentication Framework Using Keystroke Dynamics and Behavioral Biometrics

An enterprise-grade, multi-tier behavioral biometrics authentication platform powered by:
1. **Statistical Anomaly Detection** (Z-Score + Sigmoid Deviations)
2. **Deep Metric Learning** (Siamese Multi-Layer Perceptron with Contrastive Loss in PyTorch)
3. **Gradient Boosted Decision Trees** (XGBoost Multi-Class Classification)

Inspired by the CMU Keystroke Dynamics Benchmark (Killourhy & Maxion, 2009) and modern zero-trust security standards, this framework extracts timing rhythms from raw interaction streams to provide continuous biometric verification.

---

## 🏛 Multi-Tier Authentication Architecture

```
                       Raw Keystroke Interaction Stream
                                       │
                                       ▼
                     DataPreprocessor.clean_keystrokes()
                                       │
                                       ▼
                    FeatureExtractor.extract_features()
                                       │
                         [ 14-Dimensional Vector ]
                                       │
         ┌─────────────────────────────┼─────────────────────────────┐
         │                             │                             │
         ▼                             ▼                             ▼
[ Tier 1: Statistical ]     [ Tier 2: Deep Learning ]     [ Tier 3: Multi-Class ]
Behavioral Anomaly Detector   Siamese MLP Authenticator     XGBoost Classifier
(Z-Score Distance Matrix)     (Unit Hypersphere Metric)     (Posterior Probabilities)
         │                             │                             │
         └─────────────────────────────┼─────────────────────────────┘
                                       ▼
                        [ Ensemble Evidence Fusion ]
                        Default Weights: (1.0, 0.0, 0.0)
                                       │
                                       ▼
                  [ Final Access Decision Engine ]
                  • GRANTED (Score <= 0.35)
                  • STEP_UP_2FA (0.35 < Score <= 0.65)
                  • DENIED (Score > 0.65)
```

---

## 🔬 Deep Learning: Siamese MLP Architecture

### 1. Metric Learning Formulation
The Siamese network maps a 14-dimensional keystroke feature vector $\mathbf{x} \in \mathbb{R}^{14}$ into a 16-dimensional embedding space:
$$f_\theta(\mathbf{x}): \mathbb{R}^{14} \longrightarrow \mathbb{R}^{16}$$

Embeddings are projected onto a **unit hypersphere** via $L_2$ normalization:
$$\mathbf{e} = \frac{f_\theta(\mathbf{x})}{\|f_\theta(\mathbf{x})\|_2}, \quad \|\mathbf{e}\|_2 = 1$$

### 2. Network Topology (Embedding Tower)
Each branch shares identical weights:
- **Input Layer:** 14 features (`dwell_mean/std/median/min/max`, `flight_ud_mean/std/median`, `flight_dd_mean/std/median`, `typing_speed_cps`, `pause_frequency`, `backspace_ratio`)
- **Dense Layer 1:** `Linear(14, 64)` $\rightarrow$ `BatchNorm1d(64)` $\rightarrow$ `ReLU` $\rightarrow$ `Dropout(0.20)`
- **Dense Layer 2:** `Linear(64, 32)` $\rightarrow$ `BatchNorm1d(32)` $\rightarrow$ `ReLU` $\rightarrow$ `Dropout(0.10)`
- **Dense Layer 3:** `Linear(32, 16)` $\rightarrow$ $L_2$ Normalization

### 3. Loss Function
Trained with **Contrastive Loss** over pairs $(\mathbf{x}_1, \mathbf{x}_2)$ with label $y \in \{0, 1\}$ ($y=1$ for genuine, $y=0$ for impostor):
$$\mathcal{L}(\mathbf{e}_1, \mathbf{e}_2, y) = \frac{1}{2} y \, d^2 + \frac{1}{2} (1 - y) \max(0, m - d)^2$$
where $d = \|\mathbf{e}_1 - \mathbf{e}_2\|_2$ is the Euclidean distance and margin $m = 1.0$.

### 4. Similarity Scoring & Verification
Cosine similarity between normalized embeddings:
$$s = \mathbf{e}_1 \cdot \mathbf{e}_2 = 1 - \frac{1}{2} d^2 \in [-1, 1]$$
Normalized biometric similarity:
$$S = \frac{s + 1}{2} \in [0, 1]$$

During authentication, a probe is evaluated against all $K$ enrolled gallery templates $\{\mathbf{g}_1, \dots, \mathbf{g}_K\}$ of the claimed user:
$$S_{\text{effective}} = 0.70 \cdot \bar{S} + 0.30 \cdot \max_k(S_k)$$

---

## 📊 Empirical Evaluation & Benchmark

Both models were benchmarked on the Carnegie Mellon University (CMU) Keystroke Dynamics Challenge dataset (20,400 sessions, 51 subjects, 400 sessions/subject) under strict leakage-free splits:
- **Training/Validation Pool:** 41 subjects (16,400 sessions)
  - Train: 320 sessions/subject (13,120 sessions, 28,700 balanced pairs)
  - Validation: 40 sessions/subject (1,640 sessions, 4,920 pairs)
  - Known-User Test: 40 sessions/subject (1,640 sessions, 4,920 pairs)
- **Unseen Generalization Test Set:** 10 completely held-out subjects (4,000 sessions, 5,000 pairs)

### Quantitative Comparison

| Metric | Baseline XGBoost | Siamese MLP (Seen Users) | Siamese MLP (Unseen Users - Zero Shot) |
|---|---|---|---|
| **Paradigm** | Multi-Class Identification | Deep Metric Verification | Zero-Shot Metric Verification |
| **Accuracy** | 39.51% (41 classes) | **82.36%** | **78.54%** |
| **ROC-AUC** | N/A (Multi-class) | **0.9070** | **0.8703** |
| **Equal Error Rate (EER)** | N/A | **17.64%** | **21.46%** |
| **FAR @ EER** | N/A | 17.64% | 21.44% |
| **FRR @ EER** | N/A | 17.64% | 21.48% |
| **Precision** | 0.3924 (Weighted) | **0.8236** | **0.7855** |
| **Recall** | 0.3951 (Weighted) | **0.8236** | **0.7852** |
| **F1-Score** | 0.3924 (Weighted) | **0.8236** | **0.7854** |
| **Inference Latency** | 0.026 ms / sample | **0.002 ms / pair** | **0.002 ms / pair** |
| **Training Time** | 10.69 s | 26.00 s (20 epochs) | Zero (Inference Only) |
| **Generalizes to Unseen Users?** | No (Requires Retraining) | N/A | **Yes (Zero-Shot)** |

*Confusion Matrix (Seen Users Test Set: 4,920 pairs):*
- True Negative (Impostor Correctly Rejected): 2,026
- False Positive (Impostor Accepted): 434
- False Negative (Genuine Rejected): 434
- True Positive (Genuine Correctly Accepted): 2,026

---

## ⚙️ Configuration & Backward Compatibility

### Zero-Weight Guarantee
To preserve 100% backward compatibility, the framework uses configurable ensemble weights:
```python
# backend/config.py
ENSEMBLE_WEIGHT_ANOMALY = 1.0   # Default: 1.0 (Anomaly detector alone drives decisions)
ENSEMBLE_WEIGHT_XGB     = 0.0   # Default: 0.0 (XGBoost display-only)
ENSEMBLE_WEIGHT_SIAMESE = 0.0   # Default: 0.0 (Siamese MLP display-only)
```
When `ENSEMBLE_WEIGHT_SIAMESE = 0.0` and `XGB = 0.0`:
$$\text{Fused Score} = \text{Anomaly Score}$$
The application behaves identically to the baseline.

### Activating Deep Learning Fusion
To include Siamese MLP in the decision loop, update environment variables or call `POST /api/model/ensemble/weights`:
```bash
# Example: 70% Anomaly + 30% Siamese MLP
export ENSEMBLE_WEIGHT_ANOMALY=0.70
export ENSEMBLE_WEIGHT_SIAMESE=0.30
export ENSEMBLE_WEIGHT_XGB=0.0
```

---

## 🛠 Model Retraining & Testing

### 1. Retrain Siamese MLP
```bash
python train_siamese_mlp.py
```
Outputs trained artifacts into `saved_models/`:
- `siamese_mlp.pt`: Model state dictionary
- `siamese_scaler.joblib`: Standard scaler fitted on training sessions
- `siamese_config.json`: Thresholds, architecture hyperparameters
- `siamese_metrics.json`: Detailed evaluation metrics and sampled ROC curve

### 2. Run Comprehensive Test Suite
```bash
python tests/test_siamese_and_auth.py
```
Validates zero-weight equivalence, genuine/impostor discrimination, missing feature handling, insufficient enrollment resilience, and corrupted file recovery.

---

## 🚀 Quickstart & Setup

### Prerequisites
- Python 3.9+
- Packages: `pip install -r requirements.txt`

### Running the System
```bash
python run.py
```
Open your browser at: **`http://127.0.0.1:8000`**

### Pre-Seeded Demo Profiles
- `alice_admin` (`password123`) - Fast touch typist (~82ms Dwell, 95ms Flight)
- `bob_engineer` (`securepass456`) - Methodical typist (~155ms Dwell, 210ms Flight)

---

## ⚠️ Limitations & Roadmap

1. **Fixed-Text vs. Free-Text:** The current Siamese MLP is trained on the CMU benchmark which uses a fixed password string (`.tie5Roanl`). Keystroke dynamics can exhibit higher intra-class variance during natural free-text typing.
2. **Phase 2 (LSTM Sequential Tower):** When $\ge 200$ raw live interaction sessions with varying text lengths are accumulated in `keystroke_biometrics.db`, the architecture can be extended with a Recurrent/Bidirectional LSTM tower consuming raw $(T, 3)$ temporal step arrays.
3. **Hardware & Environment Variations:** Keyboard switch types (mechanical vs. membrane vs. laptop scissor keys) can shift physical dwell and flight distributions; local calibration via user enrollment samples is essential.
