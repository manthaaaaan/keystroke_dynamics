# AI-Enhanced Authentication Framework Using Keystroke Dynamics and Behavioral Biometrics

An enterprise-grade, multi-tier behavioral biometrics authentication platform powered by **XGBoost (Gradient Boosted Decision Trees)** and **Statistical Anomaly Detection**.

Inspired by Kartik Shenoy's seminal research on Kaggle (*Keystroke Dynamics Analysis and Prediction w/ XGB*) and the CMU Keystroke Dynamics Benchmark, this system captures non-intrusive timing rhythms from keyboard and mouse interactions to provide continuous Zero-Trust verification.

---

## 🏛 System Flow Architecture

The framework strictly follows the 4-phase behavioral biometric architecture:

```
[ Phase 1: Data Collection & Preprocessing ]
        │  • Keystroke Events (keydown, keyup, timestamp, keycode)
        │  • Mouse Kinematics (trajectory x/y, velocity, click intervals)
        │  • Noise Filtering & Rollover Normalization
        ▼
[ Phase 2: Feature Extraction & Selection ]
        │  • Dwell Times: Hold duration (t_release - t_press)
        │  • Flight Times: Up-to-Down (UD) and Down-to-Down (DD)
        │  • Typing Cadence: Chars/sec, hesitations, error corrections
        │  • Mouse Patterns: Velocity distribution, curvature straightness
        ▼
[ Phase 3: Model Training & Profile Creation ]
        │  • XGBoost Multi-Class Classifier: User identification & probabilities
        │  • User Behavioral Profile: Baseline Gaussian distribution & covariance
        │  • SQLite Profile Database: Enrolled signatures & audit trails
        ▼
[ Phase 4: Authentication & Monitoring ]
        │  • Real-Time Authentication: Password + Biometric Cadence
        │  • Continuous Session Guard: Live Zero-Trust background monitoring
        │  • Access Decision: GRANTED (High Trust) | STEP-UP 2FA | DENIED (Impostor)
```

---

## 🔬 Mathematical & Biometric Foundations

### 1. Keystroke Dynamics Metrics
- **Dwell Time ($H_i$):**
  $$H_i = t_{\text{release}, i} - t_{\text{press}, i}$$
- **Up-to-Down Flight Time ($UD_{i, i+1}$):**
  $$UD_{i, i+1} = t_{\text{press}, i+1} - t_{\text{release}, i}$$
- **Down-to-Down Flight Time ($DD_{i, i+1}$):**
  $$DD_{i, i+1} = t_{\text{press}, i+1} - t_{\text{press}, i} = H_i + UD_{i, i+1}$$
- **Key Rollover:** Handled when $UD_{i, i+1} < 0$ (subsequent key pressed before previous released).

### 2. Mouse Kinematics Metrics
- **Trajectory Curvature Ratio ($C_r$):**
  $$C_r = \frac{\sqrt{(x_{\text{end}} - x_{\text{start}})^2 + (y_{\text{end}} - y_{\text{start}})^2}}{\sum_{k=1}^{N-1} \sqrt{(x_{k+1} - x_k)^2 + (y_{k+1} - y_k)^2}}$$
- **Click Dwell Time:** Duration mouse button is depressed.

### 3. Dual-Tier AI Decision Engine
1. **Tier 1 (XGBoost Classifier):**
   - Trained on the 19-dimensional biometric vector across the user population.
   - Evaluates multi-class posterior probability $P(\text{User}_k \mid \mathbf{x})$.
2. **Tier 2 (Continuous Anomaly Scorer):**
   - Computes weighted standardized Mahalanobis/Z-score deviation against the claimed user's enrolled profile $\boldsymbol{\mu}_k, \boldsymbol{\sigma}_k$:
     $$z_j = \left|\frac{x_j - \mu_{k,j}}{\sigma_{k,j}}\right|$$
   - Maps aggregate deviation to a sigmoid anomaly score $S_{\text{anomaly}} \in [0.0, 1.0]$.
   - **Access Decision Rule:**
     - $S_{\text{anomaly}} \le 0.35 \implies$ **ACCESS GRANTED (Trusted)**
     - $0.35 < S_{\text{anomaly}} \le 0.65 \implies$ **STEP-UP 2FA (Moderate Deviation)**
     - $S_{\text{anomaly}} > 0.65 \implies$ **ACCESS DENIED (Impostor / Robot Alert)**

---

## 🚀 Quickstart & Setup

### Prerequisites
- Python 3.9+
- Packages: `pip install fastapi uvicorn xgboost scikit-learn numpy pandas joblib`

### Running the System
From the project root:
```bash
python run.py
```
Open your browser at: **`http://127.0.0.1:8000`**

---

## 💻 Testing & Simulation Guide

1. **Pre-Seeded Demo Profiles:**
   - Click **"Seed Demo Profiles"** in the top navigation.
   - Creates two archetypes:
     - `alice_admin` (Password: `password123`) - Fast touch typist (~82ms Dwell, 95ms Flight).
     - `bob_engineer` (Password: `securepass456`) - Methodical typist (~155ms Dwell, 210ms Flight).
2. **Real-Time Authentication Testing:**
   - Go to **Phase 4: Real-Time Authentication**.
   - Select `alice_admin`.
   - Click **"Simulate Alice"** and click **"Authenticate User"** $\rightarrow$ **ACCESS GRANTED (98% Trust)**.
   - Click **"Simulate Impostor"** and click **"Authenticate User"** $\rightarrow$ **ACCESS DENIED (Severe Anomaly Detected)**.
   - Click **"Simulate Bot / Replay Attack"** $\rightarrow$ **ACCESS DENIED (Unnatural Instantaneous Timing)**.
3. **Continuous Session Guard:**
   - Go to **Phase 4: Continuous Session Guard**.
   - Type or move mouse in the protected work area to experience live session health monitoring.
