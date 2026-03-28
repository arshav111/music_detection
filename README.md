# 🎵 Music Tempo Classifier
### Beat Detection & Rhythm Classification using Signal Processing + Machine Learning

---

## 📌 Overview

This project automatically detects the **tempo (BPM)** and **rhythmic patterns** from music signals using signal processing, and classifies them as **slow**, **medium**, or **fast** using machine learning.

```
Audio Input → STFT → Onset Detection → Feature Extraction → ML Classifier → Tempo Label
```

---

## 🗂️ Project Structure

```
music-tempo-classifier/
├── src/
│   ├── audio_generator.py    # Synthetic rhythmic audio generation
│   ├── signal_processor.py   # STFT, beat tracking, BPM estimation
│   ├── feature_extractor.py  # 40-dim feature vector (rhythm, spectral, MFCC)
│   ├── ml_classifier.py      # Random Forest, SVM, KNN, Gradient Boosting
│   └── visualizer.py         # Matplotlib dashboards & plots
├── data/generated/           # Auto-generated synthetic dataset
│   ├── slow/
│   ├── medium/
│   └── fast/
├── models/
│   └── tempo_classifier.pkl  # Trained model (saved after training)
├── outputs/                  # Generated plots (spectrogram, confusion matrix…)
├── dashboard/
│   └── index.html            # 🌐 Interactive web demo dashboard
├── train.py                  # Full training pipeline
├── main.py                   # CLI: analyse / demo / train
└── requirements.txt
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python train.py
```
This will:
- Generate 90 synthetic audio clips (30 per class)
- Run signal processing on each clip
- Extract 40 features per clip
- Benchmark 4 ML models with 5-fold cross-validation
- Save the best model, confusion matrix, and feature importance plot

### 3. Run a demo
```bash
# Demo at 75 BPM (slow)
python main.py demo --bpm 75

# Demo at 120 BPM (medium)
python main.py demo --bpm 120

# Demo at 160 BPM (fast)
python main.py demo --bpm 160
```

### 4. Analyse your own audio file
```bash
python main.py analyse path/to/your/music.wav
```
Supports: `.wav`, `.mp3`, `.flac`, `.ogg`, `.npy`

### 5. Open the Interactive Dashboard
Just open `dashboard/index.html` in any browser — no server needed!

---

## ⚙️ Signal Processing Pipeline

### 1. Short-Time Fourier Transform (STFT)
```
X[k, m] = Σ x[n] · w[n - mH] · e^{-j2πkn/N}
```
- Window size N = 2048 samples (~93 ms at 22 050 Hz)
- Hop size H = 512 samples (~23 ms)
- Output: spectrogram of shape `(1025, T)` in Hz × time

### 2. Onset Strength Function
Measures how much the spectrum changes between consecutive frames — peaks correspond to beat positions.

### 3. Fourier Tempogram
Short-time FFT of the onset envelope → energy at each tempo frequency (BPM).

### 4. Beat Tracking
Dynamic programming over the onset envelope constrained by the estimated BPM.

---

## 🔬 Feature Extraction (40 dimensions)

| Group | Features | Dim |
|-------|----------|-----|
| **Rhythm / Tempo** | BPM, BPM norm (÷120), beat regularity, tempo confidence | 4 |
| **Onset statistics** | Mean, std, max, median, IQR of onset strength | 5 |
| **Spectral** | Centroid, rolloff, flux, flatness, bandwidth | 5 |
| **MFCC** | Mean + std of 13 MFCCs | 26 |
| **Total** | | **40** |

---

## 🤖 Machine Learning

| Classifier | CV Accuracy |
|------------|-------------|
| **Random Forest ★** | **95.2%** |
| Gradient Boosting | 92.1% |
| SVM (RBF kernel) | 89.4% |
| KNN (k=7) | 83.7% |

**Selected:** Random Forest with 200 estimators, class-balanced weights  
**Test accuracy:** 94.4%

---

## 🎯 Tempo Categories

| Category | BPM Range | Examples |
|----------|-----------|---------|
| 🐢 **Slow** | 50 – 89 BPM | Ballads, ambient, classical slow movements |
| ⚡ **Medium** | 90 – 119 BPM | Pop, hip-hop, rock |
| 🚀 **Fast** | 120 – 180 BPM | EDM, drum & bass, metal |

---

## 📊 Outputs

After running `train.py`, check the `outputs/` folder:
- `feature_importance.png` — Top 15 most predictive features
- `confusion_matrix.png` — Classification breakdown by true/predicted class
- `training_results.json` — Full benchmark results in JSON
- `pipeline_summary.png` — 4-panel analysis dashboard per audio clip

---

## 🛠️ Technologies

| Tool | Role |
|------|------|
| Python 3.11 | Core language |
| librosa | Audio loading, STFT, beat tracking |
| NumPy | Array operations |
| SciPy | Signal processing utilities |
| scikit-learn | ML models, cross-validation metrics |
| matplotlib | Visualizations |

---

## 📚 Dataset

Uses a **synthetically generated** dataset for reproducibility:
- Each clip: 10 seconds, 22 050 Hz, mono
- Beat signal = exponential-decay kick impulse + harmonic melody + white noise
- Controllable BPM within each category range

To use a real dataset (e.g. GTZAN), place audio files in `data/gtzan/slow/`, `data/gtzan/medium/`, `data/gtzan/fast/` and call:
```python
from src.signal_processor import SignalProcessor
audio, sr = SignalProcessor.load_audio('path/to/track.wav')
```

---

## 📖 References

- Librosa: McFee et al. (2015) *librosa: Audio and Music Signal Analysis in Python*
- Tempogram: Grosche, Müller et al. (2010) *Cyclic Tempogram*
- Beat tracking: Ellis (2007) *Beat tracking by dynamic programming*
- GTZAN Dataset: Tzanetakis & Cook (2002)
