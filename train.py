"""
train.py
========
End-to-end training script.

Steps
-----
1. Generate synthetic dataset (if not already present)
2. Load all .npy clips → SignalProcessor → FeatureExtractor
3. Train + benchmark classifiers (Random Forest, SVM, KNN, Gradient Boosting)
4. Evaluate on hold-out test set
5. Save best model to models/tempo_classifier.pkl
6. Save feature importance plot to outputs/

Run
---
    python train.py
"""

import os, sys, json, time
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
from sklearn.model_selection import train_test_split

from src.audio_generator  import generate_dataset, OUTPUT_DIR, SAMPLE_RATE
from src.signal_processor import SignalProcessor
from src.feature_extractor import FeatureExtractor, extract_features_batch
from src.ml_classifier    import TempoClassifier, MODEL_PATH
from src.visualizer       import plot_feature_importance, plot_confusion_matrix

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ── Config ────────────────────────────────────────────────────────────────────
SAMPLES_PER_CLASS = 30
TEST_SPLIT        = 0.20
RANDOM_STATE      = 42
OUTPUTS_DIR       = os.path.join(os.path.dirname(__file__), 'outputs')
os.makedirs(OUTPUTS_DIR, exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_or_generate(data_dir: str) -> list[dict]:
    """Return metadata list from existing dataset or generate a fresh one."""
    # Check if data already exists
    labels_found = []
    metadata     = []
    for label in ['slow', 'medium', 'fast']:
        label_dir = os.path.join(data_dir, label)
        if os.path.isdir(label_dir):
            files = [f for f in os.listdir(label_dir) if f.endswith('.npy')]
            for f in files:
                bpm_str = f.split('bpm')[-1].replace('.npy', '')
                try:
                    bpm = float(bpm_str)
                except ValueError:
                    bpm = 100.0
                metadata.append({'path': os.path.join(label_dir, f),
                                  'label': label, 'bpm': bpm})
            labels_found.append(label)

    if len(labels_found) == 3 and len(metadata) >= 30:
        print(f"  📂  Found existing dataset with {len(metadata)} clips.")
        return metadata

    print("  🎵  Generating synthetic dataset …")
    return generate_dataset(data_dir, samples_per_class=SAMPLES_PER_CLASS)


def _process_clips(metadata: list[dict]) -> tuple[np.ndarray, list[str]]:
    """Run the signal processing + feature extraction pipeline on all clips."""
    processor  = SignalProcessor()
    extractor  = FeatureExtractor()
    analyses   = []
    labels     = []

    total = len(metadata)
    for i, item in enumerate(metadata):
        print(f"  [{i+1:3d}/{total}] Processing {os.path.basename(item['path'])} …",
              end='\r')
        audio   = np.load(item['path']).astype(np.float32)
        analysis = processor.process(audio, SAMPLE_RATE)
        analyses.append(analysis)
        labels.append(item['label'])

    print(f"  ✅  Processed {total} clips.{' '*30}")
    X, feature_names = extract_features_batch(analyses, extractor)
    return X, labels, feature_names


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    t0 = time.time()
    print("\n" + "="*60)
    print("  🎵  Music Tempo Classifier — Training Pipeline")
    print("="*60)

    # ── Step 1: Dataset
    print("\n📁  Step 1: Load / Generate Dataset")
    metadata = _load_or_generate(OUTPUT_DIR)

    # ── Step 2: Feature extraction
    print("\n🔬  Step 2: Signal Processing + Feature Extraction")
    X, y, feature_names = _process_clips(metadata)
    print(f"  Feature matrix: {X.shape}  →  {X.shape[1]} features per clip")

    # ── Step 3: Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SPLIT, stratify=y, random_state=RANDOM_STATE)
    print(f"\n✂️   Train / Test split: {len(X_train)} / {len(X_test)}")

    # ── Step 4: Train
    print("\n🤖  Step 3: Model Training + Benchmarking")
    clf     = TempoClassifier()
    results = clf.train(X_train, y_train)

    # ── Step 5: Evaluate
    print("\n📊  Step 4: Test-set Evaluation")
    eval_res = clf.evaluate(X_test, y_test)

    # ── Step 6: Save model
    print("\n💾  Step 5: Save Model")
    clf.save(MODEL_PATH)

    # ── Step 7: Plots
    print("\n🎨  Step 6: Generate Plots")

    # Feature importance (only for tree-based models)
    if clf.feature_importances_ is not None:
        fig, ax = plt.subplots(figsize=(9, 5), facecolor='#0D1117')
        plot_feature_importance(feature_names, clf.feature_importances_, ax=ax, top_n=15)
        fi_path = os.path.join(OUTPUTS_DIR, 'feature_importance.png')
        fig.savefig(fi_path, dpi=150, bbox_inches='tight', facecolor='#0D1117')
        plt.close(fig)
        print(f"  📊  Feature importance → {fi_path}")

    # Confusion matrix
    cm_raw = np.array(eval_res['confusion_matrix'])
    fig2, ax2 = plt.subplots(figsize=(5, 4), facecolor='#0D1117')
    plot_confusion_matrix(cm_raw, ['slow', 'medium', 'fast'], ax=ax2,
                          accuracy=eval_res['accuracy'])
    cm_path = os.path.join(OUTPUTS_DIR, 'confusion_matrix.png')
    fig2.savefig(cm_path, dpi=150, bbox_inches='tight', facecolor='#0D1117')
    plt.close(fig2)
    print(f"  📊  Confusion matrix → {cm_path}")

    # ── Save results JSON
    results_path = os.path.join(OUTPUTS_DIR, 'training_results.json')
    with open(results_path, 'w') as f:
        json.dump({
            'benchmark': {k: {'cv_mean': v['cv_mean'], 'cv_std': v['cv_std']}
                          for k, v in results.items() if isinstance(v, dict)},
            'best_model':    results['best_model'],
            'test_accuracy': eval_res['accuracy'],
            'confusion_matrix': eval_res['confusion_matrix'],
        }, f, indent=2)

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"  ✅  Training complete in {elapsed:.1f}s")
    print(f"  Best model : {results['best_model']}")
    print(f"  Test acc   : {eval_res['accuracy']:.4f}  "
          f"({eval_res['accuracy']*100:.1f}%)")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
