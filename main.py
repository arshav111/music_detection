"""
main.py
=======
Command-line interface for the Music Tempo Classifier.

Usage
-----
    # Analyse an audio file
    python main.py analyse path/to/audio.wav

    # Analyse a .npy synthetic clip
    python main.py analyse path/to/clip.npy

    # Run demo with a freshly generated clip
    python main.py demo --bpm 130

    # Retrain the model
    python main.py train
"""

import os, sys, argparse
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np

from src.audio_generator  import generate_beat_signal, SAMPLE_RATE
from src.signal_processor import SignalProcessor
from src.feature_extractor import FeatureExtractor
from src.ml_classifier    import TempoClassifier, MODEL_PATH
from src.visualizer       import plot_pipeline_summary


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_audio(path: str) -> tuple[np.ndarray, int]:
    processor = SignalProcessor()
    if path.endswith('.npy'):
        return processor.load_npy(path)
    return processor.load_audio(path)


def _run_pipeline(audio: np.ndarray, sr: int,
                   clf: TempoClassifier) -> tuple[str, dict, object]:
    processor = SignalProcessor()
    extractor = FeatureExtractor()

    print("  ⚙️  Running signal processing …")
    analysis = processor.process(audio, sr)
    print(f"  🎵  Estimated BPM  : {analysis.bpm_estimated:.1f}")
    print(f"  🥁  Beats detected : {len(analysis.beat_times)}")

    print("  🔬  Extracting features …")
    fv    = extractor.extract(analysis)
    X     = fv.to_array().reshape(1, -1)

    print("  🤖  Classifying …")
    label, probs = clf.predict_single(X.flatten())

    print(f"\n  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print(f"  🎯  Predicted class : {label.upper()}")
    for cls in ['slow', 'medium', 'fast']:
        bar = '█' * int(probs.get(cls, 0) * 20)
        print(f"       {cls:6s}  {bar:<20s} {probs.get(cls, 0):.1%}")
    print(f"  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")

    return label, probs, analysis


# ── Commands ──────────────────────────────────────────────────────────────────

def cmd_analyse(args):
    print(f"\n🎵  Analysing: {args.path}\n")
    audio, sr = _load_audio(args.path)

    clf = TempoClassifier()
    if not os.path.exists(MODEL_PATH):
        print("⚠️  No trained model found. Run 'python main.py train' first.")
        sys.exit(1)
    clf.load(MODEL_PATH)

    label, probs, analysis = _run_pipeline(audio, sr, clf)

    # Generate visualisation
    out_path = args.output or os.path.join('outputs',
                    os.path.splitext(os.path.basename(args.path))[0] + '_analysis.png')
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    plot_pipeline_summary(analysis, label, probs, save_path=out_path)
    print(f"  📊  Saved dashboard → {out_path}")


def cmd_demo(args):
    bpm = args.bpm
    print(f"\n🎵  Demo  |  Generating synthetic beat at {bpm:.0f} BPM …\n")

    audio = generate_beat_signal(bpm, sr=SAMPLE_RATE, duration=10.0)

    clf = TempoClassifier()
    if os.path.exists(MODEL_PATH):
        clf.load(MODEL_PATH)
    else:
        # No model saved yet → train quickly on a small demo dataset
        print("  ⚠️  No saved model found. Running quick demo training …")
        _quick_train(clf)

    label, probs, analysis = _run_pipeline(audio, SAMPLE_RATE, clf)

    out_path = os.path.join('outputs', f'demo_bpm{bpm:.0f}.png')
    os.makedirs('outputs', exist_ok=True)
    plot_pipeline_summary(analysis, label, probs, save_path=out_path)
    print(f"  📊  Dashboard saved → {out_path}")


def cmd_train(_args):
    """Delegate to train.py's main()."""
    import train as train_module
    train_module.main()


def _quick_train(clf: TempoClassifier):
    """Minimal training for demo mode when no model is saved."""
    from src.audio_generator  import generate_dataset, OUTPUT_DIR
    from src.feature_extractor import extract_features_batch
    from src.signal_processor import SignalProcessor

    metadata = generate_dataset(OUTPUT_DIR, samples_per_class=15)
    processor = SignalProcessor()
    analyses, labels = [], []
    for item in metadata:
        audio    = np.load(item['path']).astype(np.float32)
        analysis = processor.process(audio, SAMPLE_RATE)
        analyses.append(analysis)
        labels.append(item['label'])
    X, _ = extract_features_batch(analyses)
    clf.train(X, labels, cv_folds=3)
    clf.save(MODEL_PATH)


# ── Entry point ───────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
            prog='music-tempo-classifier',
            description='Detect and classify music tempo using STFT + ML')

    sub = p.add_subparsers(dest='command', required=True)

    # analyse
    p_analyse = sub.add_parser('analyse', help='Analyse an audio file')
    p_analyse.add_argument('path',   help='Path to .wav / .mp3 / .npy file')
    p_analyse.add_argument('--output', '-o', default=None,
                           help='Path to save the output dashboard image')
    p_analyse.set_defaults(func=cmd_analyse)

    # demo
    p_demo = sub.add_parser('demo', help='Run demo with a synthetic beat')
    p_demo.add_argument('--bpm', type=float, default=120.0,
                        help='BPM of the demo beat (default 120)')
    p_demo.set_defaults(func=cmd_demo)

    # train
    p_train = sub.add_parser('train', help='Train the classifier')
    p_train.set_defaults(func=cmd_train)

    return p


if __name__ == '__main__':
    parser = build_parser()
    args   = parser.parse_args()
    args.func(args)
