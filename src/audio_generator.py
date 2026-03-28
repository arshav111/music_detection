"""
audio_generator.py
==================
Generates synthetic rhythmic audio signals for training and testing.

Each signal is a mix of:
  - A kick drum impulse (beat pulse) at the desired BPM
  - A harmonic tone (background melody)
  - Gaussian noise (background ambience)

This lets us test the full pipeline without needing a real dataset.
"""

import numpy as np
import os

# ── Constants ────────────────────────────────────────────────────────────────
SAMPLE_RATE   = 22050   # Hz  (standard librosa default)
DURATION      = 10.0    # seconds per clip
OUTPUT_DIR    = os.path.join(os.path.dirname(__file__), '..', 'data', 'generated')

# Tempo category BPM ranges (inclusive)
TEMPO_RANGES = {
    'slow':   (50,  89),
    'medium': (90, 119),
    'fast':  (120, 180),
}

SAMPLES_PER_CATEGORY = 30   # synthetic clips to generate per category


# ── Synthesis helpers ─────────────────────────────────────────────────────────

def _kick_envelope(length: int, decay: float = 0.05) -> np.ndarray:
    """Short exponential decay envelope mimicking a kick/snare transient."""
    t = np.linspace(0, 1, length)
    return np.exp(-t / decay)


def generate_beat_signal(bpm: float,
                          sr: int = SAMPLE_RATE,
                          duration: float = DURATION,
                          noise_level: float = 0.05) -> np.ndarray:
    """
    Synthesise a rhythmic audio signal at *bpm*.

    Parameters
    ----------
    bpm         : Beats per minute of the generated signal.
    sr          : Sample rate (Hz).
    duration    : Length of the clip in seconds.
    noise_level : Amplitude of background Gaussian noise.

    Returns
    -------
    signal : np.ndarray, shape (sr*duration,), float32, range ≈ [-1, 1]
    """
    n_samples      = int(sr * duration)
    signal         = np.zeros(n_samples, dtype=np.float64)
    beat_period_s  = 60.0 / bpm                   # seconds between beats
    beat_period_sa = int(sr * beat_period_s)       # samples between beats

    # Kick impulse length ~ 5 % of beat period (max 2 048 samples)
    kick_len = min(int(beat_period_sa * 0.05) + 1, 2048)
    env      = _kick_envelope(kick_len)

    # Place beats
    beat_idx = 0
    while beat_idx < n_samples:
        end = min(beat_idx + kick_len, n_samples)
        signal[beat_idx:end] += env[:end - beat_idx]
        beat_idx += beat_period_sa

    # Background melody: two harmonics at musically relevant frequencies
    t        = np.linspace(0, duration, n_samples)
    base_hz  = 110.0 * (bpm / 120.0)           # pitch shifts with tempo
    melody   = 0.15 * np.sin(2 * np.pi * base_hz       * t)
    melody  += 0.10 * np.sin(2 * np.pi * base_hz * 2.0 * t)

    # Combine + noise
    signal   = signal + melody
    signal  += noise_level * np.random.randn(n_samples)

    # Normalise to [-1, 1]
    peak = np.max(np.abs(signal))
    if peak > 0:
        signal /= peak

    return signal.astype(np.float32)


# ── Dataset generation ────────────────────────────────────────────────────────

def generate_dataset(output_dir: str = OUTPUT_DIR,
                     samples_per_class: int = SAMPLES_PER_CATEGORY,
                     sr: int = SAMPLE_RATE,
                     duration: float = DURATION,
                     seed: int = 42) -> list[dict]:
    """
    Generate a balanced synthetic dataset of rhythmic audio clips.

    Each clip is saved as a raw numpy .npy file (float32, mono).

    Returns
    -------
    metadata : list of dicts with keys: path, label, bpm
    """
    np.random.seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    metadata = []

    for label, (bpm_lo, bpm_hi) in TEMPO_RANGES.items():
        label_dir = os.path.join(output_dir, label)
        os.makedirs(label_dir, exist_ok=True)

        bpms = np.random.uniform(bpm_lo, bpm_hi, size=samples_per_class)

        for i, bpm in enumerate(bpms):
            signal = generate_beat_signal(bpm, sr=sr, duration=duration)
            filename = f"{label}_{i:03d}_bpm{bpm:.1f}.npy"
            filepath = os.path.join(label_dir, filename)
            np.save(filepath, signal)

            metadata.append({'path': filepath, 'label': label, 'bpm': round(bpm, 1)})
            print(f"  [GEN] {label:6s} | {bpm:6.1f} BPM → {filename}")

    print(f"\n✅  Generated {len(metadata)} clips across "
          f"{len(TEMPO_RANGES)} categories in '{output_dir}'")
    return metadata


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    generate_dataset()
