"""
feature_extractor.py
====================
Converts a SignalAnalysis object into a flat, normalised feature vector
suitable for scikit-learn classifiers.

Feature groups
--------------
1. Rhythm / Tempo
   - Estimated BPM
   - BPM ratio (estimated / 120 — normalised anchor)
   - Beat regularity (std-dev of inter-beat intervals)
   - Tempo confidence (peak tempogram power)

2. Onset statistics
   - Mean, std, max, median, IQR of the onset strength envelope

3. Spectral features  (computed from the STFT magnitude)
   - Spectral centroid    — "centre of mass" of frequency content
   - Spectral rolloff     — frequency below which 85% of energy lies
   - Spectral flux        — mean frame-to-frame change in spectrum
   - Spectral flatness    — tonal vs. noisy content
   - Spectral bandwidth   — spread around centroid

4. MFCC statistics
   - Mean and std of the first 13 Mel-Frequency Cepstral Coefficients

Total feature dimensionality: 4 + 5 + 5 + 26 = 40 features
"""

import numpy as np
import librosa
from dataclasses import dataclass

from .signal_processor import SignalAnalysis   # relative import within package


# ── Feature container ─────────────────────────────────────────────────────────

@dataclass
class FeatureVector:
    """Named feature container; call .to_array() to get a flat numpy vector."""
    # Rhythm / Tempo
    bpm_estimated:       float
    bpm_normalised:      float
    beat_regularity:     float
    tempo_confidence:    float

    # Onset statistics
    onset_mean:  float
    onset_std:   float
    onset_max:   float
    onset_median: float
    onset_iqr:   float

    # Spectral features
    spectral_centroid:   float
    spectral_rolloff:    float
    spectral_flux:       float
    spectral_flatness:   float
    spectral_bandwidth:  float

    # MFCC statistics  (13 coefficients × mean + std = 26 values)
    mfcc_means: np.ndarray   # shape (13,)
    mfcc_stds:  np.ndarray   # shape (13,)

    def to_array(self) -> np.ndarray:
        """Flatten all features into a single 1-D float64 array."""
        scalar_features = [
            self.bpm_estimated,
            self.bpm_normalised,
            self.beat_regularity,
            self.tempo_confidence,
            self.onset_mean,
            self.onset_std,
            self.onset_max,
            self.onset_median,
            self.onset_iqr,
            self.spectral_centroid,
            self.spectral_rolloff,
            self.spectral_flux,
            self.spectral_flatness,
            self.spectral_bandwidth,
        ]
        return np.concatenate([
            np.array(scalar_features, dtype=np.float64),
            self.mfcc_means.astype(np.float64),
            self.mfcc_stds.astype(np.float64),
        ])

    @property
    def feature_names(self) -> list[str]:
        """Human-readable names matching the order in to_array()."""
        names = [
            'bpm_estimated', 'bpm_normalised', 'beat_regularity',
            'tempo_confidence',
            'onset_mean', 'onset_std', 'onset_max', 'onset_median',
            'onset_iqr',
            'spectral_centroid', 'spectral_rolloff', 'spectral_flux',
            'spectral_flatness', 'spectral_bandwidth',
        ]
        names += [f'mfcc_mean_{i+1:02d}' for i in range(13)]
        names += [f'mfcc_std_{i+1:02d}'  for i in range(13)]
        return names


# ── Feature extractor ─────────────────────────────────────────────────────────

class FeatureExtractor:
    """
    Extracts a fixed-length feature vector from a SignalAnalysis object.

    Usage
    -----
    >>> extractor = FeatureExtractor()
    >>> fv        = extractor.extract(analysis)
    >>> X_row     = fv.to_array()          # (40,) float64
    """

    # ── Public API ─────────────────────────────────────────────────────────

    def extract(self, analysis: SignalAnalysis) -> FeatureVector:
        """
        Compute all feature groups and return a FeatureVector.

        Parameters
        ----------
        analysis : SignalAnalysis from SignalProcessor.process()
        """
        rhythm   = self._rhythm_features(analysis)
        onset    = self._onset_features(analysis)
        spectral = self._spectral_features(analysis)
        mfcc     = self._mfcc_features(analysis)

        return FeatureVector(
            bpm_estimated       = rhythm['bpm'],
            bpm_normalised      = rhythm['bpm_norm'],
            beat_regularity     = rhythm['regularity'],
            tempo_confidence    = rhythm['confidence'],

            onset_mean          = onset['mean'],
            onset_std           = onset['std'],
            onset_max           = onset['max'],
            onset_median        = onset['median'],
            onset_iqr           = onset['iqr'],

            spectral_centroid   = spectral['centroid'],
            spectral_rolloff    = spectral['rolloff'],
            spectral_flux       = spectral['flux'],
            spectral_flatness   = spectral['flatness'],
            spectral_bandwidth  = spectral['bandwidth'],

            mfcc_means          = mfcc['means'],
            mfcc_stds           = mfcc['stds'],
        )

    # ── Private helpers ────────────────────────────────────────────────────

    @staticmethod
    def _rhythm_features(a: SignalAnalysis) -> dict:
        bpm = float(a.bpm_estimated)

        # Inter-beat interval regularity: lower std → more regular beat
        if len(a.beat_times) > 2:
            ibis        = np.diff(a.beat_times)
            regularity  = float(np.std(ibis))
        else:
            regularity  = 0.0

        # Tempogram confidence: max power in the dominant tempo band
        tg_power    = a.tempogram.mean(axis=1)
        confidence  = float(tg_power.max()) if tg_power.size else 0.0

        return {
            'bpm':        bpm,
            'bpm_norm':   bpm / 120.0,
            'regularity': regularity,
            'confidence': confidence,
        }

    @staticmethod
    def _onset_features(a: SignalAnalysis) -> dict:
        env = a.onset_env
        q75, q25 = np.percentile(env, [75, 25])
        return {
            'mean':   float(env.mean()),
            'std':    float(env.std()),
            'max':    float(env.max()),
            'median': float(np.median(env)),
            'iqr':    float(q75 - q25),
        }

    @staticmethod
    def _spectral_features(a: SignalAnalysis) -> dict:
        mag = a.stft_magnitude
        sr  = a.sr
        hop = 512   # must match the processor's hop_length

        # -- Spectral centroid (mean over time)
        centroid = librosa.feature.spectral_centroid(
                       S=mag, sr=sr).mean()

        # -- Spectral rolloff (mean over time)
        rolloff  = librosa.feature.spectral_rolloff(
                       S=mag, sr=sr, roll_percent=0.85).mean()

        # -- Spectral flux: mean L2 norm of consecutive frame differences
        diff     = np.diff(mag, axis=1)
        flux     = float(np.mean(np.linalg.norm(diff, axis=0)))

        # -- Spectral flatness (mean over time)
        flatness = librosa.feature.spectral_flatness(S=mag).mean()

        # -- Spectral bandwidth (mean over time)
        bandwidth = librosa.feature.spectral_bandwidth(
                        S=mag, sr=sr).mean()

        return {
            'centroid':  float(centroid),
            'rolloff':   float(rolloff),
            'flux':      flux,
            'flatness':  float(flatness),
            'bandwidth': float(bandwidth),
        }

    @staticmethod
    def _mfcc_features(a: SignalAnalysis) -> dict:
        mfccs = librosa.feature.mfcc(
                    y=a.audio, sr=a.sr, n_mfcc=13, hop_length=512)
        return {
            'means': mfccs.mean(axis=1),   # (13,)
            'stds':  mfccs.std(axis=1),    # (13,)
        }


# ── Convenience batch function ────────────────────────────────────────────────

def extract_features_batch(analyses: list,
                            extractor: FeatureExtractor | None = None
                            ) -> tuple[np.ndarray, list[str]]:
    """
    Extract features from a list of SignalAnalysis objects.

    Returns
    -------
    X     : np.ndarray, shape (n_samples, n_features)
    names : list of feature name strings
    """
    if extractor is None:
        extractor = FeatureExtractor()

    rows  = []
    names = None
    for analysis in analyses:
        fv = extractor.extract(analysis)
        rows.append(fv.to_array())
        if names is None:
            names = fv.feature_names

    return np.array(rows, dtype=np.float64), names or []
