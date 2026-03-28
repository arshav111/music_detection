"""
signal_processor.py
===================
Core signal-processing pipeline for beat / tempo detection.

Pipeline
--------
  Audio signal (time-domain)
      ↓  Short-Time Fourier Transform  (STFT)
  Spectrogram  (frequency × time)
      ↓  Onset strength function
  Onset envelope
      ↓  Autocorrelation / tempogram
  BPM estimate
      ↓  Beat frame positions
  Beat timestamps (seconds)
"""

import numpy as np
import librosa
import scipy.signal as signal
from dataclasses import dataclass, field


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class SignalAnalysis:
    """Container for all signal-processing outputs for one audio clip."""
    # Raw audio
    audio:          np.ndarray    # (n_samples,) float32
    sr:             int           # sample rate

    # Time-frequency representation
    stft_magnitude: np.ndarray    # |STFT|  (n_fft/2+1, n_frames)
    stft_phase:     np.ndarray    # angle(STFT)
    frequencies:    np.ndarray    # Hz axis  (n_fft/2+1,)
    times:          np.ndarray    # seconds  (n_frames,)

    # Onset / beat
    onset_env:      np.ndarray    # onset strength envelope  (n_frames,)
    beat_frames:    np.ndarray    # frame indices of detected beats
    beat_times:     np.ndarray    # beat timestamps in seconds

    # Tempogram
    tempogram:      np.ndarray    # (n_bins, n_frames)
    tempo_freqs:    np.ndarray    # BPM axis for tempogram

    # BPM
    bpm_estimated:  float         # primary BPM estimate


# ── Signal processor ──────────────────────────────────────────────────────────

class SignalProcessor:
    """
    Performs STFT-based beat tracking and BPM estimation on a mono audio signal.

    Parameters
    ----------
    n_fft    : FFT window size (samples). Default 2048 → ~93 ms @ 22 050 Hz.
    hop_length: STFT hop size (samples). Default 512  → ~23 ms @ 22 050 Hz.
    """

    def __init__(self, n_fft: int = 2048, hop_length: int = 512):
        self.n_fft      = n_fft
        self.hop_length = hop_length

    # ── Public API ────────────────────────────────────────────────────────────

    def process(self, audio: np.ndarray, sr: int) -> SignalAnalysis:
        """
        Full signal-processing pipeline for a single audio clip.

        Parameters
        ----------
        audio : Mono audio signal, float32, values in [-1, 1].
        sr    : Sample rate in Hz.

        Returns
        -------
        SignalAnalysis dataclass with all extracted quantities.
        """
        # ── 1. STFT ──────────────────────────────────────────────────────────
        stft        = librosa.stft(audio,
                                   n_fft=self.n_fft,
                                   hop_length=self.hop_length)
        magnitude   = np.abs(stft)
        phase       = np.angle(stft)
        frequencies = librosa.fft_frequencies(sr=sr, n_fft=self.n_fft)
        times       = librosa.frames_to_time(
                          np.arange(magnitude.shape[1]),
                          sr=sr, hop_length=self.hop_length)

        # ── 2. Onset strength ─────────────────────────────────────────────────
        # The onset strength function measures how much the spectrum changes
        # frame-to-frame — peaks correspond to note onsets / beats.
        onset_env = librosa.onset.onset_strength(
                        y=audio, sr=sr,
                        hop_length=self.hop_length,
                        aggregate=np.median)

        # ── 3. BPM estimation via autocorrelation tempogram ──────────────────
        tempogram, tempo_freqs, bpm = self._estimate_bpm(onset_env, sr)

        # ── 4. Beat tracking ─────────────────────────────────────────────────
        _, beat_frames = librosa.beat.beat_track(
                              onset_envelope=onset_env,
                              sr=sr,
                              hop_length=self.hop_length,
                              bpm=bpm,
                              units='frames')
        beat_times = librosa.frames_to_time(
                          beat_frames, sr=sr, hop_length=self.hop_length)

        return SignalAnalysis(
            audio          = audio,
            sr             = sr,
            stft_magnitude = magnitude,
            stft_phase     = phase,
            frequencies    = frequencies,
            times          = times,
            onset_env      = onset_env,
            beat_frames    = beat_frames,
            beat_times     = beat_times,
            tempogram      = tempogram,
            tempo_freqs    = tempo_freqs,
            bpm_estimated  = bpm,
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    def _estimate_bpm(self,
                      onset_env: np.ndarray,
                      sr: int) -> tuple[np.ndarray, np.ndarray, float]:
        """
        Estimate BPM using a Fourier-based tempogram and autocorrelation.

        1. Compute Fourier tempogram  →  energy at each tempo frequency
        2. Pick the BPM with maximum energy (in 40–220 BPM range)
        3. Cross-validate with librosa's dynamic-programming BPM estimator

        Returns (tempogram, tempo_freqs, bpm).
        """
        # Fourier tempogram: columns are short-time FFTs of the onset envelope
        tempogram = librosa.feature.fourier_tempogram(
                        onset_envelope=onset_env,
                        sr=sr,
                        hop_length=self.hop_length,
                        win_length=384)

        tempo_freqs = librosa.fourier_tempo_frequencies(
                          sr=sr,
                          hop_length=self.hop_length,
                          win_length=384)

        # Mean tempogram power across all frames
        tg_power = np.abs(tempogram).mean(axis=1)

        # Restrict to musically relevant range: 40–220 BPM
        valid_mask  = (tempo_freqs >= 40) & (tempo_freqs <= 220)
        tg_valid    = tg_power.copy()
        tg_valid[~valid_mask] = 0.0

        bpm_ft = tempo_freqs[np.argmax(tg_valid)] if valid_mask.any() else 120.0

        # Cross-check with librosa's native estimator
        bpm_lr, _ = librosa.beat.beat_track(
                        onset_envelope=onset_env,
                        sr=sr,
                        hop_length=self.hop_length,
                        units='time')
        bpm_lr = float(bpm_lr)

        # Choose the estimate closest to 120 (most common tempo anchor)
        if abs(bpm_ft - 120) < abs(bpm_lr - 120):
            bpm = bpm_ft
        else:
            bpm = bpm_lr

        # Sanity clamp
        bpm = float(np.clip(bpm, 30.0, 300.0))

        return np.abs(tempogram), tempo_freqs, bpm

    # ── Utility ───────────────────────────────────────────────────────────────

    @staticmethod
    def load_npy(path: str) -> tuple[np.ndarray, int]:
        """Load a .npy audio clip saved by AudioGenerator."""
        audio = np.load(path).astype(np.float32)
        return audio, 22050   # sample rate fixed by generator

    @staticmethod
    def load_audio(path: str, sr: int = 22050) -> tuple[np.ndarray, int]:
        """Load any audio file supported by librosa (wav, mp3, flac…)."""
        audio, actual_sr = librosa.load(path, sr=sr, mono=True)
        return audio, actual_sr

    @staticmethod
    def db_spectrogram(magnitude: np.ndarray, ref: float = 1.0) -> np.ndarray:
        """Convert linear magnitude to dB scale (for display)."""
        return librosa.amplitude_to_db(magnitude, ref=ref)
