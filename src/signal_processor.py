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
    audio:          np.ndarray
    sr:             int
    stft_magnitude: np.ndarray
    stft_phase:     np.ndarray
    frequencies:    np.ndarray
    times:          np.ndarray
    onset_env:      np.ndarray
    beat_frames:    np.ndarray
    beat_times:     np.ndarray
    tempogram:      np.ndarray
    tempo_freqs:    np.ndarray
    bpm_estimated:  float
 
 
# ── Signal processor ──────────────────────────────────────────────────────────
 
class SignalProcessor:
 
    def __init__(self, n_fft: int = 2048, hop_length: int = 512):
        self.n_fft      = n_fft
        self.hop_length = hop_length
 
    def process(self, audio: np.ndarray, sr: int) -> SignalAnalysis:
        # ── 1. STFT ──────────────────────────────────────────────────────────
        stft        = librosa.stft(audio, n_fft=self.n_fft, hop_length=self.hop_length)
        magnitude   = np.abs(stft)
        phase       = np.angle(stft)
        frequencies = librosa.fft_frequencies(sr=sr, n_fft=self.n_fft)
        times       = librosa.frames_to_time(
                          np.arange(magnitude.shape[1]),
                          sr=sr, hop_length=self.hop_length)
 
        # ── 2. Onset strength ─────────────────────────────────────────────────
        onset_env = librosa.onset.onset_strength(
                        y=audio, sr=sr,
                        hop_length=self.hop_length,
                        aggregate=np.median)
 
        # ── 3. BPM estimation ─────────────────────────────────────────────────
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
            audio=audio, sr=sr,
            stft_magnitude=magnitude, stft_phase=phase,
            frequencies=frequencies, times=times,
            onset_env=onset_env, beat_frames=beat_frames, beat_times=beat_times,
            tempogram=tempogram, tempo_freqs=tempo_freqs,
            bpm_estimated=bpm,
        )
 
    # ── BPM correction ────────────────────────────────────────────────────────
 
    @staticmethod
    def _correct_bpm(bpm: float) -> float:
        """
        Fix extreme out-of-bounds BPM estimates.
        
        We gently constrain the BPM to a realistic human threshold (40 - 220 BPM),
        without artificially forcing slow songs into the fast category.
        """
        while bpm < 40:
            bpm *= 2
        while bpm > 220:
            bpm /= 2

        return round(bpm, 1)
 
    def _estimate_bpm(self,
                      onset_env: np.ndarray,
                      sr: int) -> tuple[np.ndarray, np.ndarray, float]:
        """
        3-method BPM estimation with median vote.
        Prints all 3 candidates to terminal so you can debug.
        """
        # ── Method 1: Fourier tempogram ──────────────────────────────────────
        tempogram = librosa.feature.fourier_tempogram(
                        onset_envelope=onset_env, sr=sr,
                        hop_length=self.hop_length, win_length=384)
        tempo_freqs = librosa.fourier_tempo_frequencies(
                          sr=sr, hop_length=self.hop_length, win_length=384)
        tg_power = np.abs(tempogram).mean(axis=1)
        valid_mask = (tempo_freqs >= 60) & (tempo_freqs <= 180)
        tg_valid   = tg_power.copy()
        tg_valid[~valid_mask] = 0.0
        bpm_ft = float(tempo_freqs[np.argmax(tg_valid)]) if valid_mask.any() else 120.0
        bpm_ft = self._correct_bpm(bpm_ft)
 
        # ── Method 2: beat_track ─────────────────────────────────────────────
        bpm_lr_raw, _ = librosa.beat.beat_track(
                            onset_envelope=onset_env, sr=sr,
                            hop_length=self.hop_length, units='time')
        bpm_lr = self._correct_bpm(float(bpm_lr_raw))
 
        # ── Method 3: tempo estimator (librosa >= 0.10 API) ──────────────────
        try:
            bpm_t_raw = librosa.feature.rhythm.tempo(
                            onset_envelope=onset_env, sr=sr,
                            hop_length=self.hop_length)[0]
            bpm_t = self._correct_bpm(float(bpm_t_raw))
        except Exception:
            try:
                bpm_t_raw = librosa.beat.tempo(
                                onset_envelope=onset_env, sr=sr,
                                hop_length=self.hop_length)[0]
                bpm_t = self._correct_bpm(float(bpm_t_raw))
            except Exception:
                bpm_t = bpm_lr
 
        # ── Median vote ───────────────────────────────────────────────────────
        candidates = sorted([bpm_ft, bpm_lr, bpm_t])
        bpm = candidates[1]  # median — robust against one wrong estimate
 
        print(f"  🎵 BPM methods → tempogram:{bpm_ft}  beat_track:{bpm_lr}  tempo:{bpm_t}  → final:{bpm}")
 
        bpm = float(np.clip(bpm, 40.0, 220.0))
        return np.abs(tempogram), tempo_freqs, bpm
 
    # ── Utility ───────────────────────────────────────────────────────────────
 
    @staticmethod
    def load_npy(path: str) -> tuple[np.ndarray, int]:
        audio = np.load(path).astype(np.float32)
        return audio, 22050
 
    @staticmethod
    def load_audio(path: str, sr: int = 22050) -> tuple[np.ndarray, int]:
        audio, actual_sr = librosa.load(path, sr=sr, mono=True)
        return audio, actual_sr
 
    @staticmethod
    def db_spectrogram(magnitude: np.ndarray, ref: float = 1.0) -> np.ndarray:
        return librosa.amplitude_to_db(magnitude, ref=ref)