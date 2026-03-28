"""
visualizer.py
=============
Publication-quality matplotlib plots for the tempo-classification pipeline.

Plots
-----
1. plot_waveform          – time-domain audio signal with beat markers
2. plot_spectrogram       – log-amplitude STFT spectrogram + beat lines
3. plot_onset_envelope    – onset strength with beat markers
4. plot_tempogram         – Fourier tempogram (BPM vs time)
5. plot_feature_importance– bar chart of RF feature importances
6. plot_confusion_matrix  – annotated confusion matrix heatmap
7. plot_pipeline_summary  – 2×2 summary dashboard for a single clip
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')          # non-interactive backend (safe on all OS)
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import librosa
import librosa.display

from .signal_processor import SignalAnalysis


# ── Style config ──────────────────────────────────────────────────────────────

CMAP_SPEC   = 'magma'
CMAP_TEMPO  = 'viridis'
ACCENT      = '#00C8FF'
BEAT_COLOR  = '#FF6B6B'
BG_COLOR    = '#0D1117'
FG_COLOR    = '#E6EDF3'
GRID_COLOR  = '#21262D'

def _apply_dark_theme():
    plt.rcParams.update({
        'figure.facecolor':  BG_COLOR,
        'axes.facecolor':    BG_COLOR,
        'axes.edgecolor':    GRID_COLOR,
        'axes.labelcolor':   FG_COLOR,
        'axes.titlecolor':   FG_COLOR,
        'xtick.color':       FG_COLOR,
        'ytick.color':       FG_COLOR,
        'text.color':        FG_COLOR,
        'grid.color':        GRID_COLOR,
        'grid.alpha':        0.5,
        'font.family':       'DejaVu Sans',
        'font.size':         10,
    })


# ── Individual plots ──────────────────────────────────────────────────────────

def plot_waveform(analysis: SignalAnalysis, ax=None, show_beats: bool = True):
    """Time-domain waveform with optional beat markers."""
    _apply_dark_theme()
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 2.5))

    t = np.linspace(0, len(analysis.audio) / analysis.sr, len(analysis.audio))
    ax.plot(t, analysis.audio, color=ACCENT, lw=0.6, alpha=0.85)

    if show_beats:
        for bt in analysis.beat_times:
            ax.axvline(bt, color=BEAT_COLOR, lw=0.8, alpha=0.6, linestyle='--')

    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Amplitude')
    ax.set_title(f'Waveform  |  BPM ≈ {analysis.bpm_estimated:.1f}')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, t[-1])
    return ax


def plot_spectrogram(analysis: SignalAnalysis, ax=None, show_beats: bool = True):
    """Log-amplitude STFT spectrogram."""
    _apply_dark_theme()
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4))

    db_spec = librosa.amplitude_to_db(analysis.stft_magnitude, ref=np.max)
    img = librosa.display.specshow(
        db_spec, sr=analysis.sr, hop_length=512,
        x_axis='time', y_axis='hz',
        ax=ax, cmap=CMAP_SPEC)

    if show_beats:
        for bt in analysis.beat_times:
            ax.axvline(bt, color=BEAT_COLOR, lw=0.8, alpha=0.55, linestyle='--')

    ax.set_title('STFT Spectrogram (log amplitude)  |  Beat positions shown')
    ax.set_ylim(0, analysis.sr / 2)
    plt.colorbar(img, ax=ax, format='%+2.0f dB', pad=0.01)
    return ax


def plot_onset_envelope(analysis: SignalAnalysis, ax=None):
    """Onset strength envelope with beat impulses."""
    _apply_dark_theme()
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 2.5))

    hop = 512
    env_t = librosa.frames_to_time(
                np.arange(len(analysis.onset_env)),
                sr=analysis.sr, hop_length=hop)

    ax.fill_between(env_t, analysis.onset_env, color=ACCENT, alpha=0.4)
    ax.plot(env_t, analysis.onset_env, color=ACCENT, lw=0.9)

    for bt in analysis.beat_times:
        ax.axvline(bt, color=BEAT_COLOR, lw=1.0, alpha=0.7, linestyle=':')

    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Onset Strength')
    ax.set_title('Onset Strength Envelope  |  Beats marked in red')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(env_t[0], env_t[-1])
    return ax


def plot_tempogram(analysis: SignalAnalysis, ax=None):
    """Fourier tempogram (BPM vs time heatmap)."""
    _apply_dark_theme()
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 4))

    # Restrict display to 20-220 BPM
    mask = (analysis.tempo_freqs >= 20) & (analysis.tempo_freqs <= 220)
    tg_sub  = analysis.tempogram[mask, :]
    tf_sub  = analysis.tempo_freqs[mask]

    hop = 512
    frame_times = librosa.frames_to_time(
                      np.arange(tg_sub.shape[1]),
                      sr=analysis.sr, hop_length=hop)

    im = ax.imshow(
        tg_sub, aspect='auto', origin='lower', cmap=CMAP_TEMPO,
        extent=[frame_times[0], frame_times[-1],
                tf_sub[0],      tf_sub[-1]])

    ax.axhline(analysis.bpm_estimated, color=BEAT_COLOR, lw=1.5,
               linestyle='--', label=f'Est. BPM = {analysis.bpm_estimated:.1f}')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Tempo (BPM)')
    ax.set_title('Fourier Tempogram  |  Dominant BPM over time')
    ax.legend(loc='upper right', fontsize=9)
    plt.colorbar(im, ax=ax, pad=0.01)
    return ax


def plot_feature_importance(feature_names: list[str],
                             importances: np.ndarray,
                             ax=None,
                             top_n: int = 15):
    """Horizontal bar chart of top-N feature importances."""
    _apply_dark_theme()
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    idx     = np.argsort(importances)[-top_n:]
    names   = [feature_names[i] for i in idx]
    vals    = importances[idx]
    colors  = plt.cm.get_cmap('cool')(np.linspace(0.3, 1.0, len(vals)))

    bars = ax.barh(names, vals, color=colors, edgecolor='none')
    ax.set_xlabel('Importance')
    ax.set_title(f'Top-{top_n} Feature Importances (Random Forest)')
    ax.grid(axis='x', alpha=0.3)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                f'{v:.3f}', va='center', fontsize=8)
    return ax


def plot_confusion_matrix(cm: np.ndarray,
                           labels: list[str],
                           ax=None,
                           accuracy: float | None = None):
    """Annotated confusion matrix heatmap."""
    _apply_dark_theme()
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))

    im   = ax.imshow(cm, cmap='Blues', aspect='auto')
    tick = range(len(labels))
    ax.set_xticks(list(tick)); ax.set_yticks(list(tick))
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    title = 'Confusion Matrix'
    if accuracy is not None:
        title += f'  (accuracy = {accuracy:.2%})'
    ax.set_title(title)

    max_val = cm.max() if cm.max() > 0 else 1
    for i in range(len(labels)):
        for j in range(len(labels)):
            color = 'white' if cm[i, j] > max_val / 2 else FG_COLOR
            ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                    color=color, fontsize=11, fontweight='bold')
    plt.colorbar(im, ax=ax, pad=0.01)
    return ax


# ── Dashboard ─────────────────────────────────────────────────────────────────

def plot_pipeline_summary(analysis: SignalAnalysis,
                           predicted_label: str,
                           probabilities: dict[str, float],
                           save_path: str | None = None) -> str:
    """
    4-panel summary dashboard for one audio clip.

    Panels: waveform | spectrogram | onset envelope | tempogram
    + Classification result banner at the top.

    Returns the path where the figure was saved.
    """
    _apply_dark_theme()
    fig = plt.figure(figsize=(16, 10), facecolor=BG_COLOR)
    fig.suptitle(
        f'Music Tempo Analysis   |   Detected: {predicted_label.upper()}  '
        f'({analysis.bpm_estimated:.1f} BPM)',
        fontsize=16, color=ACCENT, fontweight='bold', y=0.97)

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.28)

    # ── Panel 1: Waveform
    ax1 = fig.add_subplot(gs[0, 0])
    plot_waveform(analysis, ax=ax1)

    # ── Panel 2: Spectrogram
    ax2 = fig.add_subplot(gs[0, 1])
    plot_spectrogram(analysis, ax=ax2)

    # ── Panel 3: Onset envelope
    ax3 = fig.add_subplot(gs[1, 0])
    plot_onset_envelope(analysis, ax=ax3)

    # ── Panel 4: Tempogram
    ax4 = fig.add_subplot(gs[1, 1])
    plot_tempogram(analysis, ax=ax4)

    # ── Probability badges (text on figure)
    label_colors = {'slow': '#54D62C', 'medium': '#FFC107', 'fast': '#FF4842'}
    badge_x = [0.15, 0.50, 0.84]
    for xi, (lbl, prob) in zip(badge_x, sorted(probabilities.items(),
                                                  key=lambda x: ['slow','medium','fast'].index(x[0]))):
        color = label_colors.get(lbl, FG_COLOR)
        alpha = 0.25 + 0.75 * prob
        fig.text(xi, 0.01,
                 f'{lbl}: {prob:.0%}',
                 ha='center', va='bottom',
                 fontsize=13, color=color,
                 fontweight='bold' if prob == max(probabilities.values()) else 'normal',
                 alpha=max(alpha, 0.4))

    if save_path is None:
        os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'outputs'),
                    exist_ok=True)
        save_path = os.path.join(os.path.dirname(__file__), '..', 'outputs',
                                 'pipeline_summary.png')

    fig.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor=BG_COLOR)
    plt.close(fig)
    print(f"  📊  Plot saved → {save_path}")
    return save_path
