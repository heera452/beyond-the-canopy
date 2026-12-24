"""Audio preprocessing, feature extraction, waveform & mel-spectrogram generation using Librosa."""
from __future__ import annotations

import base64
import io
import math
from typing import Any, Dict, List

import numpy as np

# Use non-interactive backend before importing pyplot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else round(f, 4)
    except Exception:
        return default


def load_and_extract_audio(file_path: str, target_sr: int = 16000, max_duration: float = 60.0) -> Dict[str, Any]:
    """Load an audio recording, resample to mono 16kHz, extract genuine acoustic features,
    and generate waveform & mel-spectrogram visualizations.

    Returns both raw numpy waveform (for downstream pretrained models) and JSON-serializable summary.
    """
    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError(
            "librosa is not installed. Install with: pip install librosa soundfile"
        ) from exc

    # Load audio (mono, resampled to target_sr, capped to max_duration for latency safety)
    y, sr = librosa.load(file_path, sr=target_sr, mono=True, duration=max_duration)
    if y is None or len(y) == 0:
        raise ValueError("Audio file contains no readable samples.")

    duration = float(len(y) / sr)

    # Check if recording is near-silent
    rms_series = librosa.feature.rms(y=y)[0]
    rms_mean = _safe_float(np.mean(rms_series))
    rms_std = _safe_float(np.std(rms_series))
    peak_amp = _safe_float(np.max(np.abs(y)))
    is_silent = peak_amp < 1e-4 or rms_mean < 1e-4

    # Extract MFCCs (13 coefficients)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc_mean = [_safe_float(v) for v in np.mean(mfcc, axis=1)]
    mfcc_std = [_safe_float(v) for v in np.std(mfcc, axis=1)]

    # Spectral descriptors
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0]
    zcr = librosa.feature.zero_crossing_rate(y=y)[0]
    flatness = librosa.feature.spectral_flatness(y=y)[0]

    # Harmonic / percussive separation (useful indicator for tonal bird calls vs broadband noise)
    try:
        y_harm, y_perc = librosa.effects.hpss(y)
        harm_energy = float(np.mean(y_harm ** 2)) + 1e-12
        perc_energy = float(np.mean(y_perc ** 2)) + 1e-12
        harmonic_ratio = _safe_float(harm_energy / (harm_energy + perc_energy))
    except Exception:
        harmonic_ratio = 0.5

    # Mel spectrogram (dB)
    n_mels = 64
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, fmax=sr // 2)
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)

    # Estimate dominant frequency band from mean magnitude spectrum
    spec_mag = np.abs(librosa.stft(y))
    freqs = librosa.fft_frequencies(sr=sr)
    mean_spec = np.mean(spec_mag, axis=1)
    dom_idx = int(np.argmax(mean_spec)) if len(mean_spec) else 0
    dominant_freq_hz = _safe_float(freqs[dom_idx] if len(freqs) else 0.0)

    # Simple SNR estimate (95th percentile frame energy vs 10th percentile frame energy)
    frame_db = librosa.amplitude_to_db(np.maximum(rms_series, 1e-8))
    noise_floor_db = float(np.percentile(frame_db, 10))
    signal_peak_db = float(np.percentile(frame_db, 95))
    estimated_snr_db = _safe_float(max(0.0, signal_peak_db - noise_floor_db))

    # Downsampled waveform for interactive Recharts / canvas display (160 points)
    num_points = 160
    if len(y) >= num_points:
        bins = np.array_split(y, num_points)
        waveform_points: List[Dict[str, float]] = [
            {
                "t": _safe_float((i / num_points) * duration, 0.0),
                "amp": _safe_float(np.max(np.abs(b))),
                "min": _safe_float(np.min(b)),
                "max": _safe_float(np.max(b)),
            }
            for i, b in enumerate(bins)
        ]
    else:
        waveform_points = [
            {"t": _safe_float(i / sr), "amp": _safe_float(abs(v)), "min": _safe_float(v), "max": _safe_float(v)}
            for i, v in enumerate(y)
        ]

    # Render Mel Spectrogram PNG as base64 data URI (forest-themed palette)
    spectrogram_b64 = _render_spectrogram_base64(mel_db, sr, duration)

    # Compact normalized acoustic feature vector for novelty detection & clustering (33 dims)
    feature_vector: List[float] = (
        mfcc_mean
        + mfcc_std
        + [
            _safe_float(np.mean(centroid) / (sr / 2.0)),
            _safe_float(np.mean(bandwidth) / (sr / 2.0)),
            _safe_float(np.mean(rolloff) / (sr / 2.0)),
            _safe_float(np.mean(zcr)),
            _safe_float(np.mean(flatness)),
            rms_mean,
            harmonic_ratio,
        ]
    )

    # Heuristic bio-acoustic signal indicator (NOT species classification!)
    spectral_flatness_mean = _safe_float(np.mean(flatness))
    centroid_mean = _safe_float(np.mean(centroid))
    bio_heuristics = _estimate_bioacoustic_heuristic(
        is_silent=is_silent,
        spectral_flatness=spectral_flatness_mean,
        harmonic_ratio=harmonic_ratio,
        centroid_hz=centroid_mean,
        snr_db=estimated_snr_db,
        dominant_freq_hz=dominant_freq_hz,
        mfcc_std_mean=_safe_float(np.mean(mfcc_std[1:])) if len(mfcc_std) > 1 else 0.0,
    )

    return {
        "waveform_raw": y,
        "sample_rate": sr,
        "duration_seconds": _safe_float(duration),
        "num_samples": int(len(y)),
        "is_silent": is_silent,
        "features": {
            "mfcc_mean": mfcc_mean,
            "mfcc_std": mfcc_std,
            "spectral_centroid_hz": centroid_mean,
            "spectral_bandwidth_hz": _safe_float(np.mean(bandwidth)),
            "spectral_rolloff_hz": _safe_float(np.mean(rolloff)),
            "spectral_flatness": spectral_flatness_mean,
            "zero_crossing_rate": _safe_float(np.mean(zcr)),
            "rms_energy": rms_mean,
            "rms_std": rms_std,
            "peak_amplitude": peak_amp,
            "harmonic_ratio": harmonic_ratio,
            "dominant_frequency_hz": dominant_freq_hz,
            "estimated_snr_db": estimated_snr_db,
        },
        "feature_vector": feature_vector,
        "waveform_points": waveform_points,
        "spectrogram_image": spectrogram_b64,
        "bioacoustic_heuristic": bio_heuristics,
    }


def _estimate_bioacoustic_heuristic(
    is_silent: bool,
    spectral_flatness: float,
    harmonic_ratio: float,
    centroid_hz: float,
    snr_db: float,
    dominant_freq_hz: float,
    mfcc_std_mean: float = 0.0,
) -> Dict[str, Any]:
    """Signal-level acoustic heuristic indicating tonal/biological activity vs broadband noise.

    Explicitly NOT a species identification model.
    """
    if is_silent:
        return {
            "signal_type": "Silence / Very Low Energy",
            "bio_score": 0.0,
            "noise_score": 1.0,
            "note": "Recording energy is below the acoustic activity threshold.",
        }

    # Biological vocalizations (birds, frogs, insects, mammals) tend to have higher SNR,
    # lower spectral flatness (more tonal/structured than white/wind noise), temporal
    # timbral variation (higher MFCC std), and energy concentrated between 300 Hz and 8000 Hz.
    score = 0.35
    if harmonic_ratio > 0.60:
        score += 0.22
    elif harmonic_ratio < 0.30:
        score -= 0.12

    if spectral_flatness < 0.08:
        score += 0.20
    elif spectral_flatness > 0.25:
        score -= 0.22

    if 300.0 <= dominant_freq_hz <= 7500.0:
        score += 0.12
    elif dominant_freq_hz < 180.0:
        score -= 0.15  # often wind/rumble/engine

    if snr_db >= 14.0:
        score += 0.15
    elif snr_db < 5.0:
        score -= 0.12

    if mfcc_std_mean >= 8.0:
        score += 0.10

    bio_score = round(max(0.05, min(0.95, score)), 3)
    noise_score = round(1.0 - bio_score, 3)

    if bio_score >= 0.62:
        signal_type = "Structured Bio-Acoustic Candidate"
    elif noise_score >= 0.65:
        signal_type = "Likely Broadband / Ambient Noise"
    else:
        signal_type = "Mixed / Ambiguous Acoustic Signal"

    return {
        "signal_type": signal_type,
        "bio_score": bio_score,
        "noise_score": noise_score,
        "note": (
            "Heuristic estimate derived from Librosa harmonic ratio, spectral flatness, "
            "SNR, and frequency band. Used only as supporting signal evidence — not species ID."
        ),
    }


def _render_spectrogram_base64(mel_db: np.ndarray, sr: int, duration: float) -> str:
    """Render mel-spectrogram matrix to a clean base64 PNG image."""
    import librosa.display

    fig, ax = plt.subplots(figsize=(7.5, 2.8), dpi=120)
    fig.patch.set_facecolor("#102B23")
    ax.set_facecolor("#102B23")

    img = librosa.display.specshow(
        mel_db,
        x_axis="time",
        y_axis="mel",
        sr=sr,
        fmax=sr // 2,
        cmap="viridis",
        ax=ax,
    )
    ax.set_title("Log-Mel Spectrogram (dB)", color="#F5F3E9", fontsize=10, pad=8)
    ax.set_xlabel("Time (s)", color="#D2DDD7", fontsize=8)
    ax.set_ylabel("Frequency (Hz)", color="#D2DDD7", fontsize=8)
    ax.tick_params(colors="#D2DDD7", labelsize=7)
    for spine in ax.spines.values():
        spine.set_color("#2D5B49")

    cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB")
    cbar.ax.tick_params(colors="#D2DDD7", labelsize=7)
    cbar.outline.set_edgecolor("#2D5B49")

    plt.tight_layout(pad=0.8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor="#102B23")
    plt.close(fig)
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"

