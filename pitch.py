"""Pitch and MFCC feature extraction for speaker identification."""

from math import gcd
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000
FRAME_LENGTH = int(0.030 * SAMPLE_RATE)
HOP_LENGTH = int(0.010 * SAMPLE_RATE)
MIN_PITCH_HZ = 70.0
MAX_PITCH_HZ = 400.0


def _load_mono_16k(path: str | Path) -> np.ndarray:
    """Load a WAV as mono audio at 16 kHz and normalize its peak amplitude."""
    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    mono = np.mean(audio, axis=1)

    if sample_rate != SAMPLE_RATE:
        # Rational resampling changes the sample rate without changing pitch.
        divisor = gcd(int(sample_rate), SAMPLE_RATE)
        mono = resample_poly(
            mono,
            SAMPLE_RATE // divisor,
            int(sample_rate) // divisor,
        )

    # Peak normalization gives the energy test and autocorrelation a consistent scale.
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    if peak > 0.0:
        mono = mono / peak
    return np.asarray(mono, dtype=np.float32)


def get_pitch(path: str | Path) -> tuple[float, np.ndarray]:
    """Return median voiced pitch in Hz and a frame-by-frame pitch contour.

    Unvoiced frames are represented by NaN in the contour. If no voiced frames
    are found, the median pitch is 0.0.
    """
    audio = _load_mono_16k(path)
    if audio.size < FRAME_LENGTH:
        return 0.0, np.empty(0, dtype=np.float64)

    # A 30 ms frame contains enough cycles for speech pitch; advance by 10 ms
    # so the resulting contour tracks changes smoothly.
    frame_count = 1 + (audio.size - FRAME_LENGTH) // HOP_LENGTH
    contour = np.full(frame_count, np.nan, dtype=np.float64)
    window = np.hamming(FRAME_LENGTH)
    min_lag = int(SAMPLE_RATE / MAX_PITCH_HZ)
    max_lag = int(SAMPLE_RATE / MIN_PITCH_HZ)

    for frame_index in range(frame_count):
        start = frame_index * HOP_LENGTH
        frame = audio[start : start + FRAME_LENGTH]

        # Skip silence before correlation so low-level noise is not mistaken for pitch.
        if float(np.mean(frame**2)) < 1e-4:
            continue

        # Windowing reduces edge discontinuities, which otherwise distort correlation.
        windowed = frame * window
        autocorrelation = np.correlate(windowed, windowed, mode="full")
        autocorrelation = autocorrelation[FRAME_LENGTH - 1 :]
        zero_lag = float(autocorrelation[0])
        if zero_lag <= 0.0:
            continue

        # Normalize by zero-lag energy: the peak now measures periodicity,
        # independent of the frame's loudness.
        normalized = autocorrelation / zero_lag
        search = normalized[min_lag : max_lag + 1]
        if search.size == 0:
            continue

        best_lag = min_lag + int(np.argmax(search))
        if normalized[best_lag] < 0.4:
            continue

        contour[frame_index] = SAMPLE_RATE / best_lag

    voiced = contour[~np.isnan(contour)]
    median_pitch = float(np.median(voiced)) if voiced.size else 0.0
    return median_pitch, contour


def get_mfcc(path: str | Path) -> np.ndarray:
    """Return the mean of 13 librosa MFCC coefficients for a WAV file."""
    window_features = get_mfcc_windows(path)
    if window_features.size == 0:
        raise ValueError(f"Audio file contains no usable speech: {path}")
    return np.mean(window_features, axis=0)


def get_mfcc_windows(
    path: str | Path,
    window_seconds: float = 3.0,
    hop_seconds: float = 1.5,
) -> np.ndarray:
    """Return one mean MFCC vector per overlapping window across the full WAV."""
    if window_seconds <= 0.0 or hop_seconds <= 0.0:
        raise ValueError("Window and hop durations must be positive.")

    audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    if audio.size == 0:
        raise ValueError(f"Audio file is empty: {path}")

    # Overlapping windows preserve local voice characteristics across long clips.
    window_length = min(len(audio), max(FRAME_LENGTH, round(window_seconds * SAMPLE_RATE)))
    hop_length = max(1, round(hop_seconds * SAMPLE_RATE))
    last_start = len(audio) - window_length
    starts = list(range(0, last_start + 1, hop_length))
    if not starts or starts[-1] != last_start:
        starts.append(last_start)

    window_rms = [
        float(np.sqrt(np.mean(audio[start : start + window_length] ** 2)))
        for start in starts
    ]
    maximum_rms = max(window_rms, default=0.0)
    if maximum_rms < 1e-5:
        return np.empty((0, 13), dtype=np.float64)

    features: list[np.ndarray] = []
    for start, rms in zip(starts, window_rms):
        # Ignore silent sections, while allowing quiet speech relative to the clip.
        if rms < max(1e-5, maximum_rms * 0.02):
            continue

        segment = audio[start : start + window_length]
        coefficients = librosa.feature.mfcc(
            y=segment,
            sr=SAMPLE_RATE,
            n_mfcc=13,
            n_fft=FRAME_LENGTH,
            hop_length=HOP_LENGTH,
        )
        features.append(np.mean(coefficients, axis=1))

    return np.asarray(features, dtype=np.float64).reshape(-1, 13)
    