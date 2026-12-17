"""Offline, deterministic speech timing plus an optional aligned viseme track."""
from bisect import bisect_right
import math
import wave

import numpy as np


def sample_track(track, seconds):
    """Linearly interpolate captured, procedural or audio-derived face frames."""
    if not track or not math.isfinite(seconds):
        raise ValueError("Supply a nonempty track and finite sample time")
    i = bisect_right(track, seconds, key=lambda row: row["time"])
    if i == 0 or i == len(track):
        return dict(track[0 if i == 0 else -1]["face"])
    a, b = track[i - 1], track[i]
    fraction = (seconds - a["time"]) / (b["time"] - a["time"])
    first, second = a["face"], b["face"]
    return {key: first.get(key, 0.) * (1. - fraction) + second.get(key, 0.) * fraction
            for key in sorted(first.keys() | second.keys())}


def audio_track(path, fps=30., *, visemes=None):
    """Read signed 16-bit PCM WAV. Aligned face keys override the envelope.

    A sound-level and spectral proxy is useful for previewing a performance
    offline. Supply aligned per-phoneme overrides for closures and articulation.
    """
    if not 1 <= fps <= 240:
        raise ValueError("Frame rate must be between 1 and 240")
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getcomptype() != "NONE":
            raise ValueError("Expected a PCM 16-bit WAV")
        rate, channels = wav.getframerate(), wav.getnchannels()
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    if not samples.size or rate < 8000:
        raise ValueError("Expected nonempty audio at 8 kHz or higher")
    if visemes is not None:
        previous = -math.inf
        for key in visemes:
            if not previous < key["time"] < math.inf or not all(0 <= v <= 1 for v in key["face"].values()):
                raise ValueError("Visemes require increasing times and weights in [0, 1]")
            previous = key["time"]
    signal = samples.reshape(-1, channels).mean(axis=1) / 32768.
    radius = round(rate * .025)
    padded = np.pad(signal, radius)
    window = np.hanning(2 * radius)
    frequencies = np.fft.rfftfreq(len(window), 1 / rate)
    voiced = (frequencies >= 150) & (frequencies < 2800)
    levels, rounded = [], []
    for frame in range(math.ceil(len(signal) * fps / rate)):
        start = round(frame * rate / fps)
        chunk = padded[start:start + len(window)] * window
        power = np.abs(np.fft.rfft(chunk)) ** 2
        levels.append(np.sqrt(np.mean(chunk ** 2)))
        rounded.append(power[voiced & (frequencies < 650)].sum() / (power[voiced].sum() + 1e-15))
    ceiling = max(.025, float(np.percentile(levels, 95)))
    result = []
    for i, (level, low) in enumerate(zip(levels, rounded)):
        strength = float(np.clip((level - .002) / ceiling, 0., 1.))
        face = {"jawOpen": strength * .66, "mouthFunnel": float(.34 * low * strength),
                "mouthInterior": strength, "mouthPressLeft": 0., "mouthPressRight": 0.}
        if visemes:
            face.update(sample_track(visemes, i / fps))
        result.append({"time": i / fps, "face": face})
    result.append({"time": len(signal) / rate, "face": {key: 0. for key in result[-1]["face"]}})
    return result
