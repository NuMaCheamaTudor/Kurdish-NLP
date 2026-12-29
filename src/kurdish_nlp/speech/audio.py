"""16 kHz mono audio: PCM frames of the live protocol and WAV files of the corpora."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from .segmenter import SAMPLE_RATE


def from_pcm16(data: bytes | memoryview) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def to_pcm16(samples: np.ndarray) -> bytes:
    scaled = np.clip(np.round(samples * 32768.0), -32768, 32767)
    return scaled.astype("<i2").tobytes()


def read_wav(source: Path | bytes) -> np.ndarray:
    """A corpus recording. Refuses other rates: resampling would change the data."""
    from scipy.io import wavfile

    rate, data = wavfile.read(
        io.BytesIO(source) if isinstance(source, bytes) else source
    )
    if rate != SAMPLE_RATE or data.ndim != 1:
        raise ValueError(f"Expected 16 kHz mono audio, got {rate} Hz, {data.ndim} axes")
    if data.dtype == np.int16:
        return data.astype(np.float32) / 32768.0
    if data.dtype.kind != "f":
        raise ValueError(f"Unsupported sample format {data.dtype}")
    return data.astype(np.float32)


def write_wav(path: Path, samples: np.ndarray) -> None:
    import wave

    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(to_pcm16(samples))
