"""The three local models behind small interfaces: voice activity, speech, translation.

Whisper runs through whisper.cpp and NLLB through MLX, both on Apple's GPU; voice
activity is cheap and runs on the CPU. All imports are lazy: a server without these
packages reports the feature as unavailable and works as before.
"""

from __future__ import annotations

import re
import threading
import zlib
from pathlib import Path
from typing import ClassVar

import numpy as np

from .segmenter import FRAME, SAMPLE_RATE
from .session import LANGUAGES, Detection, Transcript

PACKAGES = ("pywhispercpp", "mlx", "onnxruntime", "sentencepiece")


class SileroVad:
    """Speech probability per 32 ms frame. One instance per stream: it has a memory."""

    CONTEXT = 64  # The model also reads the last samples of the frame before.

    def __init__(self, path: Path, session=None) -> None:
        self.session = session or self.open(path)
        self.reset()

    @staticmethod
    def open(path: Path):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = options.intra_op_num_threads = 1
        return onnxruntime.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), np.float32)
        self.context = np.zeros(self.CONTEXT, np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        if len(frame) != FRAME:
            raise ValueError(f"A frame has {FRAME} samples")
        joined = np.concatenate([self.context, frame])[None, :]
        output, self.state = self.session.run(
            None,
            {
                "input": joined,
                "state": self.state,
                "sr": np.array(SAMPLE_RATE, np.int64),
            },
        )
        self.context = frame[-self.CONTEXT :]
        return float(output[0, 0])


class WhisperCpp:
    """One Whisper model in memory. Calls from several sessions wait for each other."""

    # whisper.cpp rejects very short input; silence at the end is harmless.
    SHORTEST = int(1.1 * SAMPLE_RATE)
    # Encoder window as (spare positions after the audio, smallest window).
    SHORT = (128, 512)
    DETECT_CONTEXT = 512  # Encoder positions: 50 per second.
    DETECT_SAMPLES = 10 * SAMPLE_RATE

    def __init__(
        self,
        path: Path,
        *,
        threads: int = 4,
        beam: int = 1,
        gpu: bool = True,
        flash_attention: bool = True,
        reduced: tuple[str, ...] = ("partial",),
        partial_window: tuple[int, int] | None = SHORT,
    ) -> None:
        import _pywhispercpp as binding
        from pywhispercpp.model import Model

        self.lock = threading.Lock()
        self.binding = binding
        # None is the full window of 30 seconds, for which Whisper was trained.
        self.windows = {
            "partial": partial_window if "partial" in reduced else None,
            "final": self.SHORT if "final" in reduced else None,
        }
        common = {
            "context_params": {"use_gpu": gpu, "flash_attn": flash_attention},
            "n_threads": threads,
            "no_context": True,
            "no_timestamps": True,
            "single_segment": True,
            "suppress_nst": True,
            "suppress_blank": True,
            "print_progress": False,
            "print_timestamps": False,
        }
        options = {"greedy": {"best_of": 1}}
        if beam > 1:
            options = {"beam_search": {"beam_size": beam, "patience": -1.0}}
        self.model = Model(
            str(path), params_sampling_strategy=int(beam > 1), **common, **options
        )

    def _padded(self, audio: np.ndarray) -> np.ndarray:
        if len(audio) < self.SHORTEST:
            audio = np.concatenate(
                [audio, np.zeros(self.SHORTEST - len(audio), np.float32)]
            )
        return np.ascontiguousarray(audio, np.float32)

    def _read_only(self, context: int) -> None:
        """Set how much the encoder reads without running it.

        Language detection has no such option in whisper.cpp: it silently reuses the
        window of the call before, so its answer would depend on the order of calls.
        """
        self.model.transcribe(np.zeros(self.SHORTEST, np.float32), audio_ctx=context)

    def detect(self, audio: np.ndarray) -> Detection:
        """The language from the first ten seconds."""
        audio = self._padded(audio[: self.DETECT_SAMPLES])
        with self.lock:
            self.binding.assign_encoder_begin_callback(
                self.model._params, lambda *_: False
            )
            try:
                self._read_only(self.DETECT_CONTEXT)
            finally:
                self.binding.assign_encoder_begin_callback(self.model._params, None)
            (top, chance), every = self.model.auto_detect_language(audio)
        return Detection(
            {code: float(every.get(code, 0.0)) for code in LANGUAGES},
            top,
            float(chance),
        )

    def transcribe(
        self, audio: np.ndarray, language: str, *, partial: bool = False
    ) -> Transcript:
        audio = self._padded(audio)
        # The encoder always reads 30 seconds unless it is told to read less.
        context, window = 0, self.windows["partial" if partial else "final"]
        if window:
            spare, smallest = window
            context = min(1500, max(smallest, len(audio) * 50 // SAMPLE_RATE + spare))
        with self.lock:
            segments = self.model.transcribe(
                audio,
                language=language,
                audio_ctx=context,
                # A partial text is replaced soon; decoding it again is wasted time.
                temperature_inc=0.0 if partial else 0.2,
                extract_probability=True,
            )
        text = " ".join(s.text for s in segments if s.text).strip()
        chances = [s.probability for s in segments if s.probability > 0]
        confidence = float(np.exp(np.mean(np.log(chances)))) if chances else 0.0
        return Transcript(text, confidence, repetition(text))


def repetition(text: str) -> float:
    data = text.encode()
    return len(data) / len(zlib.compress(data)) if data else 0.0


ABBREVIATIONS = {
    "en": {
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "st",
        "vs",
        "jr",
        "sr",
        "no",
        "e.g",
        "i.e",
        "u.s",
    },
    "ro": {
        "dr",
        "dl",
        "dna",
        "prof",
        "nr",
        "str",
        "ing",
        "sf",
        "art",
        "pag",
        "cca",
        "ex",
    },
}
BOUNDARY = re.compile(r"(?<=[.!?…])[\"”'’»)]*\s+(?=[\"„“'‘«(]*[A-ZĂÂÎȘȚŞŢ0-9])")


def sentences(text: str, language: str) -> list[str]:
    """NLLB was trained on single sentences and skips text when it gets several."""
    parts, start = [], 0
    for match in BOUNDARY.finditer(text):
        words = text[start : match.start()].split()
        last = words[-1].rstrip(".").lower() if words else ""
        if text[match.start() - 1] == "." and (
            last in ABBREVIATIONS.get(language, ())
            or (len(last) == 1 and last.isalpha())
        ):
            continue
        parts.append(text[start : match.end()].strip())
        start = match.end()
    parts.append(text[start:].strip())
    return [p for p in parts if p]


# NLLB does not know typographic marks and would write "⁇" for them. The authors
# replace them before training and translation in the same way (stopes pipeline).
PLAIN = str.maketrans(
    dict.fromkeys("„“”«»", '"')
    | dict.fromkeys("’‘‚´", "'")
    | {"–": "-", "—": " - ", "…": "...", "\u00a0": " "}
)


class Nllb:
    """NLLB-200 for Sorani and Kurmanji on the GPU, see ``nllb.py``.

    MLX ties arrays to the thread that made them: create and use this in one thread.
    """

    # MLX keeps released buffers for reuse, without a limit up to several gigabytes.
    CACHE_BYTES = 256 * 2**20
    LONGEST = 400  # Subwords per sentence. The model was trained on up to 512.
    NUMBERS: ClassVar = {"en": 256047, "ro": 256145, "ckb": 256038, "kmr": 256099}

    def __init__(self, folder: Path, *, beam: int = 4) -> None:
        import mlx.core
        import sentencepiece

        from . import nllb

        mlx.core.set_cache_limit(self.CACHE_BYTES)
        self.beam, self.search = beam, nllb.generate
        self.pieces = sentencepiece.SentencePieceProcessor(
            model_file=str(folder / "sentencepiece.bpe.model")
        )
        self.network = nllb.load(folder)

    def encode(self, text: str, language: str) -> list[int]:
        unknown = self.pieces.unk_id()
        pieces = self.pieces.encode(" ".join(text.translate(PLAIN).split()))
        numbers = [3 if p == unknown else p + 1 for p in pieces[: self.LONGEST]]
        return [self.NUMBERS[language], *numbers, 2]

    def sentence(
        self,
        text: str,
        language: str,
        targets: tuple[str, ...],
        beam: int | None = None,
    ) -> dict[str, str]:
        source = self.encode(text, language)
        found = self.search(
            self.network,
            source,
            [self.NUMBERS[t] for t in targets],
            beam=beam or self.beam,
            longest=min(self.LONGEST, 2 * len(source) + 16),
        )
        return {
            t: self.pieces.decode([n - 1 for n in numbers]).strip()
            for t, numbers in zip(targets, found, strict=True)
        }

    def translate(
        self, text: str, language: str, targets: tuple[str, ...], *, draft: bool = False
    ) -> dict[str, str]:
        parts = [
            self.sentence(part, language, targets, beam=1 if draft else None)
            for part in sentences(text, language)
        ]
        return {t: " ".join(p[t] for p in parts) for t in targets}
