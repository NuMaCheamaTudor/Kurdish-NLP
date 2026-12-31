"""Cut a stream into utterances from speech probabilities. No model, no clock.

Positions are sample numbers at 16 kHz. Segments are half-open, ordered and never
overlap, so no audio is transcribed as final text twice.
"""

from __future__ import annotations

from dataclasses import dataclass

SAMPLE_RATE = 16_000
FRAME = 512  # What Silero VAD reads at 16 kHz: 32 ms.


@dataclass(frozen=True)
class SegmenterConfig:
    start_probability: float = 0.5
    end_probability: float = 0.35  # Lower than the start, so a dip does not cut.
    min_speech_ms: int = 160  # Shorter sounds are clicks, not speech.
    min_silence_ms: int = 600  # A pause this long ends the segment.
    long_after_s: float = 8.0  # From here on a shorter pause is enough ...
    long_silence_ms: int = 250
    max_segment_s: float = 14.0  # ... and here the segment is cut in any case.
    search_s: float = 3.0  # Where to look for the quietest frame of a forced cut.
    padding_ms: int = 240  # Kept before the first and after the last speech frame.


@dataclass(frozen=True)
class Opened:
    id: int
    start: int


@dataclass(frozen=True)
class Closed:
    id: int
    start: int
    end: int
    speech_end: int  # Without the padding: what a listener hears as the end.
    reason: str  # pause, length or flush


def frames(milliseconds: float) -> int:
    return max(1, round(milliseconds * SAMPLE_RATE / 1000 / FRAME))


class Segmenter:
    def __init__(self, config: SegmenterConfig | None = None) -> None:
        self.config = config or SegmenterConfig()
        self.position = 0  # First sample that has not been judged.
        self.floor = 0  # End of the last segment: the next one starts after it.
        self.count = 0
        self.id: int | None = None
        self.start = 0
        self._pending: int | None = None  # First frame of possible speech.
        self._voiced = 0
        self._silent = 0
        self._recent: list[float] = []

    @property
    def speaking(self) -> bool:
        return self.id is not None

    @property
    def silence(self) -> int:
        """Samples without speech at the end of the open segment."""
        return self._silent * FRAME

    @property
    def needed_from(self) -> int:
        """Audio before this sample can be forgotten."""
        if self.id is not None:
            return self.start
        padding = frames(self.config.padding_ms) * FRAME
        first = self._pending if self._pending is not None else self.position
        return max(self.floor, first - padding)

    def push(self, probability: float) -> list[Opened | Closed]:
        """Judge the next frame."""
        at, self.position = self.position, self.position + FRAME
        if self.id is None:
            return self._listen(at, probability)
        return self._follow(probability)

    def _listen(self, at: int, probability: float) -> list[Opened | Closed]:
        c = self.config
        if self._pending is None:
            if probability < c.start_probability:
                return []
            self._pending, self._voiced = at, 1
        elif probability >= c.end_probability:
            self._voiced += 1
        else:
            self._pending, self._voiced = None, 0
            return []
        if self._voiced < frames(c.min_speech_ms):
            return []
        start = max(self.floor, self._pending - frames(c.padding_ms) * FRAME)
        return [self._open(max(0, start))]

    def _open(self, start: int) -> Opened:
        self.id, self.start = self.count, start
        self.count += 1
        self._pending, self._voiced, self._silent = None, 0, 0
        self._recent = []
        return Opened(self.id, start)

    def _follow(self, probability: float) -> list[Opened | Closed]:
        c = self.config
        self._silent = 0 if probability >= c.end_probability else self._silent + 1
        self._recent.append(probability)
        del self._recent[: -frames(c.search_s * 1000)]
        length = self.position - self.start
        long = length >= c.long_after_s * SAMPLE_RATE
        enough = frames(c.long_silence_ms if long else c.min_silence_ms)
        if self._silent >= enough:
            # Keep the padding after the last voiced frame, give back the rest.
            spare = max(0, self._silent - frames(c.padding_ms)) * FRAME
            heard = self.position - self._silent * FRAME
            return [self._close(self.position - spare, "pause", heard)]
        if length < c.max_segment_s * SAMPLE_RATE:
            return []
        quietest = min(range(len(self._recent)), key=lambda i: (self._recent[i], -i))
        cut = self.position - (len(self._recent) - quietest) * FRAME + FRAME // 2
        tail = self._recent[quietest + 1 :]
        closed = self._close(max(cut, self.start + FRAME), "length")
        opened = self._open(closed.end)
        # The new segment already contains the frames after the cut.
        self._recent = tail
        for value in tail:
            self._silent = 0 if value >= c.end_probability else self._silent + 1
        return [closed, opened]

    def _close(self, end: int, reason: str, speech_end: int | None = None) -> Closed:
        assert self.id is not None
        heard = end if speech_end is None else speech_end
        closed = Closed(self.id, self.start, end, heard, reason)
        self.id, self.floor = None, end
        self._silent, self._recent = 0, []
        return closed

    def flush(self) -> list[Closed]:
        """End an open segment now: the speaker paused, stopped or the file ended."""
        self._pending, self._voiced = None, 0
        if self.id is None:
            return []
        heard = max(self.start, self.position - self._silent * FRAME)
        return [self._close(self.position, "flush", heard)]
