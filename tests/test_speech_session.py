"""Segmentation, agreement and the live session, with scripted models."""

from itertools import pairwise

import numpy as np
import pytest

from kurdish_nlp.speech.agreement import LocalAgreement
from kurdish_nlp.speech.segmenter import (
    FRAME,
    SAMPLE_RATE,
    Closed,
    Opened,
    Segmenter,
    SegmenterConfig,
    frames,
)
from kurdish_nlp.speech.session import (
    Detection,
    LiveSession,
    SessionConfig,
    SessionError,
    Transcript,
)

SECOND = SAMPLE_RATE


def loudness(frame: np.ndarray) -> float:
    """A voice detector for tests: the first sample is the speech probability."""
    return float(frame[0])


def sound(*parts: tuple[float, float]) -> np.ndarray:
    """(seconds, probability) pairs."""
    return np.concatenate([np.full(round(s * SECOND), p, np.float32) for s, p in parts])


def segment(probabilities, config=None):
    segmenter, events = Segmenter(config), []
    for value in probabilities:
        events += segmenter.push(value)
    return segmenter, events


# Segmenter -----------------------------------------------------------------


def test_a_pause_ends_a_segment_with_padding_on_both_sides():
    voiced = frames(2000)
    _, events = segment([0.0] * 20 + [0.9] * voiced + [0.0] * 40)
    opened, closed = events
    padding = frames(240) * FRAME
    assert opened == Opened(0, 20 * FRAME - padding)
    assert closed.speech_end == (20 + voiced) * FRAME
    assert closed.end == closed.speech_end + padding
    assert closed.reason == "pause"


def test_a_click_and_a_short_dip_do_not_make_segments():
    _, events = segment([0.9] * (frames(160) - 1) + [0.0] * 40)
    assert events == []
    dip = frames(600) - 1
    _, events = segment([0.9] * 30 + [0.0] * dip + [0.9] * 30)
    assert [type(e) for e in events] == [Opened]


def test_long_speech_is_cut_at_its_quietest_frame_without_loss():
    config = SegmenterConfig()
    limit = int(config.max_segment_s * SAMPLE_RATE / FRAME)
    values = [0.95] * (3 * limit)
    values[limit - 20] = 0.4  # Not a pause, only quieter.
    segmenter, events = segment(values, config)
    closed = [e for e in events if isinstance(e, Closed)]
    opened = [e for e in events if isinstance(e, Opened)]
    assert closed[0].reason == "length"
    assert (limit - 20) * FRAME <= closed[0].end < (limit - 19) * FRAME
    # Every next segment begins exactly where the last one ended.
    assert [o.start for o in opened[1:]] == [c.end for c in closed]
    assert all(
        c.end - c.start <= config.max_segment_s * SAMPLE_RATE + FRAME for c in closed
    )
    assert segmenter.flush()[0].start == closed[-1].end


@pytest.mark.parametrize("seed", range(20))
def test_segments_never_overlap(seed):
    values = np.random.default_rng(seed).beta(0.4, 0.4, 4000)
    smooth = np.convolve(values, np.ones(9) / 9, "same")
    segmenter, events = segment(smooth)
    events += segmenter.flush()
    closed = [e for e in events if isinstance(e, Closed)]
    assert closed
    assert [c.id for c in closed] == list(range(len(closed)))
    assert all(c.start < c.end for c in closed)
    assert all(a.end <= b.start for a, b in pairwise(closed))


# Agreement -----------------------------------------------------------------


def test_words_settle_after_two_equal_readings_and_never_disappear():
    agreement = LocalAgreement()
    assert agreement.update("the cat") == ("", "the cat")
    assert agreement.update("The cat sat") == ("The cat", "sat")
    # A later reading may disagree; what was stable stays until the final text.
    assert agreement.update("A cat sat down") == ("The cat", "sat down")
    assert agreement.update("The cat sat down.") == ("The cat", "sat down.")
    assert agreement.update("The cat sat down. Then")[0] == "The cat sat down."


# Session -------------------------------------------------------------------


class Models:
    """Runs all work of a session at once. A text names the seconds it covers."""

    def __init__(self, session, transcribe=None, detection=None):
        self.session, self.events = session, []
        self.transcribe = transcribe or (
            lambda job: Transcript(f"words up to {job.end}", 0.9)
        )
        self.detection = detection or Detection({"en": 0.9, "ro": 0.1}, "en", 0.9)
        self.jobs = []

    def asr(self):
        job = self.session.next_asr()
        if job is None:
            return None
        self.jobs.append(job)
        language = job.language or self.session.choose_language(
            job.segment, self.detection, len(job.audio)
        )
        self.session.finish_asr(job, language, self.transcribe(job))
        return job

    def mt(self):
        job = self.session.next_mt()
        if job is not None:
            self.session.finish_mt(job, {t: f"{t}:{job.text}" for t in job.targets})
        return job

    def run(self):
        while self.asr() or self.mt():
            pass
        self.events += self.session.take()
        return self.events

    def play(self, audio, chunk=1600):
        start = self.session.received
        for at in range(0, len(audio), chunk):
            self.session.feed(start + at, audio[at : at + chunk])
            self.run()
        return self.events


def of(events, kind):
    return [e for e in events if e["type"] == kind]


def test_partial_text_comes_first_and_the_final_text_once():
    session = LiveSession(loudness, targets=("ckb", "kmr"))
    events = Models(session).play(
        sound((0.5, 0.0), (3, 0.9), (1.5, 0.0), (2, 0.9), (1.5, 0.0))
    )
    assert [e["segment"] for e in of(events, "final")] == [0, 1]
    assert [(e["segment"], e["target"]) for e in of(events, "translation")] == [
        (0, "ckb"), (0, "kmr"), (1, "ckb"), (1, "kmr"),
    ]  # fmt: skip
    partials = [e for e in of(events, "partial") if e["segment"] == 0]
    assert len(partials) >= 3
    assert [p["revision"] for p in partials] == sorted(
        {p["revision"] for p in partials}
    )
    first_final = of(events, "final")[0]["seq"]
    assert all(p["seq"] < first_final for p in partials)
    assert all(d["seq"] < first_final for d in of(events, "draft") if d["segment"] == 0)
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    assert session.idle and session.backlog <= SECOND


def test_audio_that_is_sent_twice_is_heard_once():
    audio = sound((0.5, 0.0), (3, 0.9), (1.5, 0.0))
    session = LiveSession(loudness)
    models = Models(session)
    models.play(audio[: 2 * SECOND])
    session.feed(SECOND, audio[SECOND : 3 * SECOND])  # One second is a repetition.
    session.feed(0, audio[:SECOND])  # Completely known.
    assert session.received == 3 * SECOND
    models.play(audio[3 * SECOND :])
    assert len(of(models.events, "final")) == 1
    reference = Models(LiveSession(loudness))
    reference.play(audio)
    pick = ("start", "end", "text")
    assert [[e[k] for k in pick] for e in of(models.events, "final")] == [
        [e[k] for k in pick] for e in of(reference.events, "final")
    ]


def test_lost_audio_becomes_silence_and_keeps_the_time():
    session = LiveSession(loudness)
    models = Models(session)
    models.play(sound((1.0, 0.9)))
    session.feed(3 * SECOND, sound((1.0, 0.9)))
    session.finish()
    finals = of(models.run(), "final")
    assert len(finals) == 2
    assert finals[1]["start"] >= 3 * SECOND - frames(240) * FRAME


def test_no_partial_text_is_started_in_a_pause():
    session = LiveSession(loudness, source="en", config=SessionConfig())
    session.feed(0, sound((2.0, 0.9), (0.3, 0.0)))
    assert session.next_asr() is None  # Perhaps the end: keep the recognizer free.
    session.feed(int(2.3 * SECOND), sound((0.2, 0.9)))
    assert session.next_asr().kind == "partial"  # The speaker went on.


def test_a_client_gets_missed_results_again_but_no_outdated_partial():
    session = LiveSession(loudness)
    models = Models(session)
    seen = models.play(sound((0.5, 0.0), (3, 0.9), (1.5, 0.0)))[-1]["seq"]
    session.feed(session.received, sound((3, 0.9), (1.5, 0.0)))
    while models.asr() or models.mt():
        pass
    missed = session.replay(seen)
    assert {e["type"] for e in missed} == {"final", "translation"}
    assert {e["segment"] for e in missed} == {1}
    assert session.take() == []
    assert session.replay(missed[-1]["seq"]) == []


def test_noise_is_discarded_and_the_partial_can_be_removed():
    cases = {
        "empty": Transcript("...", 0.9),
        "uncertain": Transcript("Thank you.", 0.1),
        "repetition": Transcript("la la la", 0.9, repetition=6.0),
    }
    for reason, result in cases.items():
        session = LiveSession(loudness)
        events = Models(session, lambda _, r=result: r).play(
            sound((2, 0.9), (1.5, 0.0))
        )
        assert [e["reason"] for e in of(events, "discard")] == [reason]
        assert not of(events, "final") and not of(events, "translation")
        assert session.idle


def test_language_is_checked_again_and_a_manual_choice_is_kept():
    audio = sound((4, 0.9), (1.5, 0.0))
    romanian = Detection({"en": 0.2, "ro": 0.7}, "ro", 0.7)
    automatic = Models(LiveSession(loudness), detection=romanian)
    events = automatic.play(audio)
    assert of(events, "final")[0]["language"] == "ro"
    assert of(events, "final")[0]["language_source"] == "detected"
    final = [j for j in automatic.jobs if j.kind == "final"]
    # Decided on less than three seconds: detect again on the whole segment.
    assert final[0].language is None
    manual = Models(LiveSession(loudness, source="en"), detection=romanian)
    events = manual.play(audio)
    assert {j.language for j in manual.jobs} == {"en"}
    assert of(events, "final")[0]["language_source"] == "manual"


def test_a_speaker_keeps_the_language_unless_the_evidence_is_clear():
    session = LiveSession(loudness)
    models = Models(session, detection=Detection({"en": 0.1, "ro": 0.9}, "ro", 0.9))
    models.play(sound((2, 0.9), (1.5, 0.0)))
    models.detection = Detection({"en": 0.55, "ro": 0.45}, "en", 0.55)
    models.play(sound((2, 0.9), (1.5, 0.0)))
    models.detection = Detection({"en": 0.95, "ro": 0.05}, "en", 0.95)
    models.play(sound((2, 0.9), (1.5, 0.0)))
    assert [e["language"] for e in of(models.events, "final")] == ["ro", "ro", "en"]


def test_another_language_is_reported():
    session = LiveSession(loudness)
    turkish = Detection({"en": 0.02, "ro": 0.01}, "tr", 0.9)
    events = Models(session, detection=turkish).play(sound((2, 0.9), (1.5, 0.0)))
    assert of(events, "final")[0]["other_language"] == "tr"


def test_new_settings_start_with_the_next_segment():
    session = LiveSession(loudness, targets=("ckb",))
    models = Models(session)
    models.play(sound((1, 0.9)))
    session.configure(targets=("kmr",), source="ro")
    models.play(sound((1.5, 0.0), (2, 0.9), (1.5, 0.0)))
    assert [e["target"] for e in of(models.events, "translation")] == ["ckb", "kmr"]
    assert [e["language"] for e in of(models.events, "final")] == ["en", "ro"]


def test_pause_finishes_the_open_segment_and_more_audio_continues():
    session = LiveSession(loudness)
    models = Models(session)
    models.play(sound((1.51, 0.9)))
    client = session.received
    session.pause()
    assert len(of(models.run(), "final")) == 1
    session.feed(client, sound((2, 0.9)))
    session.finish()
    session.finish()
    finals = of(models.run(), "final")
    assert len(finals) == 2 and finals[0]["end"] <= finals[1]["start"]
    with pytest.raises(SessionError, match="ended"):
        session.feed(session.received, sound((1, 0.9)))


def test_a_failed_job_does_not_stop_the_session():
    session = LiveSession(loudness)
    session.feed(0, sound((2, 0.9), (1.5, 0.0)))
    session.fail(session.next_asr())
    assert [e["reason"] for e in of(session.take(), "discard")] == ["failed"]
    session.feed(session.received, sound((2, 0.9), (1.5, 0.0)))
    models = Models(session)
    assert models.asr().kind == "final"
    session.fail(session.next_mt())
    (translation,) = of(session.take(), "translation")
    assert translation["text"] is None and session.idle


def test_the_buffer_is_bounded_and_emptied():
    config = SessionConfig(max_backlog_s=10)
    session = LiveSession(loudness, config=config)
    session.feed(0, sound((9, 0.9)))
    with pytest.raises(SessionError, match="cannot keep up") as caught:
        session.feed(9 * SECOND, sound((2, 0.9)))
    assert caught.value.code == "overloaded"
    with pytest.raises(SessionError, match="too far ahead"):
        session.feed(10**9, sound((1, 0.0)))
    quiet = LiveSession(loudness)
    for i in range(60):
        quiet.feed(i * SECOND, sound((1, 0.0)))
    assert len(quiet._audio) < SECOND


def test_the_delay_counts_from_the_end_of_speech():
    now = [0.0]
    session = LiveSession(loudness, clock=lambda: now[0])
    audio = sound((2.0, 0.9), (1.5, 0.0))
    for at in range(0, len(audio), 1600):
        now[0] = (at + 1600) / SAMPLE_RATE  # Real time.
        session.feed(at, audio[at : at + 1600])
        if session._segments and session._segments[0].end is not None:
            break
    now[0] += 0.4  # The transcription takes 0.4 seconds.
    models = Models(session)
    models.asr()
    delay = of(session.take(), "final")[0]["delay_ms"]
    # 0.6 seconds of silence, 0.4 of work, and at most one chunk and one frame.
    assert 1000 <= delay <= 1000 + 140


def test_invalid_settings_are_refused():
    with pytest.raises(SessionError, match="source"):
        LiveSession(loudness, source="de")
    for targets in ((), ("ckb", "sdh")):
        with pytest.raises(SessionError, match="Sorani"):
            LiveSession(loudness, targets=targets)
