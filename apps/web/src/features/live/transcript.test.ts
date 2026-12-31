import { describe, expect, test } from "vitest";

import { finalEvent } from "../../test/fakeSocket";
import type { SegmentEvent } from "./protocol";
import { clock, toSrt, toTxt, toVtt } from "./subtitles";
import { apply, EMPTY, settle, type Transcript } from "./transcript";

const run = (events: SegmentEvent[], state: Transcript = EMPTY, epoch = 0, offset = 0) =>
  events.reduce((s, event) => apply(s, { epoch, offset, event }), state);

const partial = (seq: number, text: string, stable = ""): SegmentEvent => ({
  type: "partial", seq, segment: 1, revision: seq, start: 0, end: 16000, language: "en", stable, text,
});
const translation = (seq: number, text: string | null, target: "ckb" | "kmr" = "ckb", segment = 1): SegmentEvent => ({
  type: "translation", seq, segment, target, text, delay_ms: 1500,
});

describe("transcript", () => {
  test("a segment is one entry from the first word to the final translation", () => {
    const state = run([
      partial(1, "Hello"),
      { type: "draft", seq: 2, segment: 1, revision: 1, target: "ckb", text: "سڵاو" },
      partial(3, "Hello there", "Hello"),
    ]);
    expect(state.segments).toHaveLength(1);
    expect(state.segments[0]).toMatchObject({ final: false, stable: "Hello", translations: { ckb: { final: false } } });
    const end = run([finalEvent(4, 1, 0, 16000), translation(5, "سڵاو لەوێ.")], state);
    expect(end.segments).toHaveLength(1);
    expect(end.segments[0]).toMatchObject({ final: true, delay: 1.5, translations: { ckb: { text: "سڵاو لەوێ.", final: true } } });
  });

  test("late partial text, drafts and repeated finals do not change finished text", () => {
    const state = run([finalEvent(1, 1, 0, 16000), translation(2, "x")]);
    const later = run([partial(3, "Old"), { type: "draft", seq: 4, segment: 1, revision: 1, target: "ckb", text: "old" }, finalEvent(5, 1, 0, 9, "Twice")], state);
    expect(later).toEqual(state);
  });

  test("discarded text disappears", () => {
    expect(run([partial(1, "Thank you"), { type: "discard", seq: 2, segment: 1, reason: "uncertain" }]).segments).toEqual([]);
  });

  test("segments of a new server session follow the old ones and replace unfinished text", () => {
    const old = run([finalEvent(1, 1, 0, 16000), { ...partial(2, "Cut"), segment: 2 } as SegmentEvent]);
    const state = run([finalEvent(1, 1, 0, 16000)], old, 1, 32000);
    expect(state.segments.map((s) => [s.key, s.start])).toEqual([["0-1", 0], ["1-1", 2]]);
  });

  test("after the end nothing stays open", () => {
    const state = settle(run([finalEvent(1, 1, 0, 16000), { ...partial(2, "Cut"), segment: 2 } as SegmentEvent]));
    expect(state.segments).toHaveLength(1);
    expect(state.segments[0]!.translations.ckb).toEqual({ text: null, final: true });
  });
});

describe("subtitle files", () => {
  const state = run([
    finalEvent(1, 1, 0, 32000, "Fish & chips --> <now>."),
    translation(2, "ماسی و پەتاتە."),
    { ...finalEvent(3, 2, 3600 * 16000, 3602 * 16000, "Second."), targets: ["ckb", "kmr"] },
    translation(4, "دووەم.", "ckb", 2),
    translation(5, "Ya duyem.", "kmr", 2),
    partial(6, "Unfinished"),
  ]);

  test("SRT has numbers, commas and only finished text", () => {
    expect(toSrt(state.segments, "ckb")).toBe(
      "1\n00:00:00,000 --> 00:00:02,000\nماسی و پەتاتە.\n\n2\n01:00:00,000 --> 01:00:02,000\nدووەم.\n",
    );
    expect(toSrt(state.segments, "source")).toContain("Fish & chips → <now>.");
    expect(toSrt(state.segments, "source")).not.toContain("Unfinished");
  });

  test("WebVTT has its header and escapes markup", () => {
    const vtt = toVtt(state.segments, "source");
    expect(vtt.startsWith("WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nFish &amp; chips --&gt; &lt;now&gt;.\n")).toBe(true);
  });

  test("a language without text for a segment leaves it out", () => {
    expect(toSrt(state.segments, "kmr")).toBe("1\n01:00:00,000 --> 01:00:02,000\nYa duyem.\n");
  });

  test("TXT with all languages names them", () => {
    expect(toTxt(state.segments, "all")).toContain("[01:00:00]\nEnglish: Second.\nSorani: دووەم.\nKurmanji: Ya duyem.\n");
    expect(toTxt(state.segments, "kmr")).toBe("Ya duyem.\n");
  });

  test("long sentences become several cues that fill the same time", () => {
    const text = Array.from({ length: 40 }, (_, i) => `word${i}`).join(" ");
    const long = run([finalEvent(1, 1, 0, 160000, text)]);
    const srt = toSrt(long.segments, "source");
    const lines = srt.split("\n");
    expect(lines.filter((l) => l.includes("-->")).length).toBeGreaterThan(2);
    expect(Math.max(...lines.map((l) => l.length))).toBeLessThanOrEqual(42);
    expect(srt).toContain("--> 00:00:10,000");
    expect(srt.match(/word\d+/g)).toHaveLength(40);
  });

  test("times are rounded without overflow", () => {
    expect(clock(59.9996)).toBe("00:01:00.000");
  });
});
