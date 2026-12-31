import { LANGUAGE, type Target } from "./protocol";
import type { Segment } from "./transcript";

export type Track = "source" | Target | "all";
export type SubtitleFormat = "srt" | "vtt" | "txt";

interface Cue {
  start: number;
  end: number;
  lines: string[];
}

const LINE = 42; // Characters per line and two lines per cue, as is usual for subtitles.

const clean = (text: string) => text.replace(/\s+/g, " ").trim();

function wrap(text: string, width: number): string[] {
  const lines: string[] = [];
  for (const word of clean(text).split(" ")) {
    const last = lines.at(-1);
    if (last !== undefined && [...last].length + 1 + [...word].length <= width) lines[lines.length - 1] = `${last} ${word}`;
    else lines.push(word);
  }
  return lines;
}

function textOf(segment: Segment, track: Exclude<Track, "all">): string {
  return clean(track === "source" ? segment.text : (segment.translations[track]?.text ?? ""));
}

/** Long text becomes several cues. Their times are shared out by length. */
function cues(segments: Segment[], track: Track): Cue[] {
  return segments
    .filter((s) => s.final)
    .flatMap((segment): Cue[] => {
      const { start, end } = segment;
      if (track === "all") {
        const lines = [textOf(segment, "source"), ...segment.targets.map((t) => textOf(segment, t))].filter(Boolean);
        return lines.length ? [{ start, end, lines }] : [];
      }
      const lines = wrap(textOf(segment, track), LINE).filter(Boolean);
      const blocks: string[][] = [];
      for (let i = 0; i < lines.length; i += 2) blocks.push(lines.slice(i, i + 2));
      const length = (block: string[]) => block.join("").length;
      const total = blocks.reduce((sum, block) => sum + length(block), 0);
      let at = start;
      return blocks.map((block) => {
        const from = at;
        at += ((end - start) * length(block)) / total;
        return { start: from, end: at, lines: block };
      });
    });
}

export function clock(seconds: number, separator: "," | "." = "."): string {
  const ms = Math.round(seconds * 1000);
  const pad = (value: number, size = 2) => String(value).padStart(size, "0");
  const whole = Math.floor(ms / 1000);
  return `${pad(Math.floor(whole / 3600))}:${pad(Math.floor(whole / 60) % 60)}:${pad(whole % 60)}${separator}${pad(ms % 1000, 3)}`;
}

export function toSrt(segments: Segment[], track: Track): string {
  return cues(segments, track)
    .map(({ start, end, lines }, i) => {
      // An arrow inside the text would look like a time line.
      const text = lines.map((line) => line.replaceAll("-->", "→")).join("\n");
      return `${i + 1}\n${clock(start, ",")} --> ${clock(end, ",")}\n${text}\n`;
    })
    .join("\n");
}

export function toVtt(segments: Segment[], track: Track): string {
  const escape = (text: string) => text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
  const body = cues(segments, track).map(
    ({ start, end, lines }) => `${clock(start)} --> ${clock(end)}\n${lines.map(escape).join("\n")}\n`,
  );
  return ["WEBVTT\n", ...body].join("\n");
}

export function toTxt(segments: Segment[], track: Track): string {
  return segments
    .filter((s) => s.final)
    .map((segment) => {
      if (track !== "all") return textOf(segment, track);
      const rows = [`${LANGUAGE[segment.language].name}: ${textOf(segment, "source")}`];
      for (const target of segment.targets) rows.push(`${LANGUAGE[target].name}: ${textOf(segment, target) || "—"}`);
      return `[${clock(segment.start).slice(0, 8)}]\n${rows.join("\n")}\n`;
    })
    .filter(Boolean)
    .map((text) => `${text}\n`)
    .join("");
}

export const MIME: Record<SubtitleFormat, string> = { srt: "application/x-subrip", vtt: "text/vtt", txt: "text/plain" };

export function exportTrack(segments: Segment[], track: Track, format: SubtitleFormat): string {
  return { srt: toSrt, vtt: toVtt, txt: toTxt }[format](segments, track);
}
