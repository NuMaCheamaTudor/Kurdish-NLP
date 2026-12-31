import type { PlacedEvent } from "./client";
import { SAMPLE_RATE, type SpokenLanguage, type Target } from "./protocol";

export interface Translation {
  text: string | null; // null: the translation failed.
  final: boolean;
}

export interface Segment {
  key: string;
  start: number; // Seconds.
  end: number;
  language: SpokenLanguage;
  detected: boolean;
  text: string;
  /** The part of an unfinished text that is unlikely to change. */
  stable: string;
  final: boolean;
  confidence: number | null;
  targets: Target[];
  translations: Partial<Record<Target, Translation>>;
  delay: number | null; // Seconds from the end of speech to the last translation.
}

export interface Transcript {
  segments: Segment[];
  speaking: boolean;
}

export const EMPTY: Transcript = { segments: [], speaking: false };

/** Apply one server event. Each segment has one entry, however often it changes. */
export function apply(state: Transcript, { epoch, offset, event }: PlacedEvent): Transcript {
  const key = `${epoch}-${event.segment}`;
  const known = state.segments.find((s) => s.key === key);
  const replace = (segment: Segment): Transcript => ({
    ...state,
    // Unfinished text of a session that the server lost will never be completed.
    segments: known
      ? state.segments.map((s) => (s.key === key ? segment : s))
      : [...state.segments.filter((s) => s.final || s.key.startsWith(`${epoch}-`)), segment],
  });
  const time = (sample: number) => (sample + offset) / SAMPLE_RATE;

  switch (event.type) {
    case "speech":
      return { ...state, speaking: event.speaking };
    case "partial":
      if (known?.final) return state;
      return replace({
        key,
        start: time(event.start),
        end: time(event.end),
        language: event.language,
        detected: false,
        text: event.text,
        stable: event.stable,
        final: false,
        confidence: null,
        targets: known?.targets ?? [],
        translations: known?.translations ?? {},
        delay: null,
      });
    case "draft":
      if (!known || known.final) return state;
      return replace({
        ...known,
        translations: { ...known.translations, [event.target]: { text: event.text, final: false } },
      });
    case "final":
      if (known?.final) return state;
      return replace({
        key,
        start: time(event.start),
        end: time(event.end),
        language: event.language,
        detected: event.language_source === "detected",
        text: event.text,
        stable: event.text,
        final: true,
        confidence: event.confidence,
        targets: event.targets,
        translations: known?.translations ?? {},
        delay: null,
      });
    case "translation":
      if (!known) return state;
      return replace({
        ...known,
        translations: { ...known.translations, [event.target]: { text: event.text, final: true } },
        delay: event.delay_ms === null ? known.delay : event.delay_ms / 1000,
      });
    case "discard":
      return known && !known.final ? { ...state, segments: state.segments.filter((s) => s.key !== key) } : state;
  }
}

/** After the end: only finished text remains, and open translations are missing. */
export function settle(state: Transcript): Transcript {
  return {
    speaking: false,
    segments: state.segments
      .filter((s) => s.final)
      .map((s) => ({
        ...s,
        translations: Object.fromEntries(
          s.targets.map((t) => [t, s.translations[t]?.final ? s.translations[t] : { text: null, final: true }]),
        ),
      })),
  };
}
