// The messages of /api/v1/live/ws. The server side is apps/api/app/routes/live.py.

export type Source = "auto" | "en" | "ro";
export type SpokenLanguage = "en" | "ro";
export type Target = "ckb" | "kmr";

export const SAMPLE_RATE = 16000;

export const LANGUAGE: Record<SpokenLanguage | Target, { name: string; dir: "ltr" | "rtl" }> = {
  en: { name: "English", dir: "ltr" },
  ro: { name: "Romanian", dir: "ltr" },
  ckb: { name: "Sorani", dir: "rtl" },
  kmr: { name: "Kurmanji", dir: "ltr" },
};

export interface LiveModel {
  role: string;
  id: string;
  title: string;
  license: string;
  commercial_use: boolean;
  publisher: string;
  url: string;
  megabytes: number;
}

export interface LiveStatus {
  available: boolean;
  reason: string | null;
  loaded: boolean;
  models: LiveModel[];
  sources: { code: string; name: string; direction: "rtl" | "ltr" }[];
  targets: { code: string; name: string; direction: "rtl" | "ltr" }[];
  sample_rate: number;
  max_chunk_samples: number;
  max_ahead_seconds: number;
  max_sessions: number;
  stores_audio: false;
}

/** Events about segments. `seq` grows by one per event of a session. */
export type SegmentEvent = { seq: number; segment: number } & (
  | { type: "speech"; speaking: boolean }
  | { type: "partial"; revision: number; start: number; end: number; language: SpokenLanguage; stable: string; text: string }
  | { type: "draft"; revision: number; target: Target; text: string }
  | {
      type: "final";
      start: number;
      end: number;
      language: SpokenLanguage;
      language_source: "manual" | "detected";
      other_language: string | null;
      text: string;
      confidence: number;
      targets: Target[];
      delay_ms: number;
    }
  | { type: "translation"; target: Target; text: string | null; delay_ms: number | null }
  | { type: "discard"; reason: string }
);

export type ServerMessage =
  | SegmentEvent
  | { type: "loading" }
  | { type: "ready"; session: string; received: number; resumed: boolean }
  | { type: "ack"; received: number; processed: number }
  | { type: "done" }
  | { type: "error"; code: string; message: string };

export function toPcm16(samples: Float32Array): Int16Array {
  const pcm = new Int16Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    pcm[i] = Math.max(-32768, Math.min(32767, Math.round(samples[i]! * 32768)));
  }
  return pcm;
}

/** One binary message: the number of its first sample, then the samples. */
export function encodeAudio(start: number, pcm: Int16Array): ArrayBuffer {
  const buffer = new ArrayBuffer(4 + pcm.length * 2);
  const view = new DataView(buffer);
  view.setUint32(0, start, true);
  for (let i = 0; i < pcm.length; i++) view.setInt16(4 + i * 2, pcm[i]!, true);
  return buffer;
}
