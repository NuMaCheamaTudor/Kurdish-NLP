import { LANGUAGE } from "../live/protocol";
import { Name, Section, Table, Value } from "./parts";

type Interval = [number, number];

interface TranslationScore {
  chrf: number;
  interval_95: Interval;
  bleu: number;
  sentences: number;
}

interface Spread {
  count: number;
  median: number;
  p95: number;
  max: number;
}

export interface SpeechResponse {
  candidates: {
    checkpoint: string;
    mean_wer: number;
    median_seconds: number;
    p95_seconds: number;
    peak_megabytes: number;
    file_megabytes: number;
    chosen: boolean;
  }[];
  recognition: { checkpoint: string; language: "en" | "ro"; wer: number; interval_95: Interval; recordings: number; chosen: boolean }[];
  translation: {
    source: "en" | "ro";
    target: "ckb" | "kmr";
    written: TranslationScore;
    live: TranslationScore | null;
    true_transcript: TranslationScore | null;
    live_minus_true_transcript: { difference: number; interval_95: Interval } | null;
  }[];
  streams: { language: "en" | "ro"; wer: number; interval_95: Interval; language_correct: number; without_text: number; recordings: number }[];
  latency: {
    chip: string;
    memory_gb: number;
    waits_seconds: Record<string, Spread>;
    limits: Record<string, number>;
    near_real_time: boolean;
    real_time_factor: Record<string, number>;
    cpu_mean: Record<string, number>;
    gpu_mean: Record<string, number>;
    gpu_idle: number;
    memory_max_mb: Record<string, number>;
  } | null;
  rated_by_people: false;
}

const WAITS: [string, string][] = [
  ["first_text", "First text, from the first word"],
  ["first_subtitle", "First subtitle, from the first word"],
  ["final_text", "Final text, after the last word"],
  ["final_subtitle", "Final subtitle, after the last word"],
];

const PRECISION: Record<string, string> = { q5_0: "5 bits", q5_1: "5 bits", q8_0: "8 bits" };

/** "whisper-large-v3-turbo-q5_0" becomes "Whisper large-v3-turbo, 5 bits". */
export function checkpointName(id: string): string {
  const [, size, precision] = /^whisper-(.*?)(?:-(q\d_\d))?$/.exec(id) ?? [null, id, undefined];
  return `Whisper ${size}, ${PRECISION[precision ?? ""] ?? "16 bits"}`;
}

const one = (value: number) => value.toFixed(1);

function Range({ value, interval }: { value: number; interval: Interval }) {
  return (
    <>
      {one(value)}
      <span className="block text-[11px] font-normal text-ink-3">
        {one(interval[0])} to {one(interval[1])}
      </span>
    </>
  );
}

export function SpeechStudy({ data }: { data: SpeechResponse }) {
  const systems = [...new Set(data.recognition.map((row) => row.checkpoint))];
  const { latency } = data;
  return (
    <>
      {systems.length > 0 && (
        <Section
          title="Live speech recognition"
          note="Word error rate on FLEURS test recordings, in percent. Lower is better. Read speech in quiet rooms: conversation and noise will be worse."
        >
          <Table caption="Word error rates" head={["System", "English", "Romanian"]}>
            {systems.map((id) => (
              <tr key={id} className="border-t border-line/70">
                <Name>{checkpointName(id)}</Name>
                {(["en", "ro"] as const).map((language) => {
                  const row = data.recognition.find((r) => r.checkpoint === id && r.language === language);
                  return (
                    <Value key={language} strong={row?.chosen}>
                      {row ? <Range value={row.wer} interval={row.interval_95} /> : "—"}
                    </Value>
                  );
                })}
              </tr>
            ))}
          </Table>
        </Section>
      )}
      {data.translation.length > 0 && (
        <Section
          title="Translation into Kurdish"
          note="chrF++ against one human translation (FLORES-200 devtest). Higher is better. No native speaker has rated these translations, so the scores do not show how usable the subtitles are."
        >
          <Table caption="Translation scores" head={["Direction", "Written text", "True transcript", "Live speech", "Live loses"]}>
            {data.translation.map((row) => (
              <tr key={`${row.source}-${row.target}`} className="border-t border-line/70">
                <Name>
                  {LANGUAGE[row.source].name} to {LANGUAGE[row.target].name}
                </Name>
                <Value strong>
                  <Range value={row.written.chrf} interval={row.written.interval_95} />
                </Value>
                <Value>{row.true_transcript ? <Range value={row.true_transcript.chrf} interval={row.true_transcript.interval_95} /> : "—"}</Value>
                <Value>{row.live ? <Range value={row.live.chrf} interval={row.live.interval_95} /> : "—"}</Value>
                <Value>{row.live_minus_true_transcript ? one(-row.live_minus_true_transcript.difference) : "—"}</Value>
              </tr>
            ))}
          </Table>
          <p className="mt-3 max-w-[80ch] text-[12.5px] text-ink-3">
            Written text covers all {data.translation[0]!.written.sentences.toLocaleString("en-US")} sentences. The other columns cover the{" "}
            {data.translation[0]!.live?.sentences ?? 0} sentences per language that were played as live speech.
          </p>
        </Section>
      )}
      {latency && (
        <Section
          title="Live latency"
          note={`Seconds, measured through the real server on ${latency.chip} with ${latency.memory_gb} GB of memory, with both dialects switched on. Other computers will differ.`}
        >
          <Table caption="Waiting times" head={["Wait", "Median", "95th percentile", "Longest"]}>
            {WAITS.map(([key, label]) => {
              const wait = latency.waits_seconds[key];
              return wait ? (
                <tr key={key} className="border-t border-line/70">
                  <Name>{label}</Name>
                  <Value strong>{one(wait.median)}</Value>
                  <Value>{one(wait.p95)}</Value>
                  <Value>{one(wait.max)}</Value>
                </tr>
              ) : null;
            })}
          </Table>
          <p className="mt-3 max-w-[80ch] text-[12.5px] text-ink-3">
            {latency.near_real_time
              ? "All limits for “near real time” that we set before measuring are met on this computer."
              : "Not all limits for “near real time” that we set before measuring are met, so we do not call the system that."}{" "}
            Computing takes {Object.values(latency.real_time_factor).map((x) => `${Math.round(x * 100)}%`).join(" and ")} of the length of the
            audio (English and Romanian). Memory of the server reaches {one(Math.max(...Object.values(latency.memory_max_mb)) / 1000)} GB.
          </p>
        </Section>
      )}
      {data.candidates.length > 0 && (
        <Section
          title="Speech checkpoints compared"
          note="Development data. Error rate: mean of English and Romanian. Seconds: one recording of 4 to 14 seconds on this computer."
        >
          <Table caption="Speech checkpoints" head={["Checkpoint", "Error rate", "Median seconds", "95th percentile", "Memory", "File"]}>
            {data.candidates.map((row) => (
              <tr key={row.checkpoint} className="border-t border-line/70">
                <Name>
                  {checkpointName(row.checkpoint)}
                  {row.chosen && <span className="text-ink-3"> · used</span>}
                </Name>
                <Value strong={row.chosen}>{one(row.mean_wer)}</Value>
                <Value>{row.median_seconds.toFixed(2)}</Value>
                <Value>{row.p95_seconds.toFixed(2)}</Value>
                <Value>{row.peak_megabytes.toLocaleString("en-US")} MB</Value>
                <Value>{row.file_megabytes.toLocaleString("en-US")} MB</Value>
              </tr>
            ))}
          </Table>
        </Section>
      )}
    </>
  );
}
