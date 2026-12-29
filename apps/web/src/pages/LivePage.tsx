import { Mic, Pause, Play, Square, TriangleAlert, Upload } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { Button } from "../components/Button";
import { SelectField } from "../components/SelectField";
import { StatusBadge } from "../components/StatusBadge";
import { LANGUAGE, type LiveStatus, type Source, type Target } from "../features/live/protocol";
import { exportTrack, MIME, type SubtitleFormat, type Track } from "../features/live/subtitles";
import { SubtitleStage } from "../features/live/SubtitleStage";
import { TranscriptList } from "../features/live/TranscriptList";
import type { Segment } from "../features/live/transcript";
import { useLiveTranslation, type LiveTranslation } from "../features/live/useLiveTranslation";
import { Waveform } from "../features/live/Waveform";
import { useLatestRequest } from "../hooks/useLatestRequest";
import { useStoredState } from "../hooks/useStoredState";
import { api } from "../lib/api";
import { cx } from "../lib/cx";
import { download } from "../lib/export";

type TargetChoice = Target | "both";

const isSource = (value: unknown) => value === "auto" || value === "en" || value === "ro";
const isChoice = (value: unknown) => value === "ckb" || value === "kmr" || value === "both";
const TARGETS: Record<TargetChoice, Target[]> = { ckb: ["ckb"], kmr: ["kmr"], both: ["ckb", "kmr"] };

export function LivePage() {
  const status = useLatestRequest<LiveStatus>();
  const { run } = status;
  const load = useCallback(() => void run((signal) => api.live(signal)), [run]);
  useEffect(load, [load]);

  const [source, setSource] = useStoredState<Source>("knlp.live.source", "auto", { valid: isSource });
  const [choice, setChoice] = useStoredState<TargetChoice>("knlp.live.targets", "ckb", { valid: isChoice });
  const targets = TARGETS[choice];
  const live = useLiveTranslation({ source, targets, aheadSeconds: status.data?.max_ahead_seconds ?? 30 });
  const { phase, transcript } = live;
  const ready = status.data?.available ?? false;
  const problem = status.data?.reason ?? (status.status === "error" ? status.error?.message : null);

  return (
    <div>
      <div className="mb-6">
        <h1 className="text-[22px] leading-tight font-semibold tracking-[-0.02em]">Live Translator</h1>
        <p className="mt-1 max-w-[72ch] text-[14px] text-ink-3">
          Speak Romanian or English and read Kurdish subtitles. Everything runs on this computer, and no audio is stored.
        </p>
      </div>

      {problem && (
        <div role="alert" className="mb-4 rounded-xl border border-line bg-surface p-5 shadow-card">
          <p className="text-[14px] font-medium">Live translation is not available</p>
          <p className="mt-1 text-[13.5px] text-ink-2">{problem}</p>
          <Button size="sm" className="mt-4" onClick={load}>
            Check again
          </Button>
        </div>
      )}

      <div className="rounded-xl border border-line bg-surface shadow-card">
        <div className="flex flex-wrap items-center gap-2 border-b border-line p-3">
          <Controls live={live} ready={ready} />
          <div className="flex flex-wrap items-center gap-2 sm:ml-auto">
            <SelectField
              label="Spoken"
              value={source}
              options={[
                { value: "auto", label: "Detect language" },
                { value: "en", label: "English" },
                { value: "ro", label: "Romanian" },
              ]}
              onChange={(value) => {
                setSource(value as Source);
                live.configure({ source: value as Source });
              }}
            />
            <SelectField
              label="Subtitles"
              value={choice}
              options={[
                { value: "ckb", label: "Sorani" },
                { value: "kmr", label: "Kurmanji" },
                { value: "both", label: "Sorani and Kurmanji" },
              ]}
              onChange={(value) => {
                setChoice(value as TargetChoice);
                live.configure({ targets: TARGETS[value as TargetChoice] });
              }}
            />
          </div>
        </div>
        <SignalRow live={live} />
      </div>

      {live.error && (
        <p role="alert" className="mt-4 flex items-start gap-2 rounded-lg border border-danger-line bg-danger-soft px-3 py-2.5 text-[13.5px] text-danger">
          <TriangleAlert aria-hidden className="mt-0.5 size-4 shrink-0" />
          {live.error}
        </p>
      )}

      <div className="mt-4">
        <SubtitleStage
          segments={transcript.segments}
          targets={targets}
          hint={phase === "running" ? "Listening. Subtitles appear here as you speak." : "Subtitles appear here."}
        />
      </div>

      <section aria-labelledby="transcript-heading" className="mt-8">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <h2 id="transcript-heading" className="text-[15px] font-semibold tracking-[-0.01em]">
            Transcript
          </h2>
          <ExportControls segments={transcript.segments} />
        </div>
        {transcript.segments.length ? (
          <div className="overflow-hidden rounded-xl border border-line bg-surface shadow-card">
            <TranscriptList segments={transcript.segments} targets={targets} />
          </div>
        ) : (
          <p className="text-[13.5px] text-ink-3">
            {phase === "ended" ? "No speech was recognized." : "Finished sentences are listed here and can be exported."}
          </p>
        )}
      </section>

      {status.data && <Notes status={status.data} />}
    </div>
  );
}

function Controls({ live, ready }: { live: LiveTranslation; ready: boolean }) {
  const inputRef = useRef<HTMLInputElement>(null);
  const { phase } = live;
  if (phase === "running" || phase === "paused") {
    return (
      <>
        {phase === "running" ? (
          <Button onClick={live.pause}>
            <Pause aria-hidden className="size-3.5" />
            Pause
          </Button>
        ) : (
          <Button variant="primary" onClick={live.resume}>
            <Play aria-hidden className="size-3.5" />
            Resume
          </Button>
        )}
        <Button onClick={live.stop}>
          <Square aria-hidden className="size-3" />
          Stop
        </Button>
      </>
    );
  }
  if (phase === "finishing") {
    return <Button onClick={live.cancel}>Cancel</Button>;
  }
  const blocked = !ready || phase === "starting";
  return (
    <>
      <Button variant="primary" disabled={blocked} onClick={() => void live.start()}>
        <Mic aria-hidden className="size-3.5" />
        Start microphone
      </Button>
      <Button disabled={blocked} onClick={() => inputRef.current?.click()}>
        <Upload aria-hidden className="size-3.5" />
        Open audio file
      </Button>
      {live.slowStart && <Button onClick={live.cancel}>Cancel</Button>}
      <input
        ref={inputRef}
        type="file"
        accept="audio/*,video/mp4,video/webm"
        aria-label="Audio file"
        className="hidden"
        onChange={(event) => {
          const file = event.target.files?.[0];
          event.target.value = ""; // The same file can be chosen again.
          if (file) void live.openFile(file);
        }}
      />
    </>
  );
}

function stateText(live: LiveTranslation): { tone: "ready" | "muted"; text: string } {
  const { phase, connection, transcript, file } = live;
  if (phase === "idle") return { tone: "muted", text: "Microphone off" };
  if (phase === "ended") return { tone: "muted", text: "Finished. Microphone off" };
  if (phase === "starting") return { tone: "muted", text: "Waiting for the microphone or file" };
  if (connection === "reconnecting") return { tone: "muted", text: "Connection lost. Reconnecting, your audio is kept" };
  if (connection === "loading") return { tone: "muted", text: "Loading the speech models. You can already speak" };
  if (connection === "connecting") return { tone: "muted", text: "Connecting" };
  if (phase === "paused") return { tone: "muted", text: "Paused. Microphone muted" };
  if (phase === "finishing") return { tone: "ready", text: file ? "Translating the file" : "Finishing the last sentences" };
  return { tone: "ready", text: transcript.speaking ? "Speech detected" : "Listening" };
}

function SignalRow({ live }: { live: LiveTranslation }) {
  const { tone, text } = stateText(live);
  const { file, processed, phase } = live;
  const done = phase === "ended" && !live.error;
  return (
    <div className="grid items-center gap-x-6 gap-y-2 px-4 py-3 sm:grid-cols-[minmax(0,17rem)_minmax(0,1fr)]">
      <div className="min-w-0" role="status">
        <StatusBadge tone={tone}>{text}</StatusBadge>
        <p className={cx("mt-0.5 text-[12px] text-ink-3", !live.slowStart && "truncate")}>
          {file
            ? `${file.name} · ${Math.round(done ? file.seconds : Math.min(processed, file.seconds))} of ${Math.round(file.seconds)} s`
            : (live.microphone ??
              (live.slowStart
                ? "No answer yet. Look for a permission question from the browser or the system."
                : "Your browser asks for permission when you start."))}
        </p>
      </div>
      <Waveform
        levels={live.levels}
        active={phase === "running"}
        bars={file?.bars}
        progress={file ? (done ? 1 : processed / file.seconds) : 0}
      />
    </div>
  );
}

function ExportControls({ segments }: { segments: Segment[] }) {
  const finals = useMemo(() => segments.filter((s) => s.final), [segments]);
  const [wanted, setTrack] = useState<Track>("all");
  const present = (["ckb", "kmr"] as const).filter((t) => finals.some((s) => s.translations[t]?.text));
  const track = wanted === "ckb" || wanted === "kmr" ? (present.includes(wanted) ? wanted : "all") : wanted;
  if (!finals.length) return null;
  const save = (format: SubtitleFormat) =>
    download(`subtitles-${track}.${format}`, MIME[format], exportTrack(finals, track, format));
  return (
    <div className="flex flex-wrap items-center gap-2">
      <SelectField
        label="Export"
        value={track}
        options={[
          { value: "all", label: "All languages" },
          { value: "source", label: "Spoken text" },
          ...present.map((t) => ({ value: t, label: LANGUAGE[t].name })),
        ]}
        onChange={(value) => setTrack(value as Track)}
      />
      {(["srt", "vtt", "txt"] as const).map((format) => (
        <Button key={format} aria-label={`Export ${{ srt: "SRT", vtt: "WebVTT", txt: "TXT" }[format]}`} onClick={() => save(format)}>
          {{ srt: "SRT", vtt: "WebVTT", txt: "TXT" }[format]}
        </Button>
      ))}
    </div>
  );
}

function Notes({ status }: { status: LiveStatus }) {
  const restricted = status.models.filter((model) => !model.commercial_use);
  return (
    <section aria-label="About the models" className="mt-8 border-t border-line pt-4 text-[12.5px] leading-relaxed text-ink-3">
      <p className="max-w-[80ch]">
        Subtitles come from machine translation and contain mistakes, also serious ones. No native speaker has checked them.
        {restricted.length > 0 && (
          <span className="font-medium text-ink-2">
            {" "}
            The translation model may only be used non-commercially ({restricted[0]!.license}).
          </span>
        )}
      </p>
      {status.models.length > 0 && (
        <ul className={cx("mt-2 space-y-0.5")}>
          {status.models.map((model) => (
            <li key={model.id}>
              {model.role}:{" "}
              <a href={model.url} target="_blank" rel="noreferrer" className="rounded-sm text-ink-2 underline decoration-line-strong underline-offset-2 hover:text-ink">
                {model.title}
              </a>
              , {model.publisher}, {model.license}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
