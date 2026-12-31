import { useCallback, useEffect, useRef, useState } from "react";

import { liveSocketUrl } from "../../lib/api";
import { AudioError, openMicrophone, readAudioFile, type Microphone } from "./audio";
import { LiveClient, type ConnectionState } from "./client";
import { SAMPLE_RATE, type Source, type Target } from "./protocol";
import { apply, EMPTY, settle, type Transcript } from "./transcript";

export type Phase = "idle" | "starting" | "running" | "paused" | "finishing" | "ended";

export const BARS = 160;
/** After this time the page says what it may be waiting for. */
const SLOW_START_MS = 2000;

interface Settings {
  source: Source;
  targets: Target[];
  aheadSeconds: number;
}

// The text survives a visit to another page of the Studio, but never a reload.
const memory: { transcript: Transcript } = { transcript: EMPTY };

export function forgetTranscript(): void {
  memory.transcript = EMPTY;
}

const peak = (samples: Float32Array) => samples.reduce((max, value) => Math.max(max, Math.abs(value)), 0);

/** Loudness of the whole file as a fixed number of bars. */
function outline(samples: Float32Array): number[] {
  const size = Math.max(1, Math.ceil(samples.length / BARS));
  return Array.from({ length: BARS }, (_, i) => peak(samples.subarray(i * size, (i + 1) * size)));
}

export function useLiveTranslation(settings: Settings) {
  const [phase, setPhase] = useState<Phase>("idle");
  const [connection, setConnection] = useState<ConnectionState | null>(null);
  const [transcript, setTranscript] = useState<Transcript>(memory.transcript);
  const [error, setError] = useState<string | null>(null);
  const [microphone, setMicrophone] = useState<string | null>(null);
  const [file, setFile] = useState<{ name: string; seconds: number; bars: number[] } | null>(null);
  const [processed, setProcessed] = useState(0);
  const levels = useRef<number[]>([]);
  const client = useRef<LiveClient | null>(null);
  const mic = useRef<Microphone | null>(null);
  const attempt = useRef(0); // Outdated asynchronous steps compare their number.

  useEffect(() => {
    memory.transcript = transcript;
  }, [transcript]);

  // The system's own permission question can stay hidden behind other windows.
  const [slowStart, setSlowStart] = useState(false);
  useEffect(() => {
    if (phase !== "starting") return;
    const timer = setTimeout(() => setSlowStart(true), SLOW_START_MS);
    return () => {
      clearTimeout(timer);
      setSlowStart(false);
    };
  }, [phase]);

  const releaseMicrophone = useCallback(() => {
    mic.current?.close();
    mic.current = null;
    setMicrophone(null);
  }, []);

  useEffect(
    () => () => {
      attempt.current += 1;
      mic.current?.close();
      client.current?.close();
      memory.transcript = settle(memory.transcript);
    },
    [],
  );

  const connect = useCallback(() => {
    levels.current = [];
    setTranscript(EMPTY);
    setProcessed(0);
    client.current = new LiveClient({
      url: liveSocketUrl(),
      source: settings.source,
      targets: settings.targets,
      aheadSeconds: settings.aheadSeconds,
      onEvent: (event) => setTranscript((state) => apply(state, event)),
      onProgress: (samples) => setProcessed(samples / SAMPLE_RATE),
      onState: (state, message) => {
        setConnection(state);
        if (state !== "done" && state !== "failed") return;
        client.current = null;
        releaseMicrophone();
        setTranscript(settle);
        setPhase("ended");
        if (message) setError(message);
      },
    });
    return client.current;
  }, [settings.source, settings.targets, settings.aheadSeconds, releaseMicrophone]);

  const begin = useCallback(() => {
    setError(null);
    setPhase("starting");
    attempt.current += 1;
    return attempt.current;
  }, []);

  const refuse = useCallback((reason: unknown, number: number) => {
    if (number !== attempt.current) return;
    setPhase(memory.transcript.segments.length ? "ended" : "idle");
    setError(reason instanceof AudioError ? reason.message : "Recording could not start.");
  }, []);

  const stop = useCallback(() => {
    releaseMicrophone();
    setPhase("finishing");
    client.current?.stop();
  }, [releaseMicrophone]);

  const start = useCallback(async () => {
    const number = begin();
    // Audio can arrive before the connection exists; it must not be lost.
    let sink: LiveClient | null = null;
    const early: Float32Array[] = [];
    try {
      const opened = await openMicrophone(
        (samples) => {
          levels.current.push(peak(samples));
          if (levels.current.length > 4000) levels.current.splice(0, 2000);
          if (sink) sink.push(samples);
          else early.push(samples);
        },
        () => {
          setError("The microphone was disconnected. Everything said until then is kept.");
          stop();
        },
      );
      if (number !== attempt.current) return opened.close();
      mic.current = opened;
      setMicrophone(opened.label || "Microphone");
      setFile(null);
      sink = connect();
      for (const samples of early) sink.push(samples);
      setPhase("running");
    } catch (reason) {
      refuse(reason, number);
    }
  }, [begin, connect, refuse, stop]);

  const openFile = useCallback(
    async (chosen: File) => {
      const number = begin();
      try {
        const samples = await readAudioFile(chosen);
        if (number !== attempt.current) return;
        setFile({ name: chosen.name, seconds: samples.length / SAMPLE_RATE, bars: outline(samples) });
        const target = connect();
        setPhase("finishing");
        target.push(samples);
        target.stop();
      } catch (reason) {
        refuse(reason, number);
      }
    },
    [begin, connect, refuse],
  );

  const pause = useCallback(() => {
    setPhase("paused");
    void mic.current?.pause();
    client.current?.pause();
  }, []);

  const resume = useCallback(() => {
    setPhase("running");
    void mic.current?.resume();
  }, []);

  /** Stop waiting for the microphone or for results. What is finished stays. */
  const cancel = useCallback(() => {
    attempt.current += 1;
    client.current?.close();
    client.current = null;
    releaseMicrophone();
    setConnection(null);
    setTranscript(settle);
    setPhase(memory.transcript.segments.length ? "ended" : "idle");
  }, [releaseMicrophone]);

  const configure = useCallback((change: { source?: Source; targets?: Target[] }) => {
    client.current?.configure(change);
  }, []);

  return {
    phase, slowStart, connection, transcript, error, microphone, file, processed, levels,
    start, stop, pause, resume, cancel, openFile, configure,
  };
}

export type LiveTranslation = ReturnType<typeof useLiveTranslation>;
