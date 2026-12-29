import { SAMPLE_RATE } from "./protocol";
import workletUrl from "./recorder.worklet.js?url";

/** A problem with the microphone or a file, in words for the user. */
export class AudioError extends Error {
  constructor(
    readonly code: "denied" | "missing" | "busy" | "insecure" | "unsupported" | "file",
    message: string,
  ) {
    super(message);
    this.name = "AudioError";
  }
}

export function microphoneError(error: unknown): AudioError {
  const name = error instanceof DOMException || error instanceof Error ? error.name : "";
  if (name === "NotAllowedError" || name === "SecurityError") {
    return new AudioError(
      "denied",
      "The browser may not use the microphone. Allow it in the site settings next to the address, then start again.",
    );
  }
  if (name === "NotFoundError" || name === "OverconstrainedError") {
    return new AudioError("missing", "No microphone was found. Connect one, then start again.");
  }
  if (name === "NotReadableError" || name === "AbortError") {
    return new AudioError("busy", "The microphone does not respond. Another program may be using it.");
  }
  return new AudioError("unsupported", "This browser cannot record from the microphone.");
}

/**
 * Converts to 16 kHz with a windowed-sinc low-pass filter.
 *
 * Browsers normally do this for us. Firefox refuses to connect a microphone to an
 * audio context with another rate, so there the context keeps the device's rate.
 */
export class Resampler {
  private readonly step: number;
  private readonly half: number;
  private buffer = new Float32Array(0);
  private position: number; // Of the next output sample in the buffer.

  constructor(from: number, to = SAMPLE_RATE) {
    this.step = from / to;
    this.half = Math.ceil(16 * Math.max(1, this.step));
    this.buffer = new Float32Array(this.half);
    this.position = this.half;
  }

  push(input: Float32Array): Float32Array {
    if (this.step === 1) return input;
    const joined = new Float32Array(this.buffer.length + input.length);
    joined.set(this.buffer);
    joined.set(input, this.buffer.length);
    const output: number[] = [];
    const cutoff = Math.min(1, 1 / this.step) * 0.95;
    while (this.position + this.half < joined.length) {
      const middle = Math.floor(this.position);
      let sum = 0;
      for (let i = middle - this.half + 1; i <= middle + this.half; i++) {
        const x = i - this.position;
        const angle = Math.PI * x * cutoff;
        const sinc = Math.abs(angle) < 1e-9 ? 1 : Math.sin(angle) / angle;
        const window = 0.5 + 0.5 * Math.cos((Math.PI * x) / (this.half + 1));
        sum += joined[i]! * sinc * window * cutoff;
      }
      output.push(sum);
      this.position += this.step;
    }
    const drop = Math.max(0, Math.floor(this.position) - this.half);
    this.buffer = joined.slice(drop);
    this.position -= drop;
    return Float32Array.from(output);
  }
}

export interface Microphone {
  label: string;
  pause: () => Promise<void>;
  resume: () => Promise<void>;
  close: () => void;
}

export async function openMicrophone(
  onAudio: (samples: Float32Array) => void,
  onLost: () => void,
): Promise<Microphone> {
  if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
    throw new AudioError(
      "insecure",
      "Browsers allow the microphone only on https pages and on localhost. Open the Studio at http://localhost:5173.",
    );
  }
  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: true },
    });
  } catch (error) {
    console.warn("The microphone could not be opened:", error);
    throw microphoneError(error);
  }
  let context: AudioContext | undefined;
  const close = () => {
    for (const track of stream.getTracks()) track.stop();
    if (context && context.state !== "closed") void context.close();
  };
  try {
    let input: MediaStreamAudioSourceNode;
    context = new AudioContext({ sampleRate: SAMPLE_RATE });
    try {
      input = context.createMediaStreamSource(stream);
    } catch {
      void context.close();
      context = new AudioContext();
      input = context.createMediaStreamSource(stream);
    }
    await context.audioWorklet.addModule(workletUrl);
    const recorder = new AudioWorkletNode(context, "recorder", { numberOfOutputs: 1 });
    const resampler = new Resampler(context.sampleRate);
    recorder.port.onmessage = (event: MessageEvent<Float32Array>) => onAudio(resampler.push(event.data));
    // Some browsers only run nodes that lead to the speakers. The recorder is silent.
    input.connect(recorder).connect(context.destination);
    await context.resume();
  } catch (error) {
    console.warn("Recording could not start:", error);
    close();
    throw new AudioError("unsupported", "This browser cannot record from the microphone.");
  }
  const track = stream.getAudioTracks()[0]!;
  track.addEventListener("ended", onLost); // Unplugged, or permission withdrawn.
  const running = context;
  return {
    label: track.label,
    pause: async () => {
      track.enabled = false;
      await running.suspend();
    },
    resume: async () => {
      track.enabled = true;
      await running.resume();
    },
    close: () => {
      track.removeEventListener("ended", onLost);
      close();
    },
  };
}

export const MAX_FILE_BYTES = 300 * 1024 * 1024;
export const MAX_FILE_MINUTES = 60;

/** Decodes a file in the browser. The file itself is never uploaded. */
export async function readAudioFile(file: File): Promise<Float32Array> {
  if (file.size > MAX_FILE_BYTES) throw new AudioError("file", "The file is larger than 300 MB.");
  let decoded: AudioBuffer;
  try {
    decoded = await new OfflineAudioContext(1, 1, SAMPLE_RATE).decodeAudioData(await file.arrayBuffer());
  } catch {
    throw new AudioError("file", "The browser cannot read this file. Try WAV, MP3, M4A or OGG.");
  }
  if (decoded.duration > MAX_FILE_MINUTES * 60) {
    throw new AudioError("file", `The recording is longer than ${MAX_FILE_MINUTES} minutes.`);
  }
  const mono = new Float32Array(decoded.length);
  for (let channel = 0; channel < decoded.numberOfChannels; channel++) {
    const data = decoded.getChannelData(channel);
    for (let i = 0; i < mono.length; i++) mono[i]! += data[i]! / decoded.numberOfChannels;
  }
  return mono;
}
