import { encodeAudio, SAMPLE_RATE, toPcm16, type SegmentEvent, type ServerMessage, type Source, type Target } from "./protocol";

export type ConnectionState = "connecting" | "loading" | "live" | "reconnecting" | "finishing" | "done" | "failed";

/** An event of one server session. `offset` turns its sample numbers into ours. */
export interface PlacedEvent {
  epoch: number;
  offset: number;
  event: SegmentEvent;
}

interface Options {
  url: string;
  source: Source;
  targets: Target[];
  aheadSeconds?: number;
  onEvent: (event: PlacedEvent) => void;
  onState: (state: ConnectionState, message?: string) => void;
  /** Samples that the server has finished with, on our timeline. */
  onProgress?: (processed: number) => void;
  open?: (url: string) => WebSocket;
}

const CHUNK = SAMPLE_RATE / 10;
const RETRY_MS = [250, 500, 1000, 2000, 4000];
const GIVE_UP_MS = 60_000;
// Errors that a new attempt cannot repair.
const NOT_CONNECTED = "The connection to the server was lost.";

/**
 * Sends audio and survives lost connections.
 *
 * Audio stays here until the server has finished with it. After a reconnection the
 * same session goes on and unconfirmed audio is sent again; the server ignores what
 * it already has. If the server has forgotten the session, a new one starts after the
 * last finished segment, so nothing appears twice.
 */
export class LiveClient {
  private socket: WebSocket | null = null;
  private chunks: { start: number; pcm: Int16Array }[] = [];
  private rest = new Float32Array(0);
  private next = 0; // Our number of the next sample to be captured.
  private sent = 0; // Everything before this is with the server.
  private processed = 0;
  private finishedUntil = 0; // End of the last final segment.
  private offset = 0;
  private epoch = 0;
  private session: string | null = null;
  private seq = 0;
  private ready = false;
  private pausing = false;
  private stopping = false;
  private over = false;
  private attempts = 0;
  private lostAt = 0;
  private timer: ReturnType<typeof setTimeout> | undefined;

  constructor(private readonly options: Options) {
    options.onState("connecting");
    this.connect();
  }

  // Input ----------------------------------------------------------------------

  push(samples: Float32Array): void {
    if (this.over || this.stopping) return;
    const joined = new Float32Array(this.rest.length + samples.length);
    joined.set(this.rest);
    joined.set(samples, this.rest.length);
    let at = 0;
    for (; at + CHUNK <= joined.length; at += CHUNK) this.queue(joined.subarray(at, at + CHUNK));
    this.rest = joined.slice(at);
    this.flush();
  }

  configure(settings: { source?: Source; targets?: Target[] }): void {
    Object.assign(this.options, settings);
    if (this.ready && !this.stopping) this.send({ type: "configure", ...settings });
  }

  /** End the current sentence. More audio may follow. */
  pause(): void {
    this.empty();
    this.pausing = true;
    this.flush();
  }

  /** No more audio. The state becomes "done" when all results are here. */
  stop(): void {
    if (this.over || this.stopping) return;
    this.empty();
    this.stopping = true;
    if (this.ready) this.options.onState("finishing");
    this.flush();
  }

  /** Leave at once, without waiting for results. */
  close(): void {
    this.over = true;
    clearTimeout(this.timer);
    this.socket?.close();
  }

  private queue(samples: Float32Array): void {
    this.chunks.push({ start: this.next, pcm: toPcm16(samples) });
    this.next += samples.length;
  }

  private empty(): void {
    if (this.rest.length) this.queue(this.rest);
    this.rest = new Float32Array(0);
  }

  // Output ---------------------------------------------------------------------

  private send(message: object): void {
    this.socket?.send(JSON.stringify(message));
  }

  private flush(): void {
    if (!this.ready || !this.socket) return;
    const limit = this.processed + (this.options.aheadSeconds ?? 30) * SAMPLE_RATE;
    for (const { start, pcm } of this.chunks) {
      if (start < this.sent) continue;
      if (start + pcm.length > limit) return; // The server confirms progress first.
      this.socket.send(encodeAudio(start - this.offset, pcm));
      this.sent = start + pcm.length;
    }
    if (this.stopping) {
      this.send({ type: "stop" });
    } else if (this.pausing) {
      this.pausing = false;
      this.send({ type: "pause" });
    }
  }

  // Connection -----------------------------------------------------------------

  private connect(): void {
    const socket = (this.options.open ?? ((url) => new WebSocket(url)))(this.options.url);
    this.socket = socket;
    socket.onopen = () => {
      const { source, targets } = this.options;
      const resume = this.session ? { resume: { session: this.session, seq: this.seq } } : {};
      this.send({ type: "start", source, targets, ...resume });
    };
    socket.onmessage = (message) => {
      if (socket === this.socket && !this.over) this.receive(JSON.parse(String(message.data)) as ServerMessage);
    };
    socket.onclose = () => {
      if (socket === this.socket && !this.over) this.lost();
    };
  }

  private lost(): void {
    this.ready = false;
    this.socket = null;
    if (!this.attempts) this.lostAt = Date.now();
    if (Date.now() - this.lostAt > GIVE_UP_MS) return this.end("failed", NOT_CONNECTED);
    this.options.onState("reconnecting");
    const wait = RETRY_MS[Math.min(this.attempts, RETRY_MS.length - 1)]!;
    this.attempts += 1;
    this.timer = setTimeout(() => this.connect(), wait);
  }

  private end(state: "done" | "failed", message?: string): void {
    this.over = true;
    this.ready = false;
    this.socket?.close();
    this.chunks = [];
    this.options.onState(state, message);
  }

  private receive(message: ServerMessage): void {
    switch (message.type) {
      case "loading":
        return this.options.onState("loading");
      case "ready":
        return this.start(message);
      case "ack":
        this.processed = Math.max(this.processed, message.processed + this.offset);
        this.chunks = this.chunks.filter((c) => c.start + c.pcm.length > this.processed);
        this.options.onProgress?.(this.processed);
        return this.stopping ? this.continueStopping() : this.flush();
      case "done":
        return this.end("done");
      case "error":
        if (message.code === "unknown_session" && this.session) return this.restart();
        return this.end("failed", message.message);
      default:
        if (message.seq <= this.seq) return;
        this.seq = message.seq;
        if (message.type === "final") this.finishedUntil = message.end + this.offset;
        this.options.onEvent({ epoch: this.epoch, offset: this.offset, event: message });
    }
  }

  private start(message: { session: string; received: number }): void {
    const resumed = this.session !== null;
    this.session = message.session;
    this.sent = message.received + this.offset;
    this.ready = true;
    this.attempts = 0;
    // The settings may have changed while the connection was down.
    if (resumed) this.send({ type: "configure", source: this.options.source, targets: this.options.targets });
    this.options.onState(this.stopping ? "finishing" : "live");
    this.flush();
  }

  /** "stop" is sent once, after the last audio. */
  private continueStopping(): void {
    if (this.chunks.some((c) => c.start >= this.sent)) this.flush();
  }

  /** The server lost the session: go on in a new one behind the last final text. */
  private restart(): void {
    const from = Math.max(this.processed, this.finishedUntil);
    this.chunks = this.chunks.filter((c) => c.start >= from);
    this.offset = this.chunks[0]?.start ?? this.next;
    this.session = null;
    this.seq = 0;
    this.epoch += 1;
    this.processed = this.sent = this.offset;
    if (this.stopping && !this.chunks.length) this.end("done");
    // Otherwise the server closes this connection, and the next one starts afresh.
  }
}
