import type { ServerMessage } from "../features/live/protocol";

/** A WebSocket whose server side is the test. */
export class FakeSocket {
  static all: FakeSocket[] = [];
  static get last(): FakeSocket {
    return FakeSocket.all.at(-1)!;
  }

  onopen: (() => void) | null = null;
  onmessage: ((event: { data: string }) => void) | null = null;
  onclose: (() => void) | null = null;
  readonly sent: (Record<string, unknown> | { start: number; samples: number })[] = [];
  closed = false;

  constructor(readonly url: string) {
    FakeSocket.all.push(this);
  }

  send(data: string | ArrayBuffer): void {
    if (typeof data === "string") this.sent.push(JSON.parse(data) as Record<string, unknown>);
    else this.sent.push({ start: new DataView(data).getUint32(0, true), samples: (data.byteLength - 4) / 2 });
  }

  close(): void {
    this.closed = true;
  }

  open(): void {
    this.onopen?.();
  }

  say(...messages: ServerMessage[]): void {
    for (const message of messages) this.onmessage?.({ data: JSON.stringify(message) });
  }

  drop(): void {
    this.onclose?.();
  }

  get audio(): { start: number; samples: number }[] {
    return this.sent.filter((m): m is { start: number; samples: number } => "samples" in m);
  }

  kinds(): unknown[] {
    return this.sent.map((m) => ("samples" in m ? "audio" : (m as { type?: unknown }).type));
  }
}

export const finalEvent = (seq: number, segment: number, start: number, end: number, text = "Hello there.") => ({
  type: "final" as const,
  seq,
  segment,
  start,
  end,
  language: "en" as const,
  language_source: "detected" as const,
  other_language: null,
  text,
  confidence: 0.9,
  targets: ["ckb" as const],
  delay_ms: 900,
});
