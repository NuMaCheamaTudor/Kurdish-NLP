import { afterEach, beforeEach, expect, test, vi } from "vitest";

import { FakeSocket, finalEvent } from "../../test/fakeSocket";
import { LiveClient, type PlacedEvent } from "./client";

const second = () => new Float32Array(16000);

function setup(aheadSeconds = 30) {
  const events: PlacedEvent[] = [];
  const states: string[] = [];
  const client = new LiveClient({
    url: "ws://test",
    source: "auto",
    targets: ["ckb"],
    aheadSeconds,
    onEvent: (event) => events.push(event),
    onState: (state, message) => states.push(message ? `${state}: ${message}` : state),
    open: (url) => new FakeSocket(url) as unknown as WebSocket,
  });
  return { client, events, states };
}

const ready = (session = "a", received = 0, resumed = false) => ({ type: "ready" as const, session, received, resumed });

beforeEach(() => {
  FakeSocket.all = [];
  vi.useFakeTimers();
});
afterEach(() => vi.useRealTimers());

test("audio spoken before the server is ready is kept and sent in order", () => {
  const { client } = setup();
  client.push(second());
  FakeSocket.last.open();
  expect(FakeSocket.last.kinds()).toEqual(["start"]);
  FakeSocket.last.say({ type: "loading" }, ready());
  expect(FakeSocket.last.audio.map((a) => a.start)).toEqual(Array.from({ length: 10 }, (_, i) => i * 1600));
});

test("a fast source waits for the server", () => {
  const { client } = setup(2);
  FakeSocket.last.open();
  FakeSocket.last.say(ready());
  for (let i = 0; i < 5; i++) client.push(second());
  expect(FakeSocket.last.audio).toHaveLength(20);
  client.stop();
  expect(FakeSocket.last.kinds()).not.toContain("stop");
  FakeSocket.last.say({ type: "ack", received: 32000, processed: 32000 });
  expect(FakeSocket.last.audio).toHaveLength(40);
  FakeSocket.last.say({ type: "ack", received: 64000, processed: 64000 });
  expect(FakeSocket.last.audio).toHaveLength(50);
  expect(FakeSocket.last.kinds().at(-1)).toBe("stop");
  FakeSocket.last.say({ type: "ack", received: 80000, processed: 80000 });
  expect(FakeSocket.last.kinds().filter((k) => k === "stop")).toHaveLength(1);
});

test("the last piece of audio is sent before pause and stop", () => {
  const { client } = setup();
  FakeSocket.last.open();
  FakeSocket.last.say(ready());
  client.push(new Float32Array(700));
  expect(FakeSocket.last.audio).toHaveLength(0);
  client.pause();
  expect(FakeSocket.last.kinds()).toEqual(["start", "audio", "pause"]);
  client.push(new Float32Array(100));
  client.stop();
  expect(FakeSocket.last.audio.at(-1)).toEqual({ start: 700, samples: 100 });
  expect(FakeSocket.last.kinds().at(-1)).toBe("stop");
});

test("a lost connection resumes the session and repeats unconfirmed audio only", () => {
  const { client, events, states } = setup();
  FakeSocket.last.open();
  FakeSocket.last.say(ready("a"));
  client.push(second());
  FakeSocket.last.say(finalEvent(4, 1, 0, 6400), { type: "ack", received: 16000, processed: 6400 });
  FakeSocket.last.drop();
  client.push(second()); // Spoken while disconnected.
  expect(states.at(-1)).toBe("reconnecting");
  vi.advanceTimersByTime(300);
  FakeSocket.last.open();
  expect(FakeSocket.last.sent[0]).toMatchObject({ type: "start", resume: { session: "a", seq: 4 } });
  FakeSocket.last.say(ready("a", 16000, true), finalEvent(4, 1, 0, 6400), finalEvent(5, 2, 6400, 16000));
  expect(FakeSocket.last.audio[0]!.start).toBe(16000);
  expect(events.map((e) => e.event.seq)).toEqual([4, 5]);
  expect(states.at(-1)).toBe("live");
});

test("a server that forgot the session gets the unfinished audio once, on the same timeline", () => {
  const { client, events } = setup();
  FakeSocket.last.open();
  FakeSocket.last.say(ready("a"));
  client.push(second());
  // The final text arrived, but not the confirmation behind it.
  FakeSocket.last.say(finalEvent(7, 3, 0, 8000));
  FakeSocket.last.drop();
  vi.advanceTimersByTime(300);
  FakeSocket.last.open();
  FakeSocket.last.say({ type: "error", code: "unknown_session", message: "gone" });
  FakeSocket.last.drop();
  vi.advanceTimersByTime(600);
  FakeSocket.last.open();
  expect(FakeSocket.last.sent[0]).not.toHaveProperty("resume");
  FakeSocket.last.say(ready("b"));
  expect(FakeSocket.last.audio.map((a) => a.start)).toEqual([0, 1600, 3200, 4800, 6400]);
  FakeSocket.last.say(finalEvent(1, 1, 0, 8000));
  expect(events.at(-1)).toMatchObject({ epoch: 1, offset: 8000 });
});

test("it gives up after a minute and says why", () => {
  const { states } = setup();
  for (let i = 0; i < 40 && !states.at(-1)!.startsWith("failed"); i++) {
    FakeSocket.last.drop();
    vi.advanceTimersByTime(4000);
  }
  expect(states.at(-1)).toMatch(/^failed: The connection/);
  const count = FakeSocket.all.length;
  vi.advanceTimersByTime(60_000);
  expect(FakeSocket.all).toHaveLength(count);
});

test("a refusal by the server is final", () => {
  const { states } = setup();
  FakeSocket.last.open();
  FakeSocket.last.say({ type: "error", code: "busy", message: "Others are using it." });
  FakeSocket.last.drop();
  vi.advanceTimersByTime(10_000);
  expect(states.at(-1)).toBe("failed: Others are using it.");
  expect(FakeSocket.all).toHaveLength(1);
});

test("done ends the session and later settings are ignored", () => {
  const { client, states } = setup();
  FakeSocket.last.open();
  FakeSocket.last.say(ready());
  client.stop();
  FakeSocket.last.say({ type: "done" });
  FakeSocket.last.drop();
  client.push(second());
  client.configure({ source: "ro" });
  expect(states).toEqual(["connecting", "live", "finishing", "done"]);
  expect(FakeSocket.last.kinds()).toEqual(["start", "stop"]);
});
