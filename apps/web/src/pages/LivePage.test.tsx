import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, expect, test, vi } from "vitest";

import { AudioError } from "../features/live/audio";
import type { LiveStatus, SegmentEvent } from "../features/live/protocol";
import { forgetTranscript } from "../features/live/useLiveTranslation";
import { FakeSocket, finalEvent } from "../test/fakeSocket";
import { mockApi } from "../test/mockApi";
import { LivePage } from "./LivePage";

const microphone = vi.hoisted(() => ({
  open: vi.fn(),
  audio: null as null | ((samples: Float32Array) => void),
  lost: null as null | (() => void),
  close: vi.fn(),
}));

vi.mock("../features/live/audio", async (original) => ({
  ...(await original<typeof import("../features/live/audio")>()),
  openMicrophone: microphone.open,
  readAudioFile: vi.fn(async () => new Float32Array(32000)),
}));

const status: LiveStatus = {
  available: true,
  reason: null,
  loaded: true,
  models: [
    { role: "Translation", id: "nllb", title: "NLLB-200", license: "CC-BY-NC-4.0", commercial_use: false, publisher: "Meta AI", url: "https://example.org", megabytes: 600 },
  ],
  sources: [],
  targets: [],
  sample_rate: 16000,
  max_chunk_samples: 32000,
  max_ahead_seconds: 30,
  max_sessions: 2,
  stores_audio: false,
};

const user = userEvent.setup();
const say = (...events: Parameters<FakeSocket["say"]>) => act(() => FakeSocket.last.say(...events));

async function startSpeaking() {
  await user.click(await screen.findByRole("button", { name: "Start microphone" }));
  await screen.findByRole("button", { name: "Pause" });
  act(() => FakeSocket.last.open());
  say({ type: "ready", session: "a", received: 0, resumed: false });
}

beforeEach(() => {
  forgetTranscript();
  FakeSocket.all = [];
  vi.stubGlobal("WebSocket", FakeSocket);
  microphone.close.mockClear();
  microphone.open.mockReset().mockImplementation(async (audio, lost) => {
    microphone.audio = audio;
    microphone.lost = lost;
    return { label: "Test microphone", pause: async () => {}, resume: async () => {}, close: microphone.close };
  });
});

test("speaks to the server and shows partial, then final text with its direction", async () => {
  mockApi({ "GET /api/v1/live": () => ({ body: status }) });
  render(<LivePage />);
  await startSpeaking();
  expect(FakeSocket.last.url).toMatch(/^ws:.*\/api\/v1\/live\/ws$/);
  expect(screen.getByText("Test microphone")).toBeVisible();

  say(
    { type: "partial", seq: 1, segment: 1, revision: 1, start: 0, end: 16000, language: "en", stable: "Good", text: "Good mor" },
    { type: "draft", seq: 2, segment: 1, revision: 1, target: "ckb", text: "بەیانی" },
  );
  const partial = screen.getByTestId("partial-segment");
  expect(partial).toHaveTextContent("Listening…");
  expect(within(partial).getByText("بەیانی")).toHaveAttribute("data-final", "false");

  say(finalEvent(3, 1, 0, 24000, "Good morning."), { type: "translation", seq: 4, segment: 1, target: "ckb", text: "بەیانیت باش.", delay_ms: 1200 });
  expect(screen.queryByTestId("partial-segment")).not.toBeInTheDocument();
  const row = screen.getByTestId("final-segment");
  const kurdish = within(row).getByText("بەیانیت باش.");
  expect(kurdish).toHaveAttribute("dir", "rtl");
  expect(kurdish).toHaveAttribute("lang", "ckb");
  expect(within(row).getByText("Good morning.")).toHaveAttribute("dir", "ltr");
  expect(screen.getByText(/only be used non-commercially/)).toBeVisible();
});

test("stop switches the microphone off at once and waits for the rest", async () => {
  mockApi({ "GET /api/v1/live": () => ({ body: status }) });
  render(<LivePage />);
  await startSpeaking();
  await user.click(screen.getByRole("button", { name: "Stop" }));
  expect(microphone.close).toHaveBeenCalled();
  expect(FakeSocket.last.kinds()).toContain("stop");
  expect(screen.getByText("Finishing the last sentences")).toBeVisible();
  say(finalEvent(1, 1, 0, 24000) as SegmentEvent, { type: "done" });
  expect(screen.getByText("Finished. Microphone off")).toBeVisible();
  expect(screen.getByText("Translation failed")).toBeVisible();
  expect(screen.getByRole("button", { name: "Export SRT" })).toBeVisible();
});

test("a denied permission is explained and keeps the earlier transcript", async () => {
  mockApi({ "GET /api/v1/live": () => ({ body: status }) });
  render(<LivePage />);
  await startSpeaking();
  say(finalEvent(1, 1, 0, 24000, "Keep me."), { type: "done" });
  microphone.open.mockRejectedValueOnce(new AudioError("denied", "The browser may not use the microphone."));
  await user.click(screen.getByRole("button", { name: "Start microphone" }));
  expect(await screen.findByRole("alert")).toHaveTextContent("may not use the microphone");
  expect(screen.getByTestId("final-segment")).toHaveTextContent("Keep me.");
  expect(FakeSocket.all).toHaveLength(1);
});

test("a permission question without an answer is explained and can be cancelled", async () => {
  mockApi({ "GET /api/v1/live": () => ({ body: status }) });
  let grant: (value: unknown) => void = () => {};
  microphone.open.mockReturnValueOnce(new Promise((resolve) => (grant = resolve)));
  render(<LivePage />);
  await user.click(await screen.findByRole("button", { name: "Start microphone" }));
  expect(await screen.findByText(/Look for a permission question/, {}, { timeout: 4000 })).toBeInTheDocument();
  await user.click(screen.getByRole("button", { name: "Cancel" }));
  expect(screen.getByRole("button", { name: "Start microphone" })).toBeEnabled();
  expect(screen.queryByText(/Look for a permission question/)).not.toBeInTheDocument();

  // An answer that comes too late must not leave the microphone open.
  await act(async () => grant({ label: "Late", close: microphone.close }));
  expect(microphone.close).toHaveBeenCalledOnce();
  expect(FakeSocket.all).toHaveLength(0);
});

test("an unplugged microphone finishes what was said", async () => {
  mockApi({ "GET /api/v1/live": () => ({ body: status }) });
  render(<LivePage />);
  await startSpeaking();
  act(() => microphone.lost!());
  expect(screen.getByRole("alert")).toHaveTextContent("disconnected");
  expect(FakeSocket.last.kinds()).toContain("stop");
});

test("pause and changed settings reach the server", async () => {
  mockApi({ "GET /api/v1/live": () => ({ body: status }) });
  render(<LivePage />);
  await startSpeaking();
  await user.selectOptions(screen.getByRole("combobox", { name: "Subtitles" }), "both");
  await user.selectOptions(screen.getByRole("combobox", { name: "Spoken" }), "ro");
  await user.click(screen.getByRole("button", { name: "Pause" }));
  expect(screen.getByText("Paused. Microphone muted")).toBeVisible();
  expect(FakeSocket.last.sent.slice(1)).toEqual([
    { type: "configure", targets: ["ckb", "kmr"] },
    { type: "configure", source: "ro" },
    { type: "pause" },
  ]);
  await user.click(screen.getByRole("button", { name: "Resume" }));
  expect(screen.getByText("Listening")).toBeVisible();
});

test("a file goes through the same connection and ends by itself", async () => {
  mockApi({ "GET /api/v1/live": () => ({ body: status }) });
  render(<LivePage />);
  await screen.findByRole("button", { name: "Start microphone" });
  await waitFor(() => expect(screen.getByRole("button", { name: "Open audio file" })).toBeEnabled());
  await user.upload(screen.getByLabelText("Audio file"), new File(["x"], "talk.wav", { type: "audio/wav" }));
  await waitFor(() => expect(FakeSocket.all).toHaveLength(1));
  act(() => FakeSocket.last.open());
  say({ type: "ready", session: "a", received: 0, resumed: false });
  expect(FakeSocket.last.audio).toHaveLength(20);
  expect(FakeSocket.last.kinds().at(-1)).toBe("stop");
  expect(screen.getByText(/talk\.wav/)).toBeVisible();
  say({ type: "done" });
  expect(screen.getByText("No speech was recognized.")).toBeVisible();
});

test("a server without the models says why and offers nothing to start", async () => {
  mockApi({ "GET /api/v1/live": () => ({ body: { ...status, available: false, reason: "These models are not installed: x." } }) });
  render(<LivePage />);
  expect(await screen.findByRole("alert")).toHaveTextContent("These models are not installed: x.");
  expect(screen.getByRole("button", { name: "Start microphone" })).toBeDisabled();
});
