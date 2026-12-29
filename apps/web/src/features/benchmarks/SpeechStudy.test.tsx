import { render, screen, within } from "@testing-library/react";
import { expect, test } from "vitest";

import { checkpointName, SpeechStudy, type SpeechResponse } from "./SpeechStudy";

const score = (chrf: number) => ({ chrf, interval_95: [chrf - 1, chrf + 1] as [number, number], bleu: 10, sentences: 200 });
const wait = { count: 9, median: 1.24, p95: 2.06, max: 3 };
const data: SpeechResponse = {
  candidates: [
    { checkpoint: "whisper-small-q5_1", mean_wer: 24.5, median_seconds: 0.31, p95_seconds: 0.42, peak_megabytes: 380, file_megabytes: 190, chosen: true },
  ],
  recognition: [{ checkpoint: "whisper-small-q5_1", language: "en", wer: 9.04, interval_95: [8, 10], recordings: 647, chosen: true }],
  translation: [
    { source: "ro", target: "ckb", written: score(40), live: score(35.5), true_transcript: score(39), live_minus_true_transcript: { difference: -3.5, interval_95: [-5, -2] } },
  ],
  streams: [],
  latency: {
    chip: "Apple M1 Pro", memory_gb: 16, waits_seconds: { first_text: wait, final_subtitle: wait }, limits: {}, near_real_time: false,
    real_time_factor: { en: 0.4, ro: 0.45 }, cpu_mean: { en: 60 }, gpu_mean: { en: 50 }, gpu_idle: 5, memory_max_mb: { en: 3100, ro: 3240 },
  },
  rated_by_people: false,
};

test("shows errors, what live speech loses and measured waits", () => {
  render(<SpeechStudy data={data} />);
  const errors = screen.getByRole("table", { name: "Word error rates" });
  expect(within(errors).getByRole("row", { name: /Whisper small, 5 bits/ })).toHaveTextContent("9.08.0 to 10.0—");
  expect(screen.getByRole("row", { name: /Romanian to Sorani/ })).toHaveTextContent(/3\.5$/);
  expect(screen.getByRole("row", { name: /Final subtitle/ })).toHaveTextContent("1.22.13.0");
  expect(screen.getByText(/40% and 45%.*3\.2 GB/s)).toBeVisible();
});

test("does not call the system near real time when a limit is missed", () => {
  const { rerender } = render(<SpeechStudy data={data} />);
  expect(screen.getByText(/we do not call the system that/)).toBeVisible();
  rerender(<SpeechStudy data={{ ...data, latency: { ...data.latency!, near_real_time: true } }} />);
  expect(screen.getByText(/are met on this computer/)).toBeVisible();
});

test("only measured parts appear", () => {
  render(<SpeechStudy data={{ ...data, recognition: [], translation: [], latency: null }} />);
  expect(screen.getAllByRole("table")).toHaveLength(1);
});

test.each([
  ["whisper-large-v3-turbo-q5_0", "Whisper large-v3-turbo, 5 bits"],
  ["whisper-base", "Whisper base, 16 bits"],
])("%s is written as %s", (id, name) => expect(checkpointName(id)).toBe(name));
