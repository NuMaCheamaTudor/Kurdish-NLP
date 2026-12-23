import { render, screen, within } from "@testing-library/react";
import { beforeEach, describe, expect, it } from "vitest";

import { App } from "../App";
import type { BenchmarksResponse } from "../lib/types";
import { fixtures, mockApi } from "../test/mockApi";

// Invented numbers that only exercise the layout.
const interval = { low: 0.4, high: 0.6 };
const system = (mean: number) => ({
  mean, std: 0.01, seeds: { "1": mean, "2": mean }, macro_f1_mean: mean, test_sampling_interval_95: interval,
});
const RESULT: BenchmarksResponse = {
  split: "test",
  missing_runs: ["joint-s7"],
  scores: { "kmr-ner": { "single-kmr-ner": system(0.5), joint: system(0.55) }, "kmr-pos@ud": { joint: system(0.7) } },
  classical: { "kmr-ner": { lexicon: { headline: 0.52, interval } }, "kmr-pos": { "linear@ud": { headline: 0.3, interval }, linear: { headline: 0.9, interval } } },
  primary: [{ question: "RQ1", task: "kmr-ner", left: "joint", right: "single-kmr-ner", difference: -0.0123, low: -0.02, high: 0.001, p_two_sided: 0.01, p_holm: 0.0004, difference_by_seed: [-0.01] }],
  secondary: [],
  external: { "released-v2": { agackner: { headline: 0.61, boundary_only_f1: 0.7, confidence_interval_95: interval }, adyan_test_three_types: { headline: 0.87, boundary_only_f1: 0.9, confidence_interval_95: interval } } },
};

function open(reply: { status?: number; body: unknown }) {
  window.history.replaceState(null, "", "/benchmarks");
  mockApi({ "GET /api/v1/models": () => ({ body: fixtures.models }), "GET /api/v1/benchmarks": () => reply });
  render(<App />);
}

describe("Benchmarks page", () => {
  beforeEach(() => window.history.replaceState(null, "", "/"));

  it("ranks systems with their baselines and states the split and missing runs", async () => {
    open({ body: RESULT });
    const ner = within(await screen.findByRole("region", { name: "Kurmanji NER" }));
    expect(ner.getAllByRole("rowheader").map((cell) => cell.textContent)).toEqual(["joint", "Lexicon baseline", "single-kmr-ner"]);
    expect(screen.getByText(/held-out test data/)).toHaveTextContent("1 planned run is missing");
    // The UD row must use the UD baseline, not the one for all Kurmanji data.
    const pos = within(screen.getByRole("region", { name: "Kurmanji POS, UD" }));
    expect(pos.getByRole("row", { name: /Linear baseline/ })).toHaveTextContent("30.00");
    const joint = within(screen.getByRole("region", { name: /Joint model compared/ }));
    expect(joint.getByRole("row", { name: /Kurmanji NER/ })).toHaveTextContent("−1.23−2.00 to +0.10<0.001");
    expect(screen.getByRole("region", { name: "Sorani NER against human labels" })).toHaveTextContent("87.0061.00");
  });

  it("explains when nothing has been published", async () => {
    open({ status: 404, body: { error: { code: "no_benchmarks", message: "No benchmark results have been published yet." } } });
    expect(await screen.findByRole("alert")).toHaveTextContent("No benchmark results have been published yet.");
    expect(screen.queryByRole("button", { name: "Retry" })).not.toBeInTheDocument();
  });
});
