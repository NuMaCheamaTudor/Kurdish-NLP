import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it } from "vitest";

import { App } from "../App";
import { pairedResult, signed, systemsFor, ticks } from "../features/benchmarks/systems";
import type { BenchmarksResponse, Comparison, DatasetsResponse } from "../lib/types";
import { fixtures, mockApi } from "../test/mockApi";

// Invented numbers that only exercise the layout.
const interval = { low: 0.4, high: 0.6 };
const system = (mean: number) => ({
  mean, std: 0.01, seeds: { "1": mean - 0.01, "2": mean + 0.01 }, macro_f1_mean: 0.33, test_sampling_interval_95: interval,
});
const row = (extra: Partial<Comparison>): Comparison => ({
  question: "RQ1", task: "kmr-ner", left: "joint", right: "single-kmr-ner", difference: -0.0123, low: -0.02, high: 0.001,
  p_two_sided: 0.01, p_holm: 0.0004, interval_with_seeds: { low: -0.03, high: 0.01 }, difference_by_seed: [-0.01], ...extra,
});
const RESULT: BenchmarksResponse = {
  split: "test",
  missing_runs: ["joint-s7"],
  scores: { "kmr-ner": { "single-kmr-ner": system(0.5), joint: system(0.55) }, "kmr-pos@ud": { joint: system(0.7) } },
  classical: {
    "kmr-ner": { lexicon: { headline: 0.52, interval } },
    "kmr-pos": { "linear@ud": { headline: 0.3, interval }, linear: { headline: 0.9, interval } },
  },
  primary: [row({})],
  secondary: [row({ question: "RQ2", task: "kmr-pos@ud", left: "pos-shared", right: "pos-donors-kmr", p_holm: null })],
  against_baselines: [],
  ablations: [{ variant: "joint-no-lid", seed: 1, task: "kmr-ner", headline: 0.51, reference: "joint", reference_headline: 0.5, difference: 0.01, low: -0.01, high: 0.03 }],
  external: {
    "released-v2": {
      agackner: { headline: 0.61, boundary_only_f1: 0.7, confidence_interval_95: interval },
      adyan_test_three_types: { headline: 0.87, boundary_only_f1: 0.9, confidence_interval_95: interval },
    },
  },
};
const DATASETS: DatasetsResponse = {
  datasets: [{
    release: "x-v1", title: "Example corpus", task: "Named entities", language: "Sorani", script: "Arabic", license: "CC BY 4.0",
    reference: "https://example.org", label_quality: "silver", labels_made_by: "A word list", caution: "Read with care.",
    records: { train: 1200, dev: 0, test: 30 },
  }],
};

function open(reply: { status?: number; body: unknown }) {
  window.history.replaceState(null, "", "/benchmarks");
  mockApi({
    "GET /api/v1/models": () => ({ body: fixtures.models }),
    "GET /api/v1/benchmarks": () => reply,
    "GET /api/v1/datasets": () => ({ body: DATASETS }),
  });
  render(<App />);
}

describe("Benchmarks page", () => {
  beforeEach(() => window.history.replaceState(null, "", "/"));

  it("ranks systems with their baselines and compares them with a chosen reference", async () => {
    const user = userEvent.setup();
    open({ body: RESULT });
    const list = await screen.findByRole("list", { name: "Systems, best first" });
    const buttons = within(list).getAllByRole("button");
    expect(buttons.map((b) => b.textContent)).toEqual(["Joint, all tasks55.00", "Lexicon52.00", "Single task50.00"]);
    expect(screen.getByText(/held-out test data/)).toHaveTextContent("1 planned run is missing");

    await user.click(buttons[2]!);
    expect(buttons[2]).toHaveAttribute("aria-pressed", "true");
    expect(buttons[0]).toHaveTextContent("55.00+5.00");
    // The registered pair shows its paired interval; the other pair says it has none.
    const [joint, lexicon] = within(list).getAllByRole("listitem");
    expect(joint).toHaveTextContent("paired interval −2.00 to +0.10");
    expect(lexicon).toHaveTextContent("not registered for testing");

    await user.click(screen.getByRole("button", { name: "table" }));
    const table = screen.getByRole("table", { name: "Kurmanji NER scores" });
    expect(within(table).getByRole("row", { name: /Joint/ })).toHaveTextContent("+5.00−2.00 to +0.10");
  });

  it("uses the UD baseline for the UD part and keeps a missing reference harmless", async () => {
    const user = userEvent.setup();
    open({ body: RESULT });
    await user.click(await screen.findByRole("button", { name: /Single task/ }));
    await user.selectOptions(screen.getByLabelText("Task"), "kmr-pos@ud");
    const list = screen.getByRole("list", { name: "Systems, best first" });
    expect(within(list).getAllByRole("button").map((b) => b.textContent)).toEqual(["Joint, all tasks70.00", "Linear30.00"]);
  });

  it("switches between registered questions and labels ablations as exploratory", async () => {
    const user = userEvent.setup();
    open({ body: RESULT });
    const section = within(await screen.findByRole("region", { name: "Registered comparisons" }));
    expect(section.getByRole("row", { name: /Kurmanji NER/ })).toHaveTextContent("−1.23−2.00 to +0.10−3.00 to +1.00<0.001");
    // Questions without results are not offered.
    expect(section.queryByRole("option", { name: /simpler ones/ })).not.toBeInTheDocument();
    await user.selectOptions(section.getByLabelText("Question"), "ablations");
    expect(section.getByText(/development data, one seed/)).toBeInTheDocument();
    expect(section.getByRole("row", { name: /Without language ID minus Joint/ })).toHaveTextContent("51.0050.00+1.00");
    expect(section.queryByRole("option", { name: /longer training/ })).not.toBeInTheDocument();
  });

  it("shows human-label results and the label quality of every dataset", async () => {
    open({ body: RESULT });
    expect(await screen.findByRole("region", { name: "Sorani NER against human labels" })).toHaveTextContent("87.0061.00");
    const data = await screen.findByRole("region", { name: "Data" });
    expect(data).toHaveTextContent("Mostly automatic labels");
    expect(data).toHaveTextContent("Train1,200Dev—Test30".replace("Train", "train").replace("Dev", "dev").replace("Test", "test"));
  });

  it("explains when nothing has been published but still lists the data", async () => {
    open({ status: 404, body: { error: { code: "no_benchmarks", message: "No benchmark results have been published yet." } } });
    expect(await screen.findByRole("alert")).toHaveTextContent("No benchmark results have been published yet.");
    expect(screen.queryByRole("button", { name: "Retry" })).not.toBeInTheDocument();
    expect(await screen.findByRole("heading", { name: /Example corpus/ })).toBeInTheDocument();
  });
});

describe("benchmark helpers", () => {
  it("reverses a registered comparison when it is read the other way round", () => {
    expect(pairedResult(RESULT, "kmr-ner", "single-kmr-ner", "joint")).toEqual({ difference: 0.0123, low: -0.001, high: 0.02 });
    expect(pairedResult(RESULT, "ckb-ner", "joint", "single-kmr-ner")).toBeNull();
  });

  it("covers the data with round ticks and stays inside 0 to 100", () => {
    expect(ticks(81.2, 88.4)).toEqual([80, 82, 84, 86, 88, 90]);
    const near = ticks(98.7, 99.8);
    expect(near[0]).toBeLessThanOrEqual(98.7);
    expect(near[near.length - 1]).toBe(100);
  });

  it("never prints a signed zero", () => {
    expect([signed(0), signed(-0.00001), signed(-0.01)]).toEqual(["0.00", "0.00", "−1.00"]);
  });

  it("keeps full-data baselines apart from matched ones", () => {
    const data = { ...RESULT, scores: {}, classical: { "ckb-ner": { crf: { headline: 0.5, interval } }, "ckb-ner-full": { crf: { headline: 0.6, interval } } } };
    expect(systemsFor(data, "ckb-ner").map((s) => s.name)).toEqual(["CRF, all data", "CRF"]);
  });
});
