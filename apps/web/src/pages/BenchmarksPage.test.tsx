import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it } from "vitest";

import { App } from "../App";
import { pairedDifference } from "../features/benchmarks/Study";
import { pairedResult, signed, systemsFor, ticks } from "../features/benchmarks/systems";
import type { BenchmarksResponse, Comparison, DatasetsResponse, DistillationResponse } from "../lib/types";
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

const score = (mean: number) => ({
  mean, std: 0.01, seeds: { "1": mean - 0.01, "2": mean + 0.01 }, sampling_interval_95: interval, precision: null, recall: null,
});
const STUDY: DistillationResponse = {
  split: "test",
  missing_runs: ["kd-s7", "kd-s42"],
  scores: { agackner: { "single-ckb-ner": score(0.45), joint: score(0.5), kd: score(0.48) }, "kmr-ner": { joint: score(0.6) } },
  comparisons: [{
    question: "D1", board: "agackner", left: "kd", right: "joint", difference: -0.02, low: -0.03, high: -0.01, p_holm: 0.0002,
    interval_with_seeds: { low: -0.04, high: 0.01 }, difference_by_seed: [-0.02],
  }],
  propagation: {
    teacher: "t",
    systems: { kd: { teacher_errors_repeated: { all: 0.8, false_person: 0.9 }, false_words: { PER: 1234 }, false_words_taught_by_the_labels: { PER: 1000 } } },
  },
  controlled: {
    "single-kmr-ner": { f1: 0.85, seeds: 3, false_person: 0.01, wrong_type: 0.02, missing: 0.03 },
    "sys-trust-referee": { f1: 0.7, seeds: 1, false_person: 0.4, wrong_type: 0.5, missing: 0.6 },
    "rand-ce": { f1: 0.75, seeds: 1, false_person: 0.1, wrong_type: 0.2, missing: 0.3 },
  },
  punctuation: {
    joint: { registered: 0.3, without_punctuation: 0.4, labelled_punctuation: 3367, person_precision: 0.1, person_recall: 0.2 },
    "kd-only": { registered: 0.9, without_punctuation: 0.9, labelled_punctuation: 0, person_precision: 0.1, person_recall: 0.2 },
    kd: { registered: 0.2, without_punctuation: 0.45, labelled_punctuation: 1, person_precision: 0.1, person_recall: 0.2 },
  },
};
const NONE = { status: 404, body: { error: { code: "no_benchmarks", message: "No distillation results have been published yet." } } };

const DATA_CENTRIC = {
  missing_runs: [],
  selected: { ner: "ner-original" },
  scores: {
    agackner: {
      "multitask/joint": score(0.34),
      "datacentric/ner-original": score(0.5),
    },
  },
  comparisons: [
    {
      question: "C1",
      board: "agackner",
      left: "datacentric/ner-original",
      right: "multitask/joint",
      difference: 0.16,
      low: 0.1,
      high: 0.2,
      p_holm: 0.0004,
      interval_with_seeds: { low: 0.09, high: 0.21 },
      difference_by_seed: [0.16],
    },
  ],
  by_type: { agackner: { "datacentric/ner-original": { PER: { precision: 0.6, recall: 0.4, f1: 0.48 } } } },
};

const analysis = (value: number) => {
  const metrics = ["upos", "ufeats", "uas", "las", "las_subtypes"];
  const summary = {
    mean: Object.fromEntries(metrics.map((m) => [m, value])),
    interval: Object.fromEntries(metrics.map((m) => [m, [value - 0.01, value + 0.01]])),
  };
  return { seeds: 3, all_words: summary, without_punctuation: summary };
};
const PARSER = {
  release: "treebank", sentences: 500, words: 8509,
  systems: { baseline: analysis(0.3), parser: analysis(0.8) },
  relations: { aux: { words: 12, las: 0.5 }, nsubj: { words: 600, las: 0.75 } },
};

type Reply = { status?: number; body: unknown };

function open(reply: Reply, study: Reply = NONE, dataCentric: Reply = NONE, parser: Reply = NONE) {
  window.history.replaceState(null, "", "/benchmarks");
  mockApi({
    "GET /api/v1/models": () => ({ body: fixtures.models }),
    "GET /api/v1/benchmarks": () => reply,
    "GET /api/v1/benchmarks/distillation": () => study,
    "GET /api/v1/benchmarks/data-centric": () => dataCentric,
    "GET /api/v1/benchmarks/parser": () => parser,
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

  it("shows the distillation study with its registered differences", async () => {
    const user = userEvent.setup();
    open({ body: RESULT }, { body: STUDY });
    const scores = within(await screen.findByRole("region", { name: "Learning from teachers" }));
    expect(scores.getByText(/2 planned runs are missing/)).toHaveTextContent("Exploratory");
    const [joint, student, separate] = scores.getAllByRole("listitem");
    expect(joint).toHaveTextContent("No teacher (joint)50.00ref.");
    expect(student).toHaveTextContent("paired interval −3.00 to −1.00");
    expect(separate).toHaveTextContent("Separate models45.00");
    expect(separate).toHaveTextContent("not registered for testing");
    await user.selectOptions(scores.getByLabelText("Data"), "kmr-ner");
    expect(scores.getAllByRole("listitem")).toHaveLength(1);

    const questions = within(screen.getByRole("region", { name: "Questions about teachers" }));
    expect(questions.getByRole("row", { name: /human labels/ })).toHaveTextContent("−2.00−3.00 to −1.00−4.00 to +1.00<0.001");
    // Best first; single-seed ablations are left out.
    const marks = within(screen.getByRole("region", { name: "Sorani NER without punctuation" }));
    expect(marks.getAllByRole("row").slice(1).map((r) => r.textContent)).toEqual([
      "Four teachers45.0020.00110.0020.00",
      "No teacher (joint)40.0030.003,36710.0020.00",
    ]);
    const errors = within(screen.getByRole("region", { name: /repeat their teacher/ }));
    expect(errors.getByRole("row", { name: /Four teachers/ })).toHaveTextContent("80.0090.001,234");
    const damaged = within(screen.getByRole("region", { name: "Training on labels damaged on purpose" }));
    expect(damaged.getAllByRole("row")[1]).toHaveTextContent("Undamaged labelsNone85.00");
    expect(damaged.getByRole("row", { name: /^Trust weights and referee/ })).toHaveTextContent("Same words always wrong70.0040.00");
    expect(damaged.getByRole("row", { name: /^Cross-entropy/ })).toHaveTextContent("Random words wrong75.00");
  });

  it("shows the data-centric study with its comparisons and entity types", async () => {
    open({ body: RESULT }, NONE, { body: DATA_CENTRIC });
    const scores = within(await screen.findByRole("region", { name: "Better training data" }));
    const [best, joint] = scores.getAllByRole("listitem");
    expect(best).toHaveTextContent("Human labels50.00");
    expect(best).toHaveTextContent("paired interval +10.00 to +20.00");
    expect(joint).toHaveTextContent("Joint model34.00ref.");
    const questions = within(screen.getByRole("region", { name: "Questions about data" }));
    expect(questions.getByRole("row", { name: /Human labels minus Joint model/ })).toHaveTextContent(
      "+16.00+10.00 to +20.00+9.00 to +21.00<0.001",
    );
    const types = within(screen.getByRole("region", { name: "Sorani entity types" }));
    expect(types.getByRole("row", { name: /PER/ })).toHaveTextContent("PERHuman labels60.0040.0048.00");
  });

  it("shows the parser next to its baseline and per relation", async () => {
    open({ body: RESULT }, NONE, NONE, { body: PARSER });
    const scores = within(await screen.findByRole("table", { name: "Sorani parser scores" }));
    const rows = scores.getAllByRole("row").map((row) => row.textContent);
    expect(rows[1]).toContain("Parser, all training sentences80.0079.00 to 81.00");
    expect(rows[2]).toContain("Most frequent analysis30.00");
    const relations = within(screen.getByRole("table", { name: "Parser scores by relation" }));
    expect(relations.getAllByRole("row")[1]).toHaveTextContent("nsubj"); // Most frequent first.
    expect(relations.getByRole("row", { name: /nsubj/ })).toHaveTextContent("nsubj · subject60075.00");
  });

  it("leaves the study out when it has no results", async () => {
    open({ body: RESULT });
    expect(await screen.findByRole("region", { name: "Compare systems" })).toBeInTheDocument();
    expect(screen.queryByRole("region", { name: "Learning from teachers" })).not.toBeInTheDocument();
    expect(screen.queryByRole("alert")).not.toBeInTheDocument();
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
    expect(pairedDifference(STUDY, "agackner", "joint", "kd")).toEqual({ difference: 0.02, low: 0.01, high: 0.03 });
    expect(pairedDifference(STUDY, "kmr-ner", "joint", "kd")).toBeNull();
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
