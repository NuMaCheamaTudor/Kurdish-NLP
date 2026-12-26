import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import { App } from "../App";
import { fixtures, mockApi } from "../test/mockApi";

// Synthetic responses: this checks request routing and layout, not a model.
const TEXT = "Leyla çû Amedê";
const base = fixtures.models.models.find((model) => model.task === "entities")!;
const analyzer = (id: string, name: string, languages: string[]) => ({
  ...base, id, name, languages, status: "installed", unavailable_reasons: [],
});
const capabilities = {
  ...fixtures.models,
  models: [
    ...fixtures.models.models.filter((model) => model.task === "language"),
    analyzer("first", "First NER", ["kmr"]),
    analyzer("second", "Second NER", ["kmr"]),
    analyzer("sorani", "Sorani only", ["ckb"]),
  ],
  tasks: fixtures.models.tasks.map((task) => ({
    ...task,
    available: true,
    message: null,
    languages: task.id === "entities" ? ["ckb", "kmr"] : task.languages,
  })),
};
const PERSON = { text: "Leyla", label: "PER", start: 0, end: 5, confidence: 0.91 };
const PLACE = { text: "Amedê", label: "LOC", start: 9, end: 14, confidence: 0.62 };

function setup(extra: string[] = []) {
  const models = [...capabilities.models, ...extra.map((id) => analyzer(id, id, ["kmr"]))];
  const api = mockApi({
    "GET /api/v1/models": () => ({ body: { ...capabilities, models } }),
    "POST /api/v1/analyze": (call) => {
      const second = call.body?.task_model === "second";
      return {
        body: {
          task: "entities",
          language: { code: "kmr", name: "Kurmanji", alt_name: null, mode: "manual" },
          detection: null,
          grammar: null,
          entities: {
            model: { id: second ? "second" : "first", name: second ? "Second NER" : "First NER", version: null },
            labels: ["LOC", "PER"],
            entities: second ? [PERSON] : [PERSON, PLACE],
          },
        },
      };
    },
  });
  render(<App />);
  return { ...api, user: userEvent.setup() };
}

describe("Studio analyzers", () => {
  it("compares two models for the language and exports the result", async () => {
    const { user, calls } = setup();
    await screen.findByRole("option", { name: "TF-IDF + LR" });
    expect(screen.queryByRole("combobox", { name: "Analyzer" })).not.toBeInTheDocument();
    await user.click(screen.getByRole("radio", { name: "Entities" }));
    await user.click(screen.getByLabelText("Text to analyze"));
    await user.paste(TEXT);
    await user.click(screen.getByRole("button", { name: /Analyze/ }));

    const panel = within(screen.getByRole("region", { name: "Results" }));
    await user.click(await panel.findByRole("button", { name: "Amedê, LOC" }));
    expect(panel.getByText("62.0% (not calibrated)")).toBeInTheDocument();
    expect(calls.at(-1)?.body).not.toHaveProperty("task_model");
    expect(panel.getByRole("button", { name: "Export CSV" })).toBeInTheDocument();

    await user.click(panel.getByRole("button", { name: "Compare with Second NER" }));
    const comparison = await panel.findByRole("region", { name: "Comparison with Second NER" });
    expect(comparison).toHaveTextContent("Same span and label in both: 1. Only First NER: 1. Only Second NER: 0.");
    expect(calls.at(-1)?.body).toMatchObject({ task_model: "second", language: "kmr" });
  });

  it("offers every other model of the language, and the rest after a comparison", async () => {
    const { user } = setup(["third"]);
    await screen.findByRole("option", { name: "TF-IDF + LR" });
    await user.click(screen.getByRole("radio", { name: "Entities" }));
    await user.click(screen.getByLabelText("Text to analyze"));
    await user.paste(TEXT);
    await user.click(screen.getByRole("button", { name: /Analyze/ }));
    const panel = within(screen.getByRole("region", { name: "Results" }));
    const offers = () => panel.getAllByRole("button", { name: /^Compare with/ }).map((b) => b.textContent);
    await panel.findByRole("button", { name: "Compare with Second NER" });
    expect(offers()).toEqual(["Compare with Second NER", "Compare with third"]);
    await user.click(panel.getByRole("button", { name: "Compare with Second NER" }));
    await panel.findByRole("region", { name: "Comparison with Second NER" });
    expect(offers()).toEqual(["Compare with third"]);
  });

  it("lists only the languages that the chosen task supports", async () => {
    const { user } = setup();
    await screen.findByRole("option", { name: "TF-IDF + LR" });
    const panel = within(screen.getByRole("region", { name: "Results" }));
    expect(panel.getByText("Turkish")).toBeInTheDocument();
    await user.click(screen.getByRole("radio", { name: "Entities" }));
    expect(panel.getAllByRole("listitem").map((item) => item.textContent)).toEqual(["Sorani", "Kurmanji"]);
  });

  it("sends the chosen analyzer", async () => {
    const { user, calls } = setup();
    await screen.findByRole("option", { name: "TF-IDF + LR" });
    await user.click(screen.getByRole("radio", { name: "Entities" }));
    await user.click(screen.getByLabelText("Text to analyze"));
    await user.paste(TEXT);
    await user.selectOptions(screen.getByRole("combobox", { name: "Analyzer" }), "second");
    await user.click(screen.getByRole("button", { name: /Analyze/ }));
    await screen.findByRole("button", { name: "Leyla, PER" });
    expect(calls.at(-1)?.body).toMatchObject({ task: "entities", task_model: "second" });
  });
});
