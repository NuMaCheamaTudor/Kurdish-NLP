import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { App } from "../App";
import { fixtures, mockApi } from "../test/mockApi";

describe("Models page", () => {
  it("distinguishes an installed lazy NER model from a loaded model", async () => {
    window.history.replaceState(null, "", "/models");
    const data = structuredClone(fixtures.models);
    const ner = data.models.find((model) => model.id === "kurdish-ner-v1")!;
    Object.assign(ner, { id: "sorani-ner-v2", name: "Sorani NER v2", status: "installed", unavailable_reasons: [] });
    mockApi({ "GET /api/v1/models": () => ({ body: data }) });
    render(<App />);
    const row = (await screen.findByRole("heading", { name: "Sorani NER v2" })).closest("li")!;
    expect(within(row).getByText("Installed")).toBeInTheDocument();
    expect(within(row).getByText(/Loads on first use/)).toBeInTheDocument();
    expect(within(row).queryByText("Not installed")).not.toBeInTheDocument();
  });

  it("marks the model that answers when none is chosen", async () => {
    window.history.replaceState(null, "", "/models");
    const data = structuredClone(fixtures.models);
    const pos = data.models.find((model) => model.id === "kurdish-pos-v1")!;
    const joint = { ...pos, id: "multitask-kmr-pos", name: "Kurmanji POS", status: "installed" as const };
    data.models.push({ ...joint, id: "unified-kmr-pos", name: "Kurmanji POS (unified)", default: true }, joint);
    mockApi({ "GET /api/v1/models": () => ({ body: data }) });
    render(<App />);
    const row = (name: string) => within(screen.getByRole("heading", { name }).closest("li")!);
    await screen.findByRole("heading", { name: "Kurmanji POS (unified)" });
    expect(row("Kurmanji POS (unified)").getByText("Default")).toBeInTheDocument();
    expect(row("Kurmanji POS").queryByText("Default")).not.toBeInTheDocument();
  });

  it("shows measured metrics labelled as internal, and unavailable pipelines", async () => {
    window.history.replaceState(null, "", "/models");
    mockApi({ "GET /api/v1/models": () => ({ body: fixtures.models }) });
    render(<App />);

    const tfidf = (await screen.findByRole("heading", { name: "TF-IDF + Logistic Regression" })).closest("article")!;
    const card = within(tfidf);
    expect(card.getByText("Default")).toBeInTheDocument();
    expect(card.getByText("Ready")).toBeInTheDocument();
    expect(card.getByText("99.65%")).toBeInTheDocument();
    expect(card.getAllByText("Internal test")).toHaveLength(2);
    expect(card.getByText("0 / 217")).toBeInTheDocument();
    expect(screen.getByText(/It is not a measure of real-world accuracy/)).toBeInTheDocument();

    const ner = screen.getByRole("heading", { name: "Sorani NER" }).closest("li")!;
    expect(within(ner).getByText("Not installed")).toBeInTheDocument();
    expect(within(ner).queryByText(/%/)).not.toBeInTheDocument();
  });

  it.each([
    ["a refused connection", () => new TypeError("Failed to fetch")],
    ["a proxy 502 without an API error body", () => ({ status: 502, body: null })],
  ])("reports an unreachable server on %s", async (_, reply) => {
    window.history.replaceState(null, "", "/models");
    mockApi({ "GET /api/v1/models": reply });
    render(<App />);
    expect(await screen.findByRole("alert")).toHaveTextContent("Can't reach the analysis server.");
  });

  it("names the license limit of the live translation model", async () => {
    window.history.replaceState(null, "", "/models");
    const model = { role: "Translation", id: "n", title: "NLLB-200", license: "CC-BY-NC-4.0", commercial_use: false, publisher: "Meta AI", url: "https://example.org", megabytes: 661 };
    mockApi({
      "GET /api/v1/models": () => ({ body: fixtures.models }),
      "GET /api/v1/live": () => ({ body: { available: true, reason: null, loaded: false, models: [model] } }),
    });
    render(<App />);
    const row = within((await screen.findByRole("heading", { name: "NLLB-200" })).closest("li")!);
    expect(row.getByText("Non-commercial use only")).toBeInTheDocument();
    expect(row.getByText("Installed")).toBeInTheDocument();
    expect(row.getByText(/CC-BY-NC-4\.0/)).toBeInTheDocument();
  });
});
