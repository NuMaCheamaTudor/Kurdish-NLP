import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import type { EntitiesResult } from "../../lib/types";
import nerV2 from "../../test/fixtures/analyze-ckb-ner-v2.json";
import { EntityResult } from "./EntityResult";

// Synthetic offset fixture for the renderer; never shown as model output.
const TEXT = "سڵاو 👋 لە هەولێر";
const START = Array.from(TEXT).indexOf("ه");
const RESULT: EntitiesResult = {
  model: { id: "test", name: "Test pipeline", version: null },
  labels: ["LOC", "PER"],
  entities: [{ text: "هەولێر", label: "LOC", start: START, end: START + 6 }],
};

describe("EntityResult", () => {
  it("renders the verified Sorani v2 API smoke response", () => {
    const text = "ئەمڕۆ لە هەولێر و عێراق کۆبوونەوەیەک بەڕێوەچوو.";
    render(<EntityResult text={text} result={nerV2.entities as EntitiesResult} />);
    expect(screen.getByRole("button", { name: "هەولێر, LOC" })).toHaveTextContent("هەولێر");
    expect(screen.getByRole("button", { name: "عێراق, COUNTRY" })).toHaveTextContent("عێراق");
    expect(screen.getByText("Sorani NER v2 · v2.0.0 · 15 labels")).toBeInTheDocument();
    const list = screen.getByRole("list", { name: "Entity labels" });
    expect(list).toHaveTextContent("LOC 1");
    expect(list).toHaveTextContent("COUNTRY 1");
  });

  it("highlights entities by code point offsets, even after astral characters", async () => {
    render(<EntityResult text={TEXT} result={RESULT} />);
    const mark = screen.getByRole("button", { name: "هەولێر, LOC" });
    expect(mark).toHaveTextContent("هەولێر");
    expect(mark.parentElement).toHaveAttribute("dir", "auto");

    await userEvent.click(mark);
    const details = screen.getByText("Offsets").closest("dl")!;
    expect(within(details).getByText(`${START}–${START + 6}`)).toBeInTheDocument();
    expect(within(details).getByText("· place")).toBeInTheDocument();
    expect(screen.getByRole("list", { name: "Entity labels" })).toHaveTextContent("LOC 1");
  });
});
