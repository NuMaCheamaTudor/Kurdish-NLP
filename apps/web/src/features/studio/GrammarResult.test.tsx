import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";

import type { GrammarResult as GrammarData, Token } from "../../lib/types";
import { GrammarResult } from "./GrammarResult";
import { layoutArcs } from "./tree";

// Synthetic tokens for the renderer; never shown as model output.
const token = (index: number, text: string, pos: string, extra: Partial<Token> = {}): Token => ({
  index, text, pos, start: index * 5, end: index * 5 + text.length,
  lemma: null, tag: null, morph: {}, dep: null, head: null, confidence: 0.875, ...extra,
});
const result = (tokens: Token[]): GrammarData => ({ model: { id: "t", name: "Test tagger", version: "1" }, sentences: [], tokens });

describe("GrammarResult", () => {
  it("shows tags and confidence, and hides columns the model does not provide", async () => {
    render(<GrammarResult result={result([token(0, "ئەو", "PRON"), token(1, "هات", "VERB")])} />);
    const text = screen.getByRole("list", { name: "Tagged text" });
    expect(text).toHaveAttribute("dir", "rtl");
    expect(screen.queryByRole("columnheader", { name: "Lemma" })).not.toBeInTheDocument();
    expect(screen.queryByRole("columnheader", { name: "Dependency" })).not.toBeInTheDocument();
    expect(screen.getAllByText("87.5%")).toHaveLength(2);
    await userEvent.click(within(text).getByRole("button", { name: "هات, VERB" }));
    expect(screen.getByText("5–8")).toBeInTheDocument();
  });

  it("keeps lemma and dependency columns for full pipelines", () => {
    const tokens = [token(0, "Ez", "PRON", { lemma: "ez", dep: "nsubj", head: 1, confidence: null }), token(1, "çûm", "VERB", { lemma: "çûn", dep: "root", head: 1, confidence: null })];
    render(<GrammarResult result={result(tokens)} />);
    expect(screen.getByRole("list", { name: "Tagged text" })).toHaveAttribute("dir", "ltr");
    expect(screen.getByRole("columnheader", { name: "Dependency" })).toBeInTheDocument();
    expect(screen.getByText("→ 2", { exact: false })).toBeInTheDocument();
    expect(screen.queryByRole("columnheader", { name: "Confidence" })).not.toBeInTheDocument();
  });

  it("draws one tree per sentence and explains the selected relation", async () => {
    const tokens = [
      token(0, "من", "PRON", { dep: "nsubj", head: 1 }),
      token(1, "هاتم", "VERB", { dep: "root", head: 1, morph: { Person: "1" } }),
      token(2, "باشە", "ADJ", { dep: "root", head: 2 }),
    ];
    const sentences = [{ start: 0, end: 9 }, { start: 10, end: 14 }];
    render(<GrammarResult result={{ ...result(tokens), sentences }} />);
    const trees = screen.getAllByRole("list", { name: "Dependency tree" });
    expect(trees).toHaveLength(2);
    expect(within(trees[0]!).getAllByRole("button")).toHaveLength(2);
    await userEvent.click(screen.getByRole("button", { name: "من, nsubj of هاتم" }));
    expect(screen.getByText("· subject")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "هاتم, root" }));
    expect(screen.getByText("Person=1")).toBeInTheDocument();
  });
});

describe("layoutArcs", () => {
  it("never lets two arcs on one level overlap", () => {
    const heads = [2, 2, 5, 4, 5, 5, 5, 8, 6];
    const tokens = heads.map((head, index) => token(index, "x", "NOUN", { dep: "dep", head }));
    const arcs = layoutArcs(tokens);
    expect(arcs).toHaveLength(8); // Every word but the root.
    for (const a of arcs) {
      for (const b of arcs) {
        if (a === b || a.level !== b.level) continue;
        const [low, high] = [Math.max(Math.min(a.from, a.to), Math.min(b.from, b.to)), Math.min(Math.max(a.from, a.to), Math.max(b.from, b.to))];
        expect(high).toBeLessThanOrEqual(low);
      }
    }
  });
});
