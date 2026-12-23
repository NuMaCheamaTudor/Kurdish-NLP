import { describe, expect, it } from "vitest";

import { toCsv, toJson } from "./export";
import type { AnalyzeResponse } from "./types";

const base = { task: "entities", language: { code: "kmr", name: "Kurmanji", alt_name: null, mode: "manual" }, detection: null, entities: null, grammar: null } as const;
const model = { id: "m", name: "M", version: null };

describe("export", () => {
  it("quotes separators and leaves missing values empty", () => {
    const response: AnalyzeResponse = {
      ...base,
      entities: { model, labels: ["PER"], entities: [{ text: 'A "b", c', label: "PER", start: 0, end: 8 }] },
    };
    expect(toCsv(response)).toBe('start,end,text,label,confidence,model\r\n0,8,"A ""b"", c",PER,,m\r\n');
  });

  it("exports tokens and keeps the submitted text in JSON", () => {
    const token = { index: 0, text: "Ez", start: 0, end: 2, lemma: null, pos: "PRON", tag: null, morph: {}, dep: null, head: null, confidence: 0.9 };
    const response: AnalyzeResponse = { ...base, task: "grammar", grammar: { model, sentences: [], tokens: [token] } };
    expect(toCsv(response).split("\r\n")[1]).toBe("0,0,2,Ez,PRON,,,,0.9,m");
    expect(JSON.parse(toJson("Ez", response))).toMatchObject({ text: "Ez", offset_unit: "unicode_code_points" });
  });
});
