import type { AnalyzeResponse } from "./types";

type Cell = string | number | null | undefined;

export function csvLine(cells: Cell[]): string {
  return cells
    .map((cell) => {
      const value = cell === null || cell === undefined ? "" : String(cell);
      return /[",\r\n]/.test(value) ? `"${value.replaceAll('"', '""')}"` : value;
    })
    .join(",");
}

/** One row per entity or token. Offsets are code points into the original text. */
export function toCsv(response: AnalyzeResponse): string {
  const rows: Cell[][] = response.entities
    ? [
        ["start", "end", "text", "label", "confidence", "model"],
        ...response.entities.entities.map((e) => [e.start, e.end, e.text, e.label, e.confidence, response.entities!.model.id]),
      ]
    : [
        ["index", "start", "end", "text", "pos", "lemma", "dep", "head", "confidence", "model"],
        ...(response.grammar?.tokens ?? []).map((t) => [
          t.index, t.start, t.end, t.text, t.pos, t.lemma, t.dep, t.head, t.confidence, response.grammar!.model.id,
        ]),
      ];
  return `${rows.map(csvLine).join("\r\n")}\r\n`;
}

export function toJson(text: string, response: AnalyzeResponse): string {
  return JSON.stringify({ text, offset_unit: "unicode_code_points", ...response }, null, 2);
}

/** Save in the browser. Nothing is sent to a server. */
export function download(name: string, type: string, content: string): void {
  const url = URL.createObjectURL(new Blob([content], { type: `${type};charset=utf-8` }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}
