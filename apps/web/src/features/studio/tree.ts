import type { GrammarResult, Token } from "../../lib/types";

/** Plain names for the most common Universal Dependencies relations. */
const MEANINGS: Record<string, string> = {
  acl: "clause describing a noun",
  advcl: "adverbial clause",
  advmod: "adverb",
  amod: "adjective",
  appos: "apposition",
  aux: "auxiliary",
  case: "adposition",
  cc: "conjunction word",
  ccomp: "clause as object",
  compound: "compound",
  conj: "coordinated element",
  cop: "copula",
  csubj: "clause as subject",
  det: "determiner",
  fixed: "fixed expression",
  flat: "part of a name",
  iobj: "indirect object",
  mark: "subordinating word",
  nmod: "noun modifier",
  "nmod:poss": "possessor",
  nsubj: "subject",
  "nsubj:pass": "subject of a passive",
  nummod: "number",
  obj: "object",
  obl: "oblique or adjunct",
  punct: "punctuation",
  root: "head of the sentence",
  vocative: "address",
  xcomp: "open complement",
  "compound:lvc": "part of a compound verb",
};

export function meaning(relation: string): string | undefined {
  return MEANINGS[relation] ?? MEANINGS[relation.split(":")[0]!];
}

export const isRoot = (token: Token) => token.head === null || token.head === token.index;

/** Tokens per sentence. Without sentence limits everything is one sentence. */
export function bySentence(result: GrammarResult): Token[][] {
  if (result.sentences.length === 0) return [result.tokens];
  return result.sentences
    .map((s) => result.tokens.filter((token) => token.start >= s.start && token.end <= s.end))
    .filter((tokens) => tokens.length > 0);
}

export interface Arc {
  dependent: number;
  head: number;
  /** Rows of the two words inside the sentence. */
  from: number;
  to: number;
  level: number;
}

/** Short arcs stay close to the words; an arc moves outwards until it is free. */
export function layoutArcs(tokens: Token[]): Arc[] {
  const row = new Map(tokens.map((token, index) => [token.index, index]));
  const arcs: Arc[] = [];
  const edges = tokens
    .filter((token) => !isRoot(token) && row.has(token.head!))
    .map((token) => ({ dependent: token.index, head: token.head!, from: row.get(token.head!)!, to: row.get(token.index)! }))
    .sort((a, b) => Math.abs(a.from - a.to) - Math.abs(b.from - b.to) || a.to - b.to);
  for (const edge of edges) {
    const [low, high] = [Math.min(edge.from, edge.to), Math.max(edge.from, edge.to)];
    let level = 0;
    const taken = (candidate: number) =>
      arcs.some(
        (arc) => arc.level === candidate && Math.min(arc.from, arc.to) < high && Math.max(arc.from, arc.to) > low,
      );
    while (taken(level)) level += 1;
    arcs.push({ ...edge, level });
  }
  return arcs;
}
