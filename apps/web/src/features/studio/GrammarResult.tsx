import { useState } from "react";

import { cx } from "../../lib/cx";
import { formatPercent } from "../../lib/format";
import { firstStrongDirection } from "../../lib/text";
import type { GrammarResult as GrammarData } from "../../lib/types";
import { DependencyTree } from "./DependencyTree";
import { bySentence, isRoot, meaning } from "./tree";

// Colour groups related tags. The tag itself is always printed as well.
const GROUPS: [string, string][] = [
  ["NOUN PROPN", "bg-[#e6ebf3] text-[#2c4363] ring-[#c3cfe2]"],
  ["VERB AUX", "bg-[#f1e4e6] text-[#5f2e36] ring-[#e0c0c6]"],
  ["ADJ ADV", "bg-[#f3eadb] text-[#5c4113] ring-[#e3cfa8]"],
  ["PRON DET NUM", "bg-[#e3efec] text-[#1f4d4a] ring-[#b9d6d0]"],
  ["ADP PART CCONJ SCONJ INTJ", "bg-[#ebe8f1] text-[#433a5e] ring-[#cfc8e0]"],
];

function tone(pos: string | null): string {
  const group = GROUPS.find(([tags]) => pos && tags.split(" ").includes(pos));
  return group?.[1] ?? "bg-wash text-ink-2 ring-line";
}

export function GrammarResult({ result }: { result: GrammarData }) {
  const [selected, setSelected] = useState<number | null>(null);
  const tokens = result.tokens;
  const active = selected === null ? null : tokens.find((token) => token.index === selected);
  // Only pipelines with a lemmatizer and a parser fill these columns.
  const hasLemma = tokens.some((token) => token.lemma);
  const hasDependency = tokens.some((token) => token.dep);
  const hasConfidence = tokens.some((token) => typeof token.confidence === "number");
  const direction = firstStrongDirection(tokens.map((token) => token.text).join(" ")) ?? "ltr";

  return (
    <div className="animate-[fade-in_160ms_var(--ease-out-soft)]">
      <p className="text-[12.5px] font-medium text-ink-3">
        Grammar · <span className="tabular">{tokens.length}</span> tokens
      </p>

      <ul aria-label="Tagged text" dir={direction} className="mt-3 flex flex-wrap gap-x-1.5 gap-y-2">
        {tokens.map((token) => (
          <li key={token.index}>
            <button
              type="button"
              onClick={() => setSelected(token.index)}
              aria-pressed={selected === token.index}
              aria-label={`${token.text}, ${token.pos ?? "no tag"}`}
              className="flex flex-col items-center gap-0.5 rounded-md px-0.5"
            >
              <span className="user-text [unicode-bidi:isolate]">{token.text}</span>
              <span
                className={cx(
                  "rounded px-1 font-mono text-[10px] leading-[1.5] ring-1 ring-inset",
                  tone(token.pos),
                  selected === token.index && "ring-2",
                )}
              >
                {token.pos ?? "—"}
              </span>
            </button>
          </li>
        ))}
      </ul>

      {hasDependency && (
        <section aria-label="Sentence structure" className="mt-5 border-t border-line pt-4">
          <p className="mb-2 text-[12.5px] font-medium text-ink-3">Structure</p>
          <div className="space-y-4">
            {bySentence(result).map((sentence) => (
              <DependencyTree
                key={sentence[0]!.index}
                tokens={sentence}
                direction={direction}
                selected={selected}
                onSelect={setSelected}
              />
            ))}
          </div>
          <p className="mt-2 text-[12px] text-ink-3">Each arrow points from a word to one that depends on it.</p>
        </section>
      )}

      <div className="mt-5 -mx-1 overflow-x-auto px-1">
        <table className="w-full text-left text-[12.5px]">
          <caption className="sr-only">Tokens with their analysis</caption>
          <thead>
            <tr className="text-[11.5px] text-ink-3">
              <th scope="col" className="py-2 pr-2 font-medium">#</th>
              <th scope="col" className="py-2 pr-2 font-medium">Token</th>
              {hasLemma && <th scope="col" className="py-2 pr-2 font-medium">Lemma</th>}
              <th scope="col" className="py-2 pr-2 font-medium">POS</th>
              {hasDependency && <th scope="col" className="py-2 pr-2 font-medium">Dependency</th>}
              {hasConfidence && <th scope="col" className="py-2 text-right font-medium">Confidence</th>}
            </tr>
          </thead>
          <tbody>
            {tokens.map((token) => (
              <tr
                key={token.index}
                onClick={() => setSelected(token.index)}
                className={cx("cursor-pointer border-t border-line/70", selected === token.index && "bg-wash")}
              >
                <td className="tabular py-1.5 pr-2 font-mono text-[11.5px] text-ink-3">{token.index + 1}</td>
                <td dir="auto" className="py-1.5 pr-2 [unicode-bidi:plaintext]">{token.text}</td>
                {hasLemma && (
                  <td dir="auto" className="py-1.5 pr-2 text-ink-2 [unicode-bidi:plaintext]">{token.lemma ?? "—"}</td>
                )}
                <td className="py-1.5 pr-2 font-mono text-[11.5px]">{token.pos ?? "—"}</td>
                {hasDependency && (
                  <td className="py-1.5 pr-2 font-mono text-[11.5px] text-ink-2">
                    {token.dep ?? "—"}
                    {token.dep && token.head !== null && token.head !== token.index && (
                      <span className="text-ink-3"> → {token.head + 1}</span>
                    )}
                  </td>
                )}
                {hasConfidence && (
                  <td className="tabular py-1.5 text-right text-ink-2">
                    {typeof token.confidence === "number" ? formatPercent(token.confidence) : "—"}
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {active && (
        <dl
          aria-label="Selected word"
          className="sticky bottom-3 mt-4 grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 rounded-lg border border-line bg-wash px-3 py-2.5 text-[12.5px] shadow-card"
        >
          <dt className="text-ink-3">Token</dt>
          <dd dir="auto" className="[unicode-bidi:plaintext]">{active.text}</dd>
          {active.tag && (
            <>
              <dt className="text-ink-3">Tag</dt>
              <dd className="font-mono text-[12px]">{active.tag}</dd>
            </>
          )}
          {active.dep && (
            <>
              <dt className="text-ink-3">Relation</dt>
              <dd>
                <span className="font-mono text-[12px]">{active.dep}</span>
                {meaning(active.dep) && <span className="text-ink-2"> · {meaning(active.dep)}</span>}
                {!isRoot(active) && (
                  <span className="text-ink-2">
                    {" "}of <bdi>{tokens.find((token) => token.index === active.head)?.text}</bdi>
                  </span>
                )}
              </dd>
            </>
          )}
          {Object.keys(active.morph).length > 0 && (
            <>
              <dt className="text-ink-3">Morphology</dt>
              <dd className="font-mono text-[12px]">
                {Object.entries(active.morph)
                  .map(([key, value]) => `${key}=${value}`)
                  .join(" | ")}
              </dd>
            </>
          )}
          <dt className="text-ink-3">Offsets</dt>
          <dd className="tabular font-mono text-[12px]">
            {active.start}–{active.end}
          </dd>
        </dl>
      )}
      {hasConfidence && (
        <p className="mt-4 text-[12px] text-ink-3">Confidence is the model's own probability. It is not calibrated.</p>
      )}
      <p className="mt-4 text-[12px] text-ink-3">
        {result.model.name}
        {result.model.version ? ` · v${result.model.version}` : ""}
      </p>
    </div>
  );
}
