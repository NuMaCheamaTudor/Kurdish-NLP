import type { ParserMetric, ParserResponse } from "../../lib/types";
import { meaning } from "../studio/tree";
import { Name, Section, Table, Value } from "./parts";
import { points } from "./systems";

const METRICS: [ParserMetric, string][] = [
  ["upos", "Part of speech"],
  ["ufeats", "Word features"],
  ["uas", "Head (UAS)"],
  ["las", "Head and relation (LAS)"],
];
const SYSTEMS: Record<string, string> = {
  parser: "Parser, all training sentences",
  "parser-10k": "10,000 training sentences",
  "parser-2k": "2,000 training sentences",
  baseline: "Most frequent analysis",
};
const SHOWN = 15;

export function ParserResults({ data }: { data: ParserResponse }) {
  const systems = Object.entries(data.systems).sort((a, b) => b[1].all_words.mean.las - a[1].all_words.mean.las);
  const relations = Object.entries(data.relations)
    .sort((a, b) => b[1].words - a[1].words)
    .slice(0, SHOWN);
  return (
    <>
      <Section
        title="Sorani parser"
        note={`Share of words with the correct analysis in ${data.sentences.toLocaleString("en-US")} sentences that people verified. The training labels were written by an LLM.`}
      >
        <Table caption="Sorani parser scores" head={["System", ...METRICS.map(([, name]) => name)]}>
          {systems.map(([id, system]) => (
            <tr key={id} className="border-t border-line/70">
              <Name>{SYSTEMS[id] ?? id}</Name>
              {METRICS.map(([metric]) => {
                const [low, high] = system.all_words.interval[metric];
                return (
                  <Value key={metric} strong={id === "parser"}>
                    {points(system.all_words.mean[metric])}
                    <span className="block text-[11px] font-normal text-ink-3">
                      {points(low)} to {points(high)}
                    </span>
                  </Value>
                );
              })}
            </tr>
          ))}
        </Table>
      </Section>
      <Section title="Sorani parser by relation" note={`The ${relations.length} most frequent relations. LAS counts a word if its head and its relation are correct.`}>
        <Table caption="Parser scores by relation" head={["Relation", "Words", "LAS"]}>
          {relations.map(([name, score]) => (
            <tr key={name} className="border-t border-line/70">
              <Name>
                <span className="font-mono text-[12px]">{name}</span>
                {meaning(name) && <span className="text-ink-3"> · {meaning(name)}</span>}
              </Name>
              <Value>{score.words.toLocaleString("en-US")}</Value>
              <Value strong>{points(score.las)}</Value>
            </tr>
          ))}
        </Table>
      </Section>
    </>
  );
}
