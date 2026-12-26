import { useMemo, useState } from "react";

import { SelectField } from "../../components/SelectField";
import type { StudyComparison, StudyScore } from "../../lib/types";
import { Name, Section, Table, Value } from "./parts";
import { ScoreChart } from "./ScoreChart";
import { signed, type PairedResult, type System } from "./systems";

/** What the later studies share: scores per data set and registered comparisons. */
export interface StudyData {
  scores: Record<string, Record<string, StudyScore>>;
  comparisons: StudyComparison[];
}
export type Boards = Record<string, { name: string; note: string }>;

interface ScoresProps {
  data: StudyData;
  boards: Boards;
  title: string;
  note: string;
  systemName: (id: string) => string;
  reference: string;
}

export function StudyScores({ data, boards, title, note, systemName, reference: initial }: ScoresProps) {
  const available = Object.keys(boards).filter((b) => Object.keys(data.scores[b] ?? {}).length > 0);
  const [selected, setSelected] = useState(available[0] ?? "");
  const [reference, setReference] = useState<string | null>(initial);
  const board = available.includes(selected) ? selected : (available[0] ?? "");
  const systems = useMemo<System[]>(
    () =>
      Object.entries(data.scores[board] ?? {})
        .map(([id, score]) => ({
          id,
          name: systemName(id),
          neural: true,
          mean: score.mean,
          std: score.std,
          macro: null,
          seeds: Object.values(score.seeds),
          interval: score.sampling_interval_95,
        }))
        .sort((a, b) => b.mean - a.mean),
    [data, board, systemName],
  );
  if (!available.length) return null;

  return (
    <Section title={title} note={note}>
      <SelectField
        label="Data"
        className="mb-2 max-w-full"
        value={board}
        options={available.map((value) => ({ value, label: boards[value]!.name }))}
        onChange={setSelected}
      />
      <p className="mb-4 max-w-[80ch] text-[12.5px] text-ink-3">{boards[board]!.note}</p>
      <ScoreChart
        systems={systems}
        paired={(left, right) => pairedDifference(data, board, left, right)}
        reference={systems.some((s) => s.id === reference) ? reference : null}
        onReference={setReference}
      />
    </Section>
  );
}

export function pairedDifference(data: StudyData, board: string, left: string, right: string): PairedResult | null {
  for (const row of data.comparisons) {
    if (row.board !== board) continue;
    if (row.left === left && row.right === right) return { difference: row.difference, low: row.low, high: row.high };
    if (row.left === right && row.right === left) return { difference: -row.difference, low: -row.high, high: -row.low };
  }
  return null;
}

interface ComparisonsProps {
  data: StudyData;
  boards: Boards;
  title: string;
  questions: Record<string, string>;
  initial: string;
  systemName: (id: string) => string;
}

export function StudyComparisons({ data, boards, title, questions, initial, systemName }: ComparisonsProps) {
  const available = Object.keys(questions).filter((q) => data.comparisons.some((r) => r.question === q));
  const [selected, setSelected] = useState(initial);
  if (!available.length) return null;
  const current = available.includes(selected) ? selected : available[0]!;
  return (
    <Section title={title} note="Differences in points. P-values are corrected with Holm’s method within each question.">
      <SelectField
        label="Question"
        className="mb-3 max-w-full"
        value={current}
        options={available.map((value) => ({ value, label: questions[value]! }))}
        onChange={setSelected}
      />
      <Table caption={questions[current]!} head={["Data", "Comparison", "Difference", "95% interval", "With seeds", "p"]}>
        {data.comparisons
          .filter((row) => row.question === current)
          .map((row) => (
            <tr key={`${row.board}-${row.left}-${row.right}`} className="border-t border-line/70">
              <Name>{boards[row.board]?.name ?? row.board}</Name>
              <td className="py-1.5 pl-4 text-[12.5px] whitespace-nowrap text-ink-2">
                {systemName(row.left)} <span className="text-ink-3">minus</span> {systemName(row.right)}
              </td>
              <Value strong>{signed(row.difference)}</Value>
              <Value>
                {signed(row.low)} to {signed(row.high)}
              </Value>
              <Value>
                {signed(row.interval_with_seeds.low)} to {signed(row.interval_with_seeds.high)}
              </Value>
              <Value>{row.p_holm < 0.001 ? "<0.001" : row.p_holm.toFixed(3)}</Value>
            </tr>
          ))}
      </Table>
    </Section>
  );
}
