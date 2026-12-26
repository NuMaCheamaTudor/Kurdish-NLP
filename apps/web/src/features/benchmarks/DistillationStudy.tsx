import { useMemo, useState } from "react";

import { SelectField } from "../../components/SelectField";
import type { DistillationResponse } from "../../lib/types";
import { Name, Section, Table, Value } from "./parts";
import { ScoreChart } from "./ScoreChart";
import { points, signed, type PairedResult, type System } from "./systems";

const BOARDS: Record<string, { name: string; note: string }> = {
  agackner: { name: "Sorani NER, human labels", note: "Micro F1 on persons, locations and organizations (AgaCKNER). Some models also label punctuation, which lowers their score here. See “Sorani NER without punctuation” below." },
  "ckb-ner": {
    name: "Sorani NER, automatic labels",
    note: "Micro entity F1. These labels contain the same errors as the training labels, so a higher score can mean more repeated errors.",
  },
  "kmr-ner": { name: "Kurmanji NER", note: "Micro entity F1." },
  "ckb-pos": { name: "Sorani POS", note: "Accuracy, 8 tags." },
  "kmr-pos@ud": { name: "Kurmanji POS (UD)", note: "Accuracy, 17 tags." },
  morad2024: { name: "Kurmanji POS, independent set", note: "Accuracy on 127 sentences that no earlier model was scored on." },
  "kmr-pos@bezeyni": { name: "Kurmanji POS (Bezeyni)", note: "Accuracy, 17 tags." },
  lid: { name: "Language ID", note: "Accuracy, 7 classes. This task has no teacher." },
};

const SYSTEMS: Record<string, string> = {
  joint: "No teacher (joint)",
  "joint-10-passes": "No teacher, 10 passes",
  kd: "Four teachers",
  "kd-confidence": "Confidence-weighted",
  "kd-noise-aware": "Noise-aware",
  "kd-cross-task": "Cross-task teachers",
  "kd-noise-aware-cross-task": "Noise-aware and cross-task",
};
const systemName = (id: string) => SYSTEMS[id] ?? "Separate models";
const VARIANTS = { "ner-shared": "Both NER tasks, no teacher", "single-ckb-ner": "Separate models" };

const QUESTIONS: Record<string, string> = {
  D1: "Do teachers help?",
  D3: "Does weighting by confidence help?",
  D4: "Does noise-aware training help Sorani NER?",
  D5: "Do teachers help on sentences of other tasks?",
  D6: "Do both improvements combine?",
};

const METHODS: Record<string, string> = {
  "single-kmr-ner": "Undamaged labels",
  ce: "Cross-entropy",
  gce: "Robust loss",
  kd: "Teacher",
  "kd-confidence": "Teacher, confidence-weighted",
  trust: "Trust weights",
  "trust-referee": "Trust weights and referee",
  "trust-referee-gce": "Trust, referee, robust loss",
};
const DAMAGE: Record<string, string> = { sys: "Same words always wrong", rand: "Random words wrong" };

export function DistillationStudy({ data }: { data: DistillationResponse }) {
  return (
    <>
      <Scores data={data} />
      <Comparisons data={data} />
      <Punctuation data={data} />
      <Propagation data={data} />
      <Controlled data={data} />
    </>
  );
}

function Scores({ data }: { data: DistillationResponse }) {
  const boards = Object.keys(BOARDS).filter((b) => Object.keys(data.scores[b] ?? {}).length > 0);
  const [selected, setSelected] = useState(boards[0] ?? "");
  const [reference, setReference] = useState<string | null>("joint");
  const board = boards.includes(selected) ? selected : (boards[0] ?? "");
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
    [data, board],
  );
  if (!boards.length) return null;
  const missing = data.missing_runs.length;

  return (
    <Section
      title="Learning from teachers"
      note={`One model for all tasks, trained with or without four specialist teachers. ${
        data.split === "test"
          ? "Held-out data. Exploratory: earlier test results had shaped this study."
          : "Development data. Held-out data has not been evaluated."
      }${missing ? ` ${missing} planned ${missing === 1 ? "run is" : "runs are"} missing.` : ""}`}
    >
      <SelectField
        label="Data"
        className="mb-2 max-w-full"
        value={board}
        options={boards.map((value) => ({ value, label: BOARDS[value]!.name }))}
        onChange={setSelected}
      />
      <p className="mb-4 max-w-[80ch] text-[12.5px] text-ink-3">{BOARDS[board]!.note}</p>
      <ScoreChart
        systems={systems}
        paired={(left, right) => pairedDifference(data, board, left, right)}
        reference={systems.some((s) => s.id === reference) ? reference : null}
        onReference={setReference}
      />
    </Section>
  );
}

export function pairedDifference(data: DistillationResponse, board: string, left: string, right: string): PairedResult | null {
  for (const row of data.comparisons) {
    if (row.board !== board) continue;
    if (row.left === left && row.right === right) return { difference: row.difference, low: row.low, high: row.high };
    if (row.left === right && row.right === left) return { difference: -row.difference, low: -row.high, high: -row.low };
  }
  return null;
}

function Comparisons({ data }: { data: DistillationResponse }) {
  const available = Object.keys(QUESTIONS).filter((q) => data.comparisons.some((r) => r.question === q));
  const [selected, setSelected] = useState("D4");
  if (!available.length) return null;
  const current = available.includes(selected) ? selected : available[0]!;
  return (
    <Section title="Questions about teachers" note="Differences in points. P-values are corrected with Holm’s method within each question.">
      <SelectField
        label="Question"
        className="mb-3 max-w-full"
        value={current}
        options={available.map((value) => ({ value, label: QUESTIONS[value]! }))}
        onChange={setSelected}
      />
      <Table caption={QUESTIONS[current]!} head={["Data", "Comparison", "Difference", "95% interval", "With seeds", "p"]}>
        {data.comparisons
          .filter((row) => row.question === current)
          .map((row) => (
            <tr key={`${row.board}-${row.left}-${row.right}`} className="border-t border-line/70">
              <Name>{BOARDS[row.board]?.name ?? row.board}</Name>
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

function Punctuation({ data }: { data: DistillationResponse }) {
  const rows = Object.entries(data.punctuation)
    .map(([id, value]) => ({ name: { ...SYSTEMS, ...VARIANTS }[id], ...value }))
    .filter((row) => row.name)
    .sort((a, b) => b.without_punctuation - a.without_punctuation);
  if (!rows.length) return null;
  return (
    <Section
      title="Sorani NER without punctuation"
      note="Human labels (AgaCKNER). The Sorani NER training data has no punctuation, so some models label it as entities. The Studio removes these labels, and this table shows the scores without them. Added after the results were known."
    >
      <Table caption="Scores without punctuation labels" head={["System", "Without punctuation", "Registered score", "Marks labelled", "Person precision", "Person recall"]}>
        {rows.map((row) => (
          <tr key={row.name} className="border-t border-line/70">
            <Name>{row.name}</Name>
            <Value strong>{points(row.without_punctuation)}</Value>
            <Value>{points(row.registered)}</Value>
            <Value>{Math.round(row.labelled_punctuation).toLocaleString("en-US")}</Value>
            <Value>{points(row.person_precision)}</Value>
            <Value>{points(row.person_recall)}</Value>
          </tr>
        ))}
      </Table>
    </Section>
  );
}

function Propagation({ data }: { data: DistillationResponse }) {
  if (!data.propagation) return null;
  return (
    <Section
      title="Do students repeat their teacher’s errors?"
      note="Words in AgaCKNER that the Sorani NER teacher labels wrongly, and the share for which each system gives the same wrong type. Systems without this teacher show how often it happens anyway, because all learned from the same labels."
    >
      <Table caption="Repeated teacher errors" head={["System", "All errors repeated", "False persons repeated", "False person words"]}>
        {Object.entries(data.propagation.systems).map(([id, value]) => (
          <tr key={id} className="border-t border-line/70">
            <Name>{systemName(id)}</Name>
            <Value strong>{points(value.teacher_errors_repeated.all)}</Value>
            <Value>{points(value.teacher_errors_repeated.false_person)}</Value>
            <Value>{Math.round(value.false_words.PER ?? 0).toLocaleString("en-US")}</Value>
          </tr>
        ))}
      </Table>
    </Section>
  );
}

function Controlled({ data }: { data: DistillationResponse }) {
  const order = (id: string) => ["sys", "rand"].indexOf(id.split("-")[0]!); // Undamaged labels first.
  const rows = Object.entries(data.controlled).sort(([a], [b]) => order(a) - order(b));
  if (!rows.length) return null;
  return (
    <Section
      title="Training on labels damaged on purpose"
      note="Kurmanji NER. The training labels were damaged in a known way, modelled on the Sorani corpus. Scores are on clean human development labels. Error rates count the words that were damaged, or all words where the damage was random. Lower is better."
    >
      <Table caption="Training on damaged labels" head={["Method", "Damage", "F1", "False persons", "Wrong type", "Missed", "Seeds"]}>
        {rows.map(([id, value]) => {
          const [kind, ...rest] = id.split("-");
          const damaged = kind! in DAMAGE;
          return (
            <tr key={id} className="border-t border-line/70">
              <Name>{METHODS[damaged ? rest.join("-") : id] ?? id}</Name>
              <Value>{damaged ? DAMAGE[kind!] : "None"}</Value>
              <Value strong>{points(value.f1)}</Value>
              <Value>{points(value.false_person)}</Value>
              <Value>{points(value.wrong_type)}</Value>
              <Value>{points(value.missing)}</Value>
              <Value>{value.seeds}</Value>
            </tr>
          );
        })}
      </Table>
    </Section>
  );
}
