import type { DistillationResponse } from "../../lib/types";
import { Name, Section, Table, Value } from "./parts";
import { StudyComparisons, StudyScores, type Boards } from "./Study";
import { points } from "./systems";

const BOARDS: Boards = {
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
      <StudyComparisons
        data={data}
        boards={BOARDS}
        title="Questions about teachers"
        questions={QUESTIONS}
        initial="D4"
        systemName={systemName}
      />
      <Punctuation data={data} />
      <Propagation data={data} />
      <Controlled data={data} />
    </>
  );
}

function Scores({ data }: { data: DistillationResponse }) {
  const missing = data.missing_runs.length;
  return (
    <StudyScores
      data={data}
      boards={BOARDS}
      title="Learning from teachers"
      note={`One model for all tasks, trained with or without four specialist teachers. ${
        data.split === "test"
          ? "Held-out data. Exploratory: earlier test results had shaped this study."
          : "Development data. Held-out data has not been evaluated."
      }${missing ? ` ${missing} planned ${missing === 1 ? "run is" : "runs are"} missing.` : ""}`}
      systemName={systemName}
      reference="joint"
    />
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
