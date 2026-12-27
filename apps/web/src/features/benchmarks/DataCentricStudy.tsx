import { useState } from "react";

import { SelectField } from "../../components/SelectField";
import type { DataCentricResponse } from "../../lib/types";
import { Name, Section, Table, Value } from "./parts";
import { StudyComparisons, StudyScores, type Boards } from "./Study";
import { points } from "./systems";

const BOARDS: Boards = {
  agackner: {
    name: "Sorani NER, human labels",
    note: "Micro F1 on persons, places and organizations in general news (AgaCKNER). Labels on punctuation are removed for every system.",
  },
  karim3: {
    name: "Sorani NER, new test set",
    note: "Micro F1 on persons, places and organizations. The new models were trained on the same corpus, which favors them here.",
  },
  karim: { name: "Sorani NER, new test set, 15 types", note: "Micro F1 on all types of the new corpus. Earlier models do not know these types." },
  "kmr-ner": { name: "Kurmanji NER", note: "Micro entity F1." },
  "ckb-pos": { name: "Sorani POS", note: "Accuracy, 8 tags." },
  "kmr-pos@ud": { name: "Kurmanji POS (UD)", note: "Accuracy, 17 tags." },
  morad2024: { name: "Kurmanji POS, independent set", note: "Accuracy on 127 sentences." },
  "kmr-pos@bezeyni": { name: "Kurmanji POS (Bezeyni)", note: "Accuracy, 17 tags. A small spoken variety." },
  lid: { name: "Language ID", note: "Accuracy, 7 classes." },
};

const SYSTEMS: Record<string, string> = {
  "released-v2": "Sorani NER v2",
  "multitask/joint": "Joint model",
  "multitask/single-ckb-ner": "Earlier separate model",
  "multitask/single-kmr-ner": "Earlier separate model",
  "multitask/single-ckb-pos": "Earlier separate model",
  "multitask/pos-donors-kmr": "Earlier separate model",
  "distillation/kd-noise-aware": "Distilled, noise-aware",
  "distillation/kd-cross-task": "Distilled, cross-task",
  "distillation/kd-noise-aware-cross-task": "Distilled model",
  "datacentric/ner-original": "Human labels",
  "datacentric/ner-original-6": "Human labels, 6 passes",
  "datacentric/ner-copies": "With automatic copies",
  "datacentric/ner-adyan": "With Adyan as second task",
  "datacentric/ner-kurmanji": "With Kurmanji NER",
  "datacentric/ner-text": "Sorani NER v3 (with text)",
  "datacentric/pos-human": "New human annotations",
  "datacentric/pos-darbest": "With Sorani tags by an LLM",
  "datacentric/ckb-pos-darbest": "With Sorani tags by an LLM",
  "datacentric/pos-text": "Self-labelled text, unfiltered",
  "datacentric/pos-text-trust": "Self-labelled text, trust weights",
  "datacentric/unified": "Unified, no teacher",
  "datacentric/unified-cross": "Unified v2 (cross-task teachers)",
  "datacentric/unified-cross-trust": "Unified, trust weights",
  "datacentric/unified-all": "Unified, with text",
  "datacentric/unified-all-6": "Unified, with text, 6 passes",
};
const systemName = (id: string) => SYSTEMS[id] ?? id;

const QUESTIONS: Record<string, string> = {
  C1: "Do human Sorani labels beat automatic ones?",
  C2: "Which additions help Sorani NER?",
  C3: "Do new annotations and text help Kurmanji POS?",
  C4: "Does the new unified model beat the earlier ones?",
  C5: "Do trust weights help on the cross-task path?",
  C6: "Do twice as many passes help?",
  C8: "Do labels by an LLM help part-of-speech tagging?",
};

export function DataCentricStudy({ data }: { data: DataCentricResponse }) {
  const missing = data.missing_runs.length;
  return (
    <>
      <StudyScores
        data={data}
        boards={BOARDS}
        title="Better training data"
        note={`Models trained on new human annotations and on unlabelled text, next to the earlier ones. Held-out data. Exploratory, except on the new test set.${
          missing ? ` ${missing} planned ${missing === 1 ? "run is" : "runs are"} missing.` : ""
        }`}
        systemName={systemName}
        reference="multitask/joint"
      />
      <StudyComparisons
        data={data}
        boards={BOARDS}
        title="Questions about data"
        questions={QUESTIONS}
        initial="C1"
        systemName={systemName}
      />
      <Types data={data} />
    </>
  );
}

function Types({ data }: { data: DataCentricResponse }) {
  const boards = Object.keys(data.by_type).filter((b) => Object.keys(data.by_type[b] ?? {}).length > 0);
  const [selected, setSelected] = useState("agackner");
  if (!boards.length) return null;
  const board = boards.includes(selected) ? selected : boards[0]!;
  return (
    <Section title="Sorani entity types" note="Precision, recall and F1 per type, over all seeds of a system.">
      <SelectField
        label="Test set"
        className="mb-3 max-w-full"
        value={board}
        options={boards.map((value) => ({ value, label: BOARDS[value]?.name ?? value }))}
        onChange={setSelected}
      />
      <Table caption={`${BOARDS[board]?.name ?? board} by type`} head={["Type", "System", "Precision", "Recall", "F1"]}>
        {Object.entries(data.by_type[board]!).flatMap(([system, kinds]) =>
          Object.entries(kinds).map(([kind, score], index) => (
            <tr key={`${system}-${kind}`} className={index ? undefined : "border-t border-line/70"}>
              <Name>{kind}</Name>
              <td className="py-1.5 pl-4 text-right text-[12.5px] whitespace-nowrap text-ink-2">{systemName(system)}</td>
              <Value>{points(score.precision)}</Value>
              <Value>{points(score.recall)}</Value>
              <Value strong>{points(score.f1)}</Value>
            </tr>
          )),
        )}
      </Table>
    </Section>
  );
}
