import { useCallback, useEffect, useMemo, useState } from "react";

import { Button } from "../components/Button";
import { SelectField } from "../components/SelectField";
import { DataCentricStudy } from "../features/benchmarks/DataCentricStudy";
import { DatasetList } from "../features/benchmarks/DatasetList";
import { DistillationStudy } from "../features/benchmarks/DistillationStudy";
import { ParserResults } from "../features/benchmarks/ParserResults";
import { Name, Section, Table, Value } from "../features/benchmarks/parts";
import { ScoreChart } from "../features/benchmarks/ScoreChart";
import { SpeechStudy, type SpeechResponse } from "../features/benchmarks/SpeechStudy";
import { pairedResult, points, signed, systemName, systemsFor, TASKS, type System } from "../features/benchmarks/systems";
import { useLatestRequest } from "../hooks/useLatestRequest";
import { api } from "../lib/api";
import { cx } from "../lib/cx";
import { csvLine, download } from "../lib/export";
import type { Ablation, BenchmarksResponse, Comparison, DataCentricResponse, DatasetsResponse, DistillationResponse, ParserResponse } from "../lib/types";

export function BenchmarksPage() {
  const { status, data, error, run } = useLatestRequest<BenchmarksResponse>();
  const datasets = useLatestRequest<DatasetsResponse>();
  const distillation = useLatestRequest<DistillationResponse>();
  const runDatasets = datasets.run;
  const dataCentric = useLatestRequest<DataCentricResponse>();
  const parser = useLatestRequest<ParserResponse>();
  const runParser = parser.run;
  const speech = useLatestRequest<SpeechResponse>();
  const runSpeech = speech.run;
  const runDistillation = distillation.run;
  const runDataCentric = dataCentric.run;
  const load = useCallback(() => {
    void run((signal) => api.benchmarks(signal));
    void runDatasets((signal) => api.datasets(signal));
    void runDistillation((signal) => api.distillation(signal));
    void runDataCentric((signal) => api.dataCentric(signal));
    void runParser((signal) => api.parser(signal));
    void runSpeech((signal) => api.speech(signal));
  }, [run, runDatasets, runDistillation, runDataCentric, runParser, runSpeech]);
  useEffect(load, [load]);

  return (
    <div>
      <div className="mb-8">
        <h1 className="text-[22px] leading-tight font-semibold tracking-[-0.02em]">Benchmarks</h1>
        <p className="mt-1 max-w-[72ch] text-[14px] text-ink-3">
          Scores in percent. Intervals are 95% bootstrap intervals over sentences.
        </p>
      </div>
      {status === "loading" && !data && <p className="text-[13px] text-ink-3">Loading results…</p>}
      {status === "error" && (
        <div role="alert" className="rounded-xl border border-line bg-surface p-5 shadow-card">
          <p className="text-[14px]">{error?.message}</p>
          {error?.code !== "no_benchmarks" && (
            <Button size="sm" className="mt-4" onClick={load}>
              Retry
            </Button>
          )}
        </div>
      )}
      <div className="space-y-8">
        {data && <Results data={data} />}
        {/* Optional later studies: without results the page simply lacks these parts. */}
        {distillation.data && <DistillationStudy data={distillation.data} />}
        {dataCentric.data && <DataCentricStudy data={dataCentric.data} />}
        {parser.data && <ParserResults data={parser.data} />}
        {speech.data && <SpeechStudy data={speech.data} />}
        {datasets.data && (
          <Section title="Data" note="Every corpus behind these results. Counts are sentences or text segments.">
            <DatasetList datasets={datasets.data.datasets} />
          </Section>
        )}
      </div>
    </div>
  );
}

function Results({ data }: { data: BenchmarksResponse }) {
  const tasks = Object.keys(TASKS).filter((task) => data.scores[task]);
  return (
    <>
      <p className="rounded-lg bg-wash px-3 py-2.5 text-[13px] text-ink-2">
        {data.split === "test"
          ? "Scores on held-out test data. Each locked model was evaluated once."
          : "Preliminary scores on development data. Test data has not been evaluated."}
        {data.missing_runs.length > 0 &&
          ` ${data.missing_runs.length} planned ${data.missing_runs.length === 1 ? "run is" : "runs are"} missing.`}
      </p>
      {tasks.length > 0 && <Explorer data={data} tasks={tasks} />}
      <Comparisons data={data} />
      <External data={data} />
    </>
  );
}

function Explorer({ data, tasks }: { data: BenchmarksResponse; tasks: string[] }) {
  const [task, setTask] = useState(tasks[0]!);
  const [reference, setReference] = useState<string | null>(null);
  const [view, setView] = useState<"chart" | "table">("chart");
  const systems = useMemo(() => systemsFor(data, task), [data, task]);
  const details = TASKS[task]!;
  // A reference that this task does not have simply stops applying.
  const active = systems.some((s) => s.id === reference) ? reference : null;

  return (
    <Section title="Compare systems" note={`${details.metric}. ${details.note ?? ""}`.trim()}>
      <div className="mb-4 flex flex-wrap items-center gap-2">
        <SelectField
          label="Task"
          value={task}
          options={tasks.map((value) => ({ value, label: TASKS[value]!.name }))}
          onChange={setTask}
        />
        <SelectField
          label="Compare with"
          value={active ?? ""}
          options={[{ value: "", label: "Nothing" }, ...systems.map((s) => ({ value: s.id, label: s.name }))]}
          onChange={(value) => setReference(value || null)}
        />
        <div role="group" aria-label="View" className="inline-flex h-8 rounded-lg border border-line bg-surface p-0.5">
          {(["chart", "table"] as const).map((option) => (
            <button
              key={option}
              type="button"
              aria-pressed={view === option}
              onClick={() => setView(option)}
              className={cx(
                "rounded-md px-2.5 text-[12.5px] font-medium capitalize transition-colors duration-150",
                view === option ? "bg-wash text-ink" : "text-ink-3 hover:text-ink",
              )}
            >
              {option}
            </button>
          ))}
        </div>
        <Button size="sm" className="sm:ml-auto" onClick={() => exportScores(data, task, systems)}>
          Export CSV
        </Button>
      </div>
      {view === "chart" ? (
        <ScoreChart
          systems={systems}
          paired={(left, right) => pairedResult(data, task, left, right)}
          reference={active}
          onReference={setReference}
        />
      ) : (
        <ScoreTable data={data} task={task} systems={systems} reference={active} />
      )}
    </Section>
  );
}

function exportScores(data: BenchmarksResponse, task: string, systems: System[]) {
  const rows = [
    ["split", "task", "system", "neural", "mean", "sd_over_seeds", "low_95", "high_95", "macro_f1", "seeds"],
    ...systems.map((s) => [
      data.split, task, s.id, String(s.neural), s.mean, s.std, s.interval.low, s.interval.high, s.macro, s.seeds.join(" "),
    ]),
  ];
  download(`multitask-v1-${data.split}-${task.replace("@", "-")}.csv`, "text/csv", `${rows.map(csvLine).join("\r\n")}\r\n`);
}

function ScoreTable({ data, task, systems, reference }: { data: BenchmarksResponse; task: string; systems: System[]; reference: string | null }) {
  const chosen = systems.find((s) => s.id === reference);
  const head = ["System", "Mean", "SD over seeds", "95% interval", "Macro F1", "Seeds"];
  return (
    <Table caption={`${TASKS[task]!.name} scores`} head={chosen ? [...head, "Difference", "Paired interval"] : head}>
      {systems.map((s) => {
        const paired = chosen && s.id !== chosen.id ? pairedResult(data, task, s.id, chosen.id) : null;
        return (
          <tr key={s.id} className="border-t border-line/70">
            <Name>{s.name}</Name>
            <Value strong>{points(s.mean)}</Value>
            <Value>{s.std === null ? "—" : points(s.std)}</Value>
            <Value>
              {points(s.interval.low)}–{points(s.interval.high)}
            </Value>
            <Value>{s.macro === null ? "—" : points(s.macro)}</Value>
            <Value>{s.seeds.length || "—"}</Value>
            {chosen && <Value>{s.id === chosen.id ? "reference" : signed(s.mean - chosen.mean)}</Value>}
            {chosen && <Value>{paired ? `${signed(paired.low)} to ${signed(paired.high)}` : "—"}</Value>}
          </tr>
        );
      })}
    </Table>
  );
}

const QUESTIONS: { id: string; label: string; note: string; rows: (data: BenchmarksResponse) => Comparison[] }[] = [
  {
    id: "RQ1",
    label: "One joint model or separate models?",
    note: "The four confirmatory tests. P-values are corrected with Holm’s method.",
    rows: (d) => d.primary,
  },
  {
    id: "Baseline",
    label: "Do neural models beat simpler ones?",
    note: "Same training records. Secondary, uncorrected.",
    rows: (d) => d.against_baselines,
  },
  {
    id: "RQ2",
    label: "Does Sorani help Kurmanji POS?",
    note: "Secondary, uncorrected.",
    rows: (d) => d.secondary.filter((r) => r.question === "RQ2"),
  },
  {
    id: "RQ3",
    label: "Does a Sorani NER encoder help Kurmanji NER?",
    note: "By number of Kurmanji training sentences. Secondary, uncorrected.",
    rows: (d) => d.secondary.filter((r) => r.question === "RQ3"),
  },
  {
    id: "RQ4",
    label: "Does romanizing Sorani help?",
    note: "Secondary, uncorrected.",
    rows: (d) => d.secondary.filter((r) => r.question === "RQ4"),
  },
];

const EXPLORATORY: { id: string; label: string; rows: (data: BenchmarksResponse) => Ablation[] }[] = [
  {
    id: "ablations",
    label: "What matters inside the joint model?",
    rows: (d) => d.ablations.filter((r) => r.reference === "joint"),
  },
  {
    id: "budget",
    label: "Does longer training change the picture?",
    rows: (d) => d.ablations.filter((r) => r.reference !== "joint"),
  },
];

function Comparisons({ data }: { data: BenchmarksResponse }) {
  const available = QUESTIONS.filter((q) => q.rows(data).length > 0);
  const options = [
    ...available.map((q) => ({ value: q.id, label: q.label })),
    ...EXPLORATORY.filter((q) => q.rows(data).length > 0).map((q) => ({ value: q.id, label: q.label })),
  ];
  const [selected, setSelected] = useState("RQ1");
  if (!options.length) return null;
  const current = options.some((o) => o.value === selected) ? selected : options[0]!.value;
  const question = available.find((q) => q.id === current);
  const exploratory = EXPLORATORY.find((q) => q.id === current);

  return (
    <Section
      title="Registered comparisons"
      note={question?.note ?? "Exploratory: development data, one seed, never evaluated on test data."}
    >
      <SelectField label="Question" className="mb-3 max-w-full" value={current} options={options} onChange={setSelected} />
      {question ? (
        <Table caption={question.label} head={["Task", "Comparison", "Difference", "95% interval", "With seeds", "p"]}>
          {question.rows(data).map((row) => {
            const p = row.p_holm ?? row.p_two_sided;
            return (
              <tr key={`${row.task}-${row.left}-${row.right}`} className="border-t border-line/70">
                <Name>{TASKS[row.task]?.name ?? row.task}</Name>
                <td className="py-1.5 pl-4 text-[12.5px] whitespace-nowrap text-ink-2">
                  {systemName(row.left)} <span className="text-ink-3">minus</span> {systemName(row.right)}
                </td>
                <Value strong>{signed(row.difference)}</Value>
                <Value>
                  {signed(row.low)} to {signed(row.high)}
                </Value>
                <Value>
                  {row.interval_with_seeds
                    ? `${signed(row.interval_with_seeds.low)} to ${signed(row.interval_with_seeds.high)}`
                    : "—"}
                </Value>
                <Value>{p < 0.001 ? "<0.001" : p.toFixed(3)}</Value>
              </tr>
            );
          })}
        </Table>
      ) : (
        <Table
          caption={exploratory?.label ?? ""}
          head={["Task", "Comparison", "Variant", "Reference", "Difference", "95% interval"]}
        >
          {exploratory?.rows(data).map((row) => (
            <tr key={`${row.variant}-${row.task}-${row.reference}`} className="border-t border-line/70">
              <Name>{TASKS[row.task]?.name ?? row.task}</Name>
              <td className="py-1.5 pl-4 text-[12.5px] whitespace-nowrap text-ink-2">
                {systemName(row.variant)} <span className="text-ink-3">minus</span> {systemName(row.reference)}
              </td>
              <Value>{points(row.headline)}</Value>
              <Value>{points(row.reference_headline)}</Value>
              <Value strong>{signed(row.difference)}</Value>
              <Value>
                {signed(row.low)} to {signed(row.high)}
              </Value>
            </tr>
          ))}
        </Table>
      )}
    </Section>
  );
}

const EXTERNAL_NAMES: Record<string, string> = {
  "released-v2": "Sorani NER v2, all data",
  "lexicon:ckb-ner": "Lexicon",
  "linear:ckb-ner": "Linear",
  "lexicon:ckb-ner-full": "Lexicon, all data",
  "linear:ckb-ner-full": "Linear, all data",
};

function externalName(id: string): string {
  const run = /^(.+)-s(\d+)$/.exec(id);
  return EXTERNAL_NAMES[id] ?? (run ? `${systemName(run[1]!)}, seed ${run[2]}` : id);
}

function External({ data }: { data: BenchmarksResponse }) {
  const rows = Object.entries(data.external).sort(([, a], [, b]) => b.agackner.headline - a.agackner.headline);
  if (!rows.length) return null;
  return (
    <Section title="Sorani NER against human labels" note="Micro F1 on persons, locations and organizations. All systems were trained on Adyan, whose labels are mostly automatic. A better score there does not mean a better score on human labels.">
      <Table caption="Sorani NER against human labels" head={["System", "Adyan test", "AgaCKNER", "95% interval", "Boundaries only"]}>
        {rows.map(([name, value]) => (
          <tr key={name} className="border-t border-line/70">
            <Name>{externalName(name)}</Name>
            <Value>{points(value.adyan_test_three_types.headline)}</Value>
            <Value strong>{points(value.agackner.headline)}</Value>
            <Value>
              {points(value.agackner.confidence_interval_95.low)}–{points(value.agackner.confidence_interval_95.high)}
            </Value>
            <Value>{points(value.agackner.boundary_only_f1)}</Value>
          </tr>
        ))}
      </Table>
    </Section>
  );
}
