import { useCallback, useEffect, type ReactNode } from "react";

import { Button } from "../components/Button";
import { useLatestRequest } from "../hooks/useLatestRequest";
import { api } from "../lib/api";
import type { BenchmarksResponse, Comparison, Interval } from "../lib/types";

const TASKS: Record<string, { name: string; metric: string }> = {
  "ckb-ner": { name: "Sorani NER", metric: "Micro entity F1, lexicon-generated labels" },
  "kmr-ner": { name: "Kurmanji NER", metric: "Micro entity F1" },
  "ckb-pos": { name: "Sorani POS", metric: "Accuracy, 8 tags" },
  "kmr-pos@ud": { name: "Kurmanji POS, UD", metric: "Accuracy, 17 tags" },
  "kmr-pos@bezeyni": { name: "Kurmanji POS, Bezeyni", metric: "Accuracy, 17 tags" },
  lid: { name: "Language identification", metric: "Accuracy, 7 classes" },
};
const BASELINES: Record<string, string> = { lexicon: "Lexicon baseline", linear: "Linear baseline" };

const points = (value: number) => (100 * value).toFixed(2);
const signed = (value: number) => `${value >= 0 ? "+" : "−"}${Math.abs(100 * value).toFixed(2)}`;

interface Row {
  name: string;
  mean: number;
  std: number | null;
  interval: Interval;
  runs: number | null;
}

function rowsFor(data: BenchmarksResponse, task: string): Row[] {
  const [base, part] = task.split("@") as [string, string | undefined];
  const systems = Object.entries(data.scores[task] ?? {}).map(([name, score]) => ({
    name,
    mean: score.mean,
    std: score.std,
    interval: score.test_sampling_interval_95,
    runs: Object.keys(score.seeds).length,
  }));
  const baselines = Object.entries(BASELINES).flatMap(([key, name]) => {
    const value = data.classical[base]?.[part ? `${key}@${part}` : key];
    return value ? [{ name, mean: value.headline, std: null, interval: value.interval, runs: null }] : [];
  });
  return [...systems, ...baselines].sort((a, b) => b.mean - a.mean);
}

export function BenchmarksPage() {
  const { status, data, error, run } = useLatestRequest<BenchmarksResponse>();
  const load = useCallback(() => void run((signal) => api.benchmarks(signal)), [run]);
  useEffect(load, [load]);

  return (
    <div>
      <div className="mb-8">
        <h1 className="text-[22px] leading-tight font-semibold tracking-[-0.02em]">Benchmarks</h1>
        <p className="mt-1 max-w-[72ch] text-[14px] text-ink-3">
          Results of the multitask-v1 study, in percent. Intervals are 95% bootstrap intervals over sentences.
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
      {data && <Results data={data} />}
    </div>
  );
}

function Results({ data }: { data: BenchmarksResponse }) {
  const external = Object.entries(data.external);
  return (
    <div className="space-y-8">
      <p className="rounded-lg bg-wash px-3 py-2.5 text-[13px] text-ink-2">
        {data.split === "test"
          ? "Scores on held-out test data. Each locked model was evaluated once."
          : "Preliminary scores on development data. Test data has not been evaluated."}
        {data.missing_runs.length > 0 && ` ${data.missing_runs.length} planned ${data.missing_runs.length === 1 ? "run is" : "runs are"} missing.`}
      </p>
      {Object.keys(TASKS)
        .filter((task) => data.scores[task])
        .map((task) => (
          <Section key={task} title={TASKS[task]!.name} note={TASKS[task]!.metric}>
            <ScoreTable rows={rowsFor(data, task)} caption={TASKS[task]!.name} />
          </Section>
        ))}
      {data.primary.length > 0 && (
        <Section title="Joint model compared with separate models" note="Difference in points; p corrected with Holm's method">
          <ComparisonTable rows={data.primary} />
        </Section>
      )}
      {external.length > 0 && (
        <Section title="Sorani NER against human labels" note="Micro F1 on persons, locations and organizations">
          <Table caption="Sorani NER against human labels" head={["System", "Adyan test", "AgaCKNER", "95% interval"]}>
            {external
              .sort(([, a], [, b]) => b.agackner.headline - a.agackner.headline)
              .map(([name, value]) => (
                <tr key={name} className="border-t border-line/70">
                  <Name>{name}</Name>
                  <Number>{points(value.adyan_test_three_types.headline)}</Number>
                  <Number strong>{points(value.agackner.headline)}</Number>
                  <Number>
                    {points(value.agackner.confidence_interval_95.low)}–{points(value.agackner.confidence_interval_95.high)}
                  </Number>
                </tr>
              ))}
          </Table>
        </Section>
      )}
    </div>
  );
}

function Section({ title, note, children }: { title: string; note: string; children: ReactNode }) {
  return (
    <section aria-label={title} className="rounded-xl border border-line bg-surface p-5 shadow-card">
      <h2 className="text-[15px] font-semibold tracking-[-0.01em]">{title}</h2>
      <p className="mt-0.5 mb-3 text-[12.5px] text-ink-3">{note}</p>
      <div className="overflow-x-auto">{children}</div>
    </section>
  );
}

function Table({ caption, head, children }: { caption: string; head: string[]; children: ReactNode }) {
  return (
    <table className="w-full text-left text-[13px]">
      <caption className="sr-only">{caption}</caption>
      <thead>
        <tr className="text-[11.5px] text-ink-3">
          {head.map((label, index) => (
            <th key={label} scope="col" className={index ? "py-2 pl-4 text-right font-medium" : "py-2 font-medium"}>
              {label}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>{children}</tbody>
    </table>
  );
}

function Name({ children }: { children: ReactNode }) {
  return (
    <th scope="row" className="py-1.5 font-mono text-[12px] font-normal whitespace-nowrap">
      {children}
    </th>
  );
}

function Number({ children, strong }: { children: ReactNode; strong?: boolean }) {
  return (
    <td className={`tabular py-1.5 pl-4 text-right whitespace-nowrap ${strong ? "font-semibold" : "text-ink-2"}`}>
      {children}
    </td>
  );
}

function ScoreTable({ rows, caption }: { rows: Row[]; caption: string }) {
  return (
    <Table caption={caption} head={["System", "Mean", "SD over seeds", "95% interval", "Runs"]}>
      {rows.map((row) => (
        <tr key={row.name} className="border-t border-line/70">
          <Name>{row.name}</Name>
          <Number strong>{points(row.mean)}</Number>
          <Number>{row.std === null ? "—" : points(row.std)}</Number>
          <Number>
            {points(row.interval.low)}–{points(row.interval.high)}
          </Number>
          <Number>{row.runs ?? "—"}</Number>
        </tr>
      ))}
    </Table>
  );
}

function ComparisonTable({ rows }: { rows: Comparison[] }) {
  return (
    <Table caption="Joint model compared with separate models" head={["Task", "Difference", "95% interval", "Corrected p"]}>
      {rows.map((row) => (
        <tr key={row.task} className="border-t border-line/70">
          <th scope="row" className="py-1.5 font-normal">
            {TASKS[row.task]?.name ?? row.task}
          </th>
          <Number strong>{signed(row.difference)}</Number>
          <Number>
            {signed(row.low)} to {signed(row.high)}
          </Number>
          <Number>{row.p_holm === null ? "—" : row.p_holm < 0.001 ? "<0.001" : row.p_holm.toFixed(3)}</Number>
        </tr>
      ))}
    </Table>
  );
}
