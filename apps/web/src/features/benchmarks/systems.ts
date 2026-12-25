import type { BenchmarksResponse, Comparison, Interval } from "../../lib/types";

export const TASKS: Record<string, { name: string; metric: string; note?: string }> = {
  "ckb-ner": {
    name: "Sorani NER",
    metric: "Micro entity F1",
    note: "Labels come mostly from a lexicon. Systems are trained on 6,223 of 17,396 records, to match Kurmanji, unless marked “all data”.",
  },
  "kmr-ner": { name: "Kurmanji NER", metric: "Micro entity F1" },
  "ckb-pos": { name: "Sorani POS", metric: "Accuracy, 8 tags" },
  "kmr-pos@ud": {
    name: "Kurmanji POS (UD)",
    metric: "Accuracy, 17 tags",
    note: "Only 119 Kurmanji training sentences exist, from another variety.",
  },
  "kmr-pos@bezeyni": { name: "Kurmanji POS (Bezeyni)", metric: "Accuracy, 17 tags" },
  lid: {
    name: "Language ID",
    metric: "Accuracy, 7 classes",
    note: "The joint model saw 2,800 training texts, the two classifiers 99,819.",
  },
};

const ARMS: Record<string, string> = {
  joint: "Joint, all tasks",
  "single-ckb-ner": "Single task",
  "single-kmr-ner": "Single task",
  "single-ckb-pos": "Single task",
  "single-kmr-pos": "Kurmanji only",
  "ner-shared": "Shared, both NER tasks",
  "pos-donors": "Persian + Turkish",
  "pos-donors-kmr": "Persian + Turkish + Kurmanji",
  "pos-ckb-kmr": "Sorani + Kurmanji",
  "pos-shared": "All four POS corpora",
  "pos-shared-latin": "All four, Sorani romanized",
  "kmr-ner-from-v2": "From Sorani NER v2",
  "joint-uncertainty": "Learned loss weights",
  "joint-uniform": "Equal batches per task",
  "joint-no-lid": "Without language ID",
  "single-ckb-ner-10-passes": "Single task, 10 passes",
  "single-ckb-pos-10-passes": "Single task, 10 passes",
  "single-kmr-ner-10-passes": "Single task, 10 passes",
  "pos-donors-kmr-10-passes": "Persian + Turkish + Kurmanji, 10 passes",
  "joint-10-passes": "Joint, all tasks, 10 passes",
  linear: "Linear",
  crf: "CRF",
  lexicon: "Lexicon",
};

export function systemName(id: string): string {
  const sized = /^kmr-ner-(\d+)(-from-v2)?$/.exec(id);
  if (sized) return `${Number(sized[1]).toLocaleString("en-US")} sentences${sized[2] ? ", from Sorani v2" : ""}`;
  return ARMS[id] ?? id;
}

export interface System {
  /** Unique within a task; the arm or baseline identifier. */
  id: string;
  name: string;
  neural: boolean;
  mean: number;
  std: number | null;
  macro: number | null;
  seeds: number[];
  interval: Interval;
}

export function systemsFor(data: BenchmarksResponse, task: string): System[] {
  const [base, part] = task.split("@") as [string, string | undefined];
  const neural = Object.entries(data.scores[task] ?? {}).map(([id, score]) => ({
    id,
    name: systemName(id),
    neural: true,
    mean: score.mean,
    std: score.std,
    macro: score.macro_f1_mean,
    seeds: Object.values(score.seeds),
    interval: score.test_sampling_interval_95,
  }));
  const baselines = [base, `${base}-full`].flatMap((pool) =>
    Object.entries(data.classical[pool] ?? {}).flatMap(([key, value]) => {
      // "linear@ud" is the UD part; a bare "linear" there covers all Kurmanji data.
      const [system, slice] = key.split("@") as [string, string | undefined];
      if (slice !== part) return [];
      const full = pool !== base;
      return [{
        id: full ? `${system}-full` : system,
        name: `${systemName(system)}${full ? ", all data" : ""}`,
        neural: false,
        mean: value.headline,
        std: null,
        macro: null,
        seeds: [],
        interval: value.interval,
      }];
    }),
  );
  return [...neural, ...baselines].sort((a, b) => b.mean - a.mean);
}

export interface PairedResult {
  difference: number;
  low: number;
  high: number;
}

/** The registered paired comparison of two systems, if the study has one. */
export function pairedResult(data: BenchmarksResponse, task: string, left: string, right: string): PairedResult | null {
  const all: Comparison[] = [...data.primary, ...data.secondary, ...data.against_baselines];
  for (const row of all) {
    if (row.task !== task) continue;
    if (row.left === left && row.right === right) return { difference: row.difference, low: row.low, high: row.high };
    if (row.left === right && row.right === left) return { difference: -row.difference, low: -row.high, high: -row.low };
  }
  return null;
}

export const points = (value: number) => (100 * value).toFixed(2);
export const signed = (value: number) => {
  const text = Math.abs(100 * value).toFixed(2);
  return text === "0.00" ? "0.00" : `${value > 0 ? "+" : "−"}${text}`;
};

/** Round tick positions covering [low, high], in percent. */
export function ticks(low: number, high: number, wanted = 5): number[] {
  const span = Math.max(high - low, 0.5);
  const step = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 25].find((s) => span / s <= wanted) ?? 50;
  const first = Math.max(0, Math.floor(low / step) * step);
  const last = Math.min(100, Math.ceil(high / step) * step);
  const count = Math.round((last - first) / step);
  return Array.from({ length: count + 1 }, (_, i) => Number((first + i * step).toFixed(2)));
}
