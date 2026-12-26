// Types mirroring the FastAPI schemas in apps/api/app/schemas.

export type Task = "language" | "entities" | "grammar";
export type PolicyName = "tuned" | "reference";
export type LanguageSetting = "auto" | string;

export interface Language {
  code: string; // "und" means inconclusive
  name: string;
  alt_name: string | null;
}

export interface LanguageDetail extends Language {
  kurdish: boolean;
  script: string;
  direction: "rtl" | "ltr" | "auto";
}

export interface ClassScore {
  code: string;
  name: string;
  score: number;
}

export interface ModelRef {
  id: string;
  name: string;
  identifier: string;
  version: string;
}

export interface PolicyInfo {
  name: PolicyName;
  calibrated: boolean;
  confidence_threshold: number;
  margin_threshold: number;
  minimum_letter_count: number;
}

export interface Notice {
  code: string;
  severity: "info" | "warning";
  message: string;
}

export interface InputStats {
  characters: number;
  letters: number;
  words: number;
  script: string;
}

export interface DetectResponse {
  language: Language;
  is_reliable: boolean;
  abstained: boolean;
  reason: string | null;
  reason_message: string | null;
  confidence: number;
  margin: number;
  scores: ClassScore[];
  model: ModelRef;
  policy: PolicyInfo;
  score_semantics: string;
  warnings: Notice[];
  input: InputStats;
  elapsed_ms: number;
}

export interface TaskModelRef {
  id: string;
  name: string;
  version: string | null;
}

/** Offsets are Unicode code point offsets into the submitted text. */
export interface Entity {
  text: string;
  label: string;
  start: number;
  end: number;
  /** Uncalibrated; the lowest word probability in the span. */
  confidence?: number | null;
}

export interface EntitiesResult {
  model: TaskModelRef;
  labels: string[];
  entities: Entity[];
  metadata?: {
    archive_sha256: string;
    run_id: string;
    best_update: number;
    training_finished_at_update: number;
    dev_entity_f1: number;
    test_entity_f1: number;
    encoder_revision: string;
    device: string;
    offset_unit: "unicode_code_points";
  } | null;
}

export interface Token {
  index: number;
  text: string;
  start: number;
  end: number;
  lemma: string | null;
  pos: string | null;
  tag: string | null;
  morph: Record<string, string>;
  dep: string | null;
  head: number | null;
  confidence?: number | null;
}

export interface GrammarResult {
  model: TaskModelRef;
  sentences: { start: number; end: number }[];
  tokens: Token[];
}

export interface AnalyzeResponse {
  task: Task;
  language: Language & { mode: "auto" | "manual" };
  detection: DetectResponse | null;
  entities: EntitiesResult | null;
  grammar: GrammarResult | null;
}

export interface InternalTestMetrics {
  scope: "internal";
  dataset: string;
  records: number | null;
  macro_f1: number;
  accuracy: number | null;
}

export interface ExternalBenchmark {
  name: string;
  description: string;
  records: number | null;
  expected_label: string;
  recall: number;
  correct: number | null;
}

export interface Evaluation {
  dataset: string;
  metric: string;
  score: number;
  records: number | null;
  /** How the reference labels were made. */
  labels: string;
}

export interface ModelInfo {
  id: string;
  name: string;
  full_name: string;
  task: Task;
  description: string;
  languages: string[];
  status: "ready" | "installed" | "unavailable";
  default: boolean;
  unavailable_reasons: string[];
  identifier: string | null;
  version: string | null;
  experiment: string | null;
  framework: string | null;
  size_bytes: number | null;
  temperature: number | null;
  policies: PolicyInfo[];
  artifact_sha256: string | null;
  internal_test: InternalTestMetrics | null;
  external_benchmarks: ExternalBenchmark[];
  evaluations?: Evaluation[];
}

export interface TaskInfo {
  id: Task;
  name: string;
  available: boolean;
  message: string | null;
  languages: string[];
}

export interface ModelsResponse {
  models: ModelInfo[];
  tasks: TaskInfo[];
  languages: LanguageDetail[];
  limits: { max_text_chars: number };
  default_model: string | null;
  documentation_url: string;
}

export interface AnalyzeRequest {
  text: string;
  task: Task;
  language: LanguageSetting;
  model?: string;
  task_model?: string;
  policy?: PolicyName;
}

export interface DetectRequest {
  text: string;
  model?: string;
  policy?: PolicyName;
  top_k?: number;
}

export interface Interval {
  low: number;
  high: number;
}

export interface SystemScore {
  mean: number;
  std: number | null;
  seeds: Record<string, number>;
  macro_f1_mean: number;
  test_sampling_interval_95: Interval;
}

export interface Comparison {
  question: string;
  task: string;
  left: string;
  right: string;
  difference: number;
  low: number;
  high: number;
  p_two_sided: number;
  p_holm: number | null;
  interval_with_seeds: Interval | null;
  difference_by_seed: number[];
}

export interface Ablation {
  variant: string;
  seed: number;
  task: string;
  headline: number;
  reference: string;
  reference_headline: number;
  difference: number;
  low: number;
  high: number;
}

export interface StudyScore {
  mean: number;
  std: number | null;
  seeds: Record<string, number>;
  sampling_interval_95: Interval;
  precision: number | null;
  recall: number | null;
}

export interface StudyComparison {
  question: string;
  board: string;
  left: string;
  right: string;
  difference: number;
  low: number;
  high: number;
  p_holm: number;
  interval_with_seeds: Interval;
  difference_by_seed: number[];
}

/** Results of the distillation study. */
export interface DistillationResponse {
  split: "dev" | "test";
  missing_runs: string[];
  scores: Record<string, Record<string, StudyScore>>;
  comparisons: StudyComparison[];
  propagation: {
    teacher: string;
    systems: Record<
      string,
      {
        teacher_errors_repeated: { all: number; false_person: number };
        false_words: Record<string, number>;
        false_words_taught_by_the_labels: Record<string, number>;
      }
    >;
  } | null;
  /** Training on labels that were damaged on purpose; error rates on damaged words. */
  controlled: Record<string, { f1: number; seeds: number; false_person: number; wrong_type: number; missing: number }>;
  /** AgaCKNER before and after punctuation loses its entity labels. Added after the results were known. */
  punctuation: Record<
    string,
    { registered: number; without_punctuation: number; labelled_punctuation: number; person_precision: number; person_recall: number }
  >;
}

/** Held-out results of the data-centric study. Systems are named study/arm. */
export interface DataCentricResponse {
  missing_runs: string[];
  /** Arm chosen per group on development data. */
  selected: Record<string, string>;
  scores: Record<string, Record<string, StudyScore>>;
  comparisons: StudyComparison[];
  /** Data set, system, entity type. */
  by_type: Record<string, Record<string, Record<string, { precision: number; recall: number; f1: number }>>>;
}

export type ParserMetric = "upos" | "ufeats" | "uas" | "las" | "las_subtypes";

export interface ParserSummary {
  mean: Record<ParserMetric, number>;
  interval: Record<ParserMetric, [number, number]>;
}

export interface ParserResponse {
  release: string;
  sentences: number;
  words: number;
  systems: Record<string, { seeds: number; all_words: ParserSummary; without_punctuation: ParserSummary }>;
  relations: Record<string, { words: number; las: number }>;
}

export interface Dataset {
  release: string;
  title: string;
  task: string;
  language: string;
  script: string;
  license: string;
  reference: string;
  label_quality: "human" | "corrected" | "silver" | "source" | "derived" | "none";
  labels_made_by: string;
  caution: string;
  records: { train: number; dev: number; test: number };
}

export interface DatasetsResponse {
  datasets: Dataset[];
}

export interface BenchmarksResponse {
  split: "dev" | "test";
  missing_runs: string[];
  scores: Record<string, Record<string, SystemScore>>;
  classical: Record<string, Record<string, { headline: number; interval: Interval }>>;
  primary: Comparison[];
  secondary: Comparison[];
  against_baselines: Comparison[];
  ablations: Ablation[];
  external: Record<
    string,
    Record<"agackner" | "adyan_test_three_types", { headline: number; boundary_only_f1: number; confidence_interval_95: Interval }>
  >;
}
