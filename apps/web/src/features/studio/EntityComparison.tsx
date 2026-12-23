import { GitCompareArrows, LoaderCircle } from "lucide-react";
import { useEffect } from "react";

import { Button } from "../../components/Button";
import { useLatestRequest } from "../../hooks/useLatestRequest";
import { api } from "../../lib/api";
import type { AnalyzeResponse, Entity, ModelInfo } from "../../lib/types";
import { EntityResult } from "./EntityResult";

const key = (entity: Entity) => `${entity.start}-${entity.end}-${entity.label}`;

interface EntityComparisonProps {
  text: string;
  response: AnalyzeResponse;
  models: ModelInfo[];
}

/** Run a second installed model on the same text and language. */
export function EntityComparison({ text, response, models }: EntityComparisonProps) {
  const { status, data, error, run, reset } = useLatestRequest<AnalyzeResponse>();
  const current = response.entities!;
  const language = response.language.code;
  const other = models.find(
    (model) =>
      model.task === "entities" &&
      model.status !== "unavailable" &&
      model.id !== current.model.id &&
      model.languages.includes(language),
  );

  // A new primary result makes an earlier comparison meaningless.
  useEffect(() => reset(), [response, reset]);
  if (!other) return null;

  const second = data?.entities ?? null;
  const left = new Set(current.entities.map(key));
  const shared = second ? second.entities.filter((entity) => left.has(key(entity))).length : 0;

  return (
    <div className="mt-4 border-t border-line pt-4">
      {!second && (
        <Button
          size="sm"
          disabled={status === "loading"}
          onClick={() =>
            void run((signal) => api.analyze({ text, task: "entities", language, task_model: other.id }, signal))
          }
        >
          {status === "loading" ? (
            <LoaderCircle aria-hidden className="size-3.5 animate-spin" />
          ) : (
            <GitCompareArrows aria-hidden className="size-3.5" />
          )}
          Compare with {other.name}
        </Button>
      )}
      {status === "error" && (
        <p role="alert" className="mt-2 text-[12.5px] text-danger">
          {error?.message}
        </p>
      )}
      {second && (
        <section aria-label={`Comparison with ${second.model.name}`}>
          <p className="mb-3 text-[12.5px] text-ink-2">
            Same span and label in both: <span className="tabular font-medium">{shared}</span>. Only{" "}
            {current.model.name}: <span className="tabular font-medium">{current.entities.length - shared}</span>. Only{" "}
            {second.model.name}: <span className="tabular font-medium">{second.entities.length - shared}</span>.
          </p>
          <EntityResult text={text} result={second} />
        </section>
      )}
    </div>
  );
}
