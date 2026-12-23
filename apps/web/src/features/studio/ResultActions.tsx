import { Download } from "lucide-react";

import { Button } from "../../components/Button";
import { download, toCsv, toJson } from "../../lib/export";
import type { AnalyzeResponse } from "../../lib/types";

/** Export the result exactly as the API returned it. */
export function ResultActions({ text, response }: { text: string; response: AnalyzeResponse }) {
  const name = `kurdish-nlp-${response.task}-${response.language.code}`;
  return (
    <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-line pt-4">
      <Download aria-hidden className="size-3.5 text-ink-3" strokeWidth={1.75} />
      <Button size="sm" onClick={() => download(`${name}.json`, "application/json", toJson(text, response))}>
        Export JSON
      </Button>
      {/* The byte order mark lets spreadsheet programs detect UTF-8. */}
      <Button size="sm" onClick={() => download(`${name}.csv`, "text/csv", `\ufeff${toCsv(response)}`)}>
        Export CSV
      </Button>
    </div>
  );
}
