import { ArrowUpRight } from "lucide-react";

import { Tag } from "../../components/StatusBadge";
import { formatNumber } from "../../lib/format";
import type { Dataset } from "../../lib/types";

const QUALITY: Record<Dataset["label_quality"], string> = {
  human: "Human labels",
  corrected: "Corrected machine labels",
  silver: "Mostly automatic labels",
  source: "Labels from the source",
  derived: "Derived from human glosses",
  none: "No labels",
};

export function DatasetList({ datasets }: { datasets: Dataset[] }) {
  return (
    <ul className="divide-y divide-line">
      {datasets.map((item) => (
        <li key={item.release} className="grid gap-x-8 gap-y-1 py-3.5 first:pt-0 last:pb-0 sm:grid-cols-[minmax(0,1fr)_auto]">
          <div className="min-w-0">
            <h3 className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[14px] font-semibold">
              <a
                href={item.reference}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 rounded-sm transition-colors duration-150 hover:text-accent-strong"
              >
                {item.title}
                <ArrowUpRight aria-hidden className="size-3.5 text-ink-3" />
              </a>
              <Tag className={item.label_quality === "silver" ? "border-warn-line bg-warn-soft text-warn" : undefined}>
                {QUALITY[item.label_quality]}
              </Tag>
            </h3>
            <p className="mt-0.5 text-[12.5px] text-ink-3">
              {item.task} · {item.language} · {item.script} script · {item.license}
            </p>
            <p className="mt-1 text-[12.5px] text-ink-2">
              {item.labels_made_by}. {item.caution}
            </p>
          </div>
          <dl className="tabular flex gap-5 text-[12.5px] sm:text-right">
            {(["train", "dev", "test"] as const).map((split) => (
              <div key={split}>
                <dt className="text-[11.5px] text-ink-3 capitalize">{split}</dt>
                <dd>{item.records[split] ? formatNumber(item.records[split]) : "—"}</dd>
              </div>
            ))}
          </dl>
        </li>
      ))}
    </ul>
  );
}
