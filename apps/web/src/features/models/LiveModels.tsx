import { useCallback, useEffect } from "react";

import { StatusBadge, Tag } from "../../components/StatusBadge";
import { useLatestRequest } from "../../hooks/useLatestRequest";
import { api } from "../../lib/api";
import { formatNumber } from "../../lib/format";
import type { LiveStatus } from "../live/protocol";

/** The external models of the Live page. Older servers have none and the part is absent. */
export function LiveModels() {
  const { data, run } = useLatestRequest<LiveStatus>();
  const load = useCallback(() => void run((signal) => api.live(signal)), [run]);
  useEffect(load, [load]);
  if (!data?.models.length) return null;
  return (
    <section aria-labelledby="live-heading" className="mt-10">
      <h2 id="live-heading" className="mb-3 text-[13px] font-medium text-ink-3">
        Live speech translation
      </h2>
      <ul className="divide-y divide-line rounded-xl border border-line bg-surface shadow-card">
        {data.models.map((model) => (
          <li key={model.id} className="p-5">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
              <h3 className="text-[14.5px] font-semibold">
                <a href={model.url} target="_blank" rel="noreferrer" className="rounded-sm hover:text-accent-strong">
                  {model.title}
                </a>
              </h3>
              <StatusBadge tone={data.available ? "ready" : "muted"}>{data.available ? (data.loaded ? "Ready" : "Installed") : "Unavailable"}</StatusBadge>
              {!model.commercial_use && <Tag>Non-commercial use only</Tag>}
            </div>
            <p className="mt-1.5 text-[12px] text-ink-3">
              {model.role} · {model.publisher} · {model.license} · {formatNumber(model.megabytes)} MB
            </p>
          </li>
        ))}
      </ul>
      {data.reason && <p className="mt-3 text-[12.5px] text-ink-3">{data.reason}</p>}
    </section>
  );
}
