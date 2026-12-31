import { cx } from "../../lib/cx";
import { LANGUAGE, type Target } from "./protocol";
import { clock } from "./subtitles";
import type { Segment } from "./transcript";

export function TranscriptList({ segments, targets }: { segments: Segment[]; targets: Target[] }) {
  return (
    <ol className="divide-y divide-line">
      {segments.map((segment) => (
        <TranscriptRow key={segment.key} segment={segment} targets={segment.targets.length ? segment.targets : targets} />
      ))}
    </ol>
  );
}

function TranscriptRow({ segment, targets }: { segment: Segment; targets: Target[] }) {
  const { language, final } = segment;
  const unstable = segment.text.slice(segment.stable.length);
  return (
    <li
      data-testid={final ? "final-segment" : "partial-segment"}
      className={cx("grid gap-x-6 gap-y-2 px-5 py-4 sm:grid-cols-[6.5rem_minmax(0,1fr)]", !final && "bg-wash/60")}
    >
      <div className="flex gap-2 text-[12px] text-ink-3 sm:flex-col sm:gap-0.5">
        <span className="tabular font-mono">{clock(segment.start).slice(3, 8)}</span>
        <span>{LANGUAGE[language].name}</span>
        {!final && <span className="font-medium text-accent-strong">Listening…</span>}
        {segment.delay !== null && <span className="tabular">{segment.delay.toFixed(1)} s delay</span>}
      </div>
      <div className="min-w-0">
        <p lang={language} dir={LANGUAGE[language].dir} className={cx("text-[15px] leading-relaxed", final ? "text-ink" : "text-ink-2")}>
          {segment.stable}
          {unstable && <span className="text-ink-3">{unstable}</span>}
        </p>
        <dl className="mt-1.5 space-y-1.5">
          {targets.map((target) => {
            const translation = segment.translations[target];
            return (
              <div key={target} className="grid grid-cols-[4.5rem_minmax(0,1fr)] items-baseline gap-x-3">
                <dt className="text-[12px] text-ink-3">{LANGUAGE[target].name}</dt>
                <dd
                  lang={target}
                  dir={LANGUAGE[target].dir}
                  data-final={translation?.final ?? false}
                  className={cx("text-[16px] leading-relaxed", translation?.final ? "font-medium text-ink" : "text-ink-3")}
                >
                  {translation?.text ??
                    (translation ? (
                      <span dir="ltr" lang="en" className="text-[13px] font-normal text-danger">
                        Translation failed
                      </span>
                    ) : (
                      "…"
                    ))}
                </dd>
              </div>
            );
          })}
        </dl>
      </div>
    </li>
  );
}
