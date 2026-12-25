import type { ReactNode } from "react";

import { cx } from "../../lib/cx";

export function Section({ title, note, children }: { title: string; note: string; children: ReactNode }) {
  return (
    <section aria-label={title} className="rounded-xl border border-line bg-surface p-5 shadow-card">
      <h2 className="text-[15px] font-semibold tracking-[-0.01em]">{title}</h2>
      <p className="mt-0.5 mb-4 max-w-[80ch] text-[12.5px] text-ink-3">{note}</p>
      {children}
    </section>
  );
}

export function Table({ caption, head, children }: { caption: string; head: string[]; children: ReactNode }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-left text-[13px]">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr className="text-[11.5px] text-ink-3">
            {head.map((label, index) => (
              <th
                key={index}
                scope="col"
                className={cx(
                  "py-2 font-medium whitespace-nowrap",
                  index > 0 && "pl-4",
                  index > 0 && label !== "Comparison" && label !== "Task" && "text-right",
                )}
              >
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>{children}</tbody>
      </table>
    </div>
  );
}

export function Name({ children }: { children: ReactNode }) {
  return (
    <th scope="row" className="py-1.5 text-[13px] font-normal whitespace-nowrap">
      {children}
    </th>
  );
}

export function Value({ children, strong }: { children: ReactNode; strong?: boolean }) {
  return (
    <td className={cx("tabular py-1.5 pl-4 text-right whitespace-nowrap", strong ? "font-semibold" : "text-ink-2")}>{children}</td>
  );
}
