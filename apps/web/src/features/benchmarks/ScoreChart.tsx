import { cx } from "../../lib/cx";
import { points, signed, ticks, type PairedResult, type System } from "./systems";

interface Props {
  systems: System[];
  /** The registered paired result of two systems, if there is one. */
  paired: (left: string, right: string) => PairedResult | null;
  reference: string | null;
  onReference: (id: string | null) => void;
}

/** One row per system: mean, 95% interval and single seeds on a shared scale. */
export function ScoreChart({ systems, paired, reference, onReference }: Props) {
  const values = systems.flatMap((s) => [s.interval.low, s.interval.high, s.mean, ...s.seeds]).map((v) => 100 * v);
  const marks = ticks(Math.min(...values), Math.max(...values));
  const start = marks[0]!;
  const end = marks[marks.length - 1]!;
  const at = (value: number) => `${(100 * (100 * value - start)) / (end - start)}%`;
  const chosen = systems.find((s) => s.id === reference) ?? null;

  return (
    <div>
      <div className="mb-3 flex flex-wrap items-center gap-x-5 gap-y-1.5 text-[12px] text-ink-2">
        {systems.some((s) => !s.neural) && (
          <>
            <Key neural label="Neural network" />
            <Key label="No neural network" />
          </>
        )}
        <span className="flex items-center gap-1.5">
          <span aria-hidden className="size-1 rounded-full bg-ink-3" />
          Single seed
        </span>
      </div>
      <ul aria-label="Systems, best first">
        {systems.map((system, index) => {
          const active = system.id === reference;
          const result = chosen && !active ? paired(system.id, chosen.id) : null;
          return (
            <li key={system.id} className="group relative">
              <button
                type="button"
                aria-pressed={active}
                onClick={() => onReference(active ? null : system.id)}
                className={cx(
                  "grid w-full grid-cols-[minmax(0,1fr)_auto] items-center gap-x-4 rounded-md px-2 py-1.5 text-left sm:grid-cols-[13rem_minmax(0,1fr)_7.5rem]",
                  "transition-colors duration-150 hover:bg-wash",
                  active && "bg-accent-soft hover:bg-accent-soft",
                )}
              >
                <span className="truncate text-[13px]">{system.name}</span>
                <span className="relative h-6 max-sm:order-last max-sm:col-span-2">
                  {marks.map((mark) => (
                    <span key={mark} aria-hidden className="absolute inset-y-0 w-px bg-line" style={{ left: at(mark / 100) }} />
                  ))}
                  {chosen && (
                    <span
                      aria-hidden
                      className="absolute inset-y-0 border-l-[1.5px] border-dashed border-ink-2"
                      style={{ left: at(chosen.mean) }}
                    />
                  )}
                  <span
                    aria-hidden
                    className={cx("absolute top-1/2 h-0.5 -translate-y-1/2 rounded-full", system.neural ? "bg-series-1" : "bg-series-2")}
                    style={{ left: at(system.interval.low), right: `calc(100% - ${at(system.interval.high)})` }}
                  />
                  {system.seeds.length > 1 &&
                    system.seeds.map((seed, i) => (
                      <span
                        key={i}
                        aria-hidden
                        className="absolute top-[82%] size-1 -translate-x-1/2 -translate-y-1/2 rounded-full bg-ink-3"
                        style={{ left: at(seed) }}
                      />
                    ))}
                  <span
                    aria-hidden
                    className={cx(
                      "absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 ring-2 ring-surface",
                      system.neural ? "rounded-full bg-series-1" : "rotate-45 bg-series-2",
                    )}
                    style={{ left: at(system.mean) }}
                  />
                </span>
                <span className="tabular text-right text-[13px] whitespace-nowrap">
                  <span className="font-semibold">{points(system.mean)}</span>
                  {chosen && (
                    <span className="ml-2 inline-block w-12 text-[12px] text-ink-3">
                      {active ? "ref." : signed(system.mean - chosen.mean)}
                    </span>
                  )}
                </span>
              </button>
              <Details system={system} reference={chosen} paired={result} above={index >= systems.length - 2 && systems.length > 3} />
            </li>
          );
        })}
      </ul>
      <div aria-hidden className="mt-1 grid gap-x-4 px-2 sm:grid-cols-[13rem_minmax(0,1fr)_7.5rem]">
        <span className="max-sm:hidden" />
        <span className="tabular relative h-4 text-[11px] text-ink-3">
          {marks.map((mark) => (
            <span key={mark} className="absolute -translate-x-1/2" style={{ left: at(mark / 100) }}>
              {mark}
            </span>
          ))}
        </span>
      </div>
      <p className="mt-3 text-[12px] text-ink-3">
        Select a system to compare the others with it. The scale does not start at zero.
      </p>
    </div>
  );
}

function Key({ neural, label }: { neural?: boolean; label: string }) {
  return (
    <span className="flex items-center gap-1.5">
      <span aria-hidden className={cx("size-2", neural ? "rounded-full bg-series-1" : "rotate-45 bg-series-2")} />
      {label}
    </span>
  );
}

/** Shown on hover and keyboard focus. The same values are in the table view. */
function Details(props: { system: System; reference: System | null; paired: PairedResult | null; above: boolean }) {
  const { system, reference, paired, above } = props;
  const other = reference && reference.id !== system.id;
  return (
    <div
      role="presentation"
      className={cx(
        "pointer-events-none invisible absolute left-2 z-20 w-72 rounded-lg border border-line bg-surface p-3 text-[12px] opacity-0 shadow-pop transition-opacity duration-150 sm:left-56",
        "group-hover:visible group-hover:opacity-100 group-has-[:focus-visible]:visible group-has-[:focus-visible]:opacity-100",
        above ? "bottom-full mb-1" : "top-full mt-1",
      )}
    >
      <p className="tabular">
        <span className="text-[15px] font-semibold">{points(system.mean)}</span>
        <span className="ml-1.5 text-ink-3">
          95% interval {points(system.interval.low)}–{points(system.interval.high)}
        </span>
      </p>
      {system.seeds.length > 0 && <p className="tabular mt-1 text-ink-2">Seeds {system.seeds.map(points).join(", ")}</p>}
      {system.macro !== null && <p className="tabular mt-1 text-ink-2">Macro F1 {points(system.macro)}</p>}
      {other && (
        <p className="tabular mt-1 text-ink-2">
          {signed(system.mean - reference.mean)} against {reference.name}
          {paired
            ? `, paired interval ${signed(paired.low)} to ${signed(paired.high)}`
            : ". This pair was not registered for testing."}
        </p>
      )}
      <p className="mt-1 font-mono text-[11px] text-ink-3">{system.id}</p>
    </div>
  );
}
