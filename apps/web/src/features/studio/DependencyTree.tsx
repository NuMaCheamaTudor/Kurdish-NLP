import { cx } from "../../lib/cx";
import type { Token } from "../../lib/types";
import { isRoot, layoutArcs, meaning } from "./tree";

const ROW = 30;
const RADIUS = 5;

interface DependencyTreeProps {
  tokens: Token[];
  direction: "rtl" | "ltr";
  selected: number | null;
  onSelect: (index: number) => void;
}

/**
 * One word per line with arcs at the side, from each head to its dependents. This
 * fits long sentences into a narrow panel and works in both writing directions.
 */
export function DependencyTree({ tokens, direction, selected, onSelect }: DependencyTreeProps) {
  const arcs = layoutArcs(tokens);
  const levels = Math.max(0, ...arcs.map((arc) => arc.level)) + 1;
  const step = Math.min(11, 120 / levels);
  const width = 14 + levels * step + 4;
  const middle = (row: number) => row * ROW + ROW / 2;
  const related = (arc: (typeof arcs)[number]) => arc.dependent === selected || arc.head === selected;
  const byIndex = new Map(tokens.map((token) => [token.index, token]));

  return (
    <div dir={direction} className="relative" style={{ minHeight: tokens.length * ROW }}>
      <ol aria-label="Dependency tree" className="relative">
        {tokens.map((token) => {
          const head = isRoot(token) ? null : byIndex.get(token.head!);
          const relation = token.dep ?? "dep";
          return (
            <li key={token.index} style={{ height: ROW, paddingInlineEnd: width }}>
              <button
                type="button"
                onClick={() => onSelect(token.index)}
                aria-pressed={selected === token.index}
                aria-label={head ? `${token.text}, ${relation} of ${head.text}` : `${token.text}, ${relation}`}
                className={cx(
                  "flex h-full w-full items-center gap-2 rounded-md px-1.5 text-start transition-colors duration-150",
                  selected === token.index ? "bg-wash" : "hover:bg-wash/60",
                )}
              >
                <span className="min-w-0 flex-1 truncate text-[14px] [unicode-bidi:isolate]">{token.text}</span>
                <span
                  dir="ltr"
                  title={meaning(relation)}
                  className={cx("shrink-0 font-mono text-[10.5px]", isRoot(token) ? "font-medium text-ink" : "text-ink-2")}
                >
                  {relation}
                </span>
              </button>
            </li>
          );
        })}
      </ol>
      <svg
        aria-hidden
        width={width}
        height={tokens.length * ROW}
        className="pointer-events-none absolute inset-y-0 end-0"
        // Drawn for text that starts on the left; mirrored for Sorani.
        style={direction === "rtl" ? { transform: "scaleX(-1)" } : undefined}
      >
        {[...arcs].sort((a, b) => Number(related(a)) - Number(related(b))).map((arc) => {
          const x = 14 + arc.level * step + step / 2;
          const turn = arc.to > arc.from ? RADIUS : -RADIUS;
          // Lines leave a word beside its middle, where the arrow to it ends.
          const [y1, y2] = [middle(arc.from) + turn, middle(arc.to)];
          const active = related(arc);
          return (
            <g key={arc.dependent} className={active ? "text-accent" : "text-compare"}>
              <path
                d={`M2,${y1} H${x - RADIUS} Q${x},${y1} ${x},${y1 + turn} V${y2 - turn} Q${x},${y2} ${x - RADIUS},${y2} H7`}
                fill="none"
                stroke="currentColor"
                strokeWidth={active ? 2 : 1.25}
              />
              <path d={`M2,${y2} l6,-3.5 v7 z`} fill="currentColor" />
            </g>
          );
        })}
      </svg>
    </div>
  );
}
