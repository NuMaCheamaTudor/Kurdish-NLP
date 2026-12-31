import { Maximize, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";

import { IconButton } from "../../components/Button";
import { cx } from "../../lib/cx";
import { LANGUAGE, type Target } from "./protocol";
import type { Segment } from "./transcript";

/** The sentence being spoken with its translation, large enough to read from afar. */
export function SubtitleStage({ segments, targets, hint }: { segments: Segment[]; targets: Target[]; hint: string }) {
  const stageRef = useRef<HTMLDivElement>(null);
  const [large, setLarge] = useState(false);

  useEffect(() => {
    const update = () => setLarge(document.fullscreenElement === stageRef.current && stageRef.current !== null);
    document.addEventListener("fullscreenchange", update);
    return () => document.removeEventListener("fullscreenchange", update);
  }, []);

  useEffect(() => {
    if (!large) return;
    // Without the Fullscreen API (iPhone) the stage only covers the page.
    const leave = (event: KeyboardEvent) => event.key === "Escape" && setLarge(false);
    document.addEventListener("keydown", leave);
    return () => document.removeEventListener("keydown", leave);
  }, [large]);

  const open = async () => {
    try {
      await stageRef.current!.requestFullscreen();
    } catch {
      setLarge(true);
    }
  };
  const close = () => {
    if (document.fullscreenElement) void document.exitFullscreen();
    setLarge(false);
  };

  const shown = segments.slice(large ? -2 : -1);
  return (
    <div
      ref={stageRef}
      data-testid="stage"
      className={cx(
        "relative flex flex-col justify-end bg-ink text-white",
        large ? "fixed inset-0 z-50 px-[6vw] py-[7vh]" : "min-h-60 rounded-xl px-6 py-6 sm:px-8",
      )}
    >
      <div className="absolute top-3 right-3">
        <IconButton
          label={large ? "Leave fullscreen" : "Fullscreen subtitles"}
          tipAlign="end"
          className="text-white/70 hover:bg-white/10 hover:text-white"
          onClick={large ? close : open}
        >
          {large ? <X aria-hidden className="size-4" /> : <Maximize aria-hidden className="size-4" />}
        </IconButton>
      </div>
      {!shown.length && <p className={cx("text-white/65", large ? "text-[2.4vw]" : "text-[15px]")}>{hint}</p>}
      {shown.map((segment, i) => (
        <div key={segment.key} className={cx(i > 0 && "mt-[4vh]", large && i < shown.length - 1 && "opacity-50")}>
          <p
            lang={segment.language}
            dir={LANGUAGE[segment.language].dir}
            className={cx("text-white/70", large ? "text-[max(18px,1.9vw)]" : "text-[15px]", !segment.final && "italic")}
          >
            {segment.text}
          </p>
          {(segment.targets.length ? segment.targets : targets).map((target) => {
            const translation = segment.translations[target];
            if (!translation?.text) return null;
            return (
              <p
                key={target}
                lang={target}
                dir={LANGUAGE[target].dir}
                data-final={translation.final}
                className={cx(
                  "mt-2 leading-[1.45] font-medium",
                  large ? "text-[max(26px,3.4vw)]" : "text-[22px] sm:text-[25px]",
                  !translation.final && "text-white/65",
                )}
              >
                {translation.text}
              </p>
            );
          })}
        </div>
      ))}
    </div>
  );
}
