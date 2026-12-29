import { useEffect, useRef, type RefObject } from "react";

import { BARS } from "./useLiveTranslation";

interface WaveformProps {
  /** Newest loudness values of the microphone, written many times per second. */
  levels: RefObject<number[]>;
  active: boolean;
  /** A whole file instead: its outline and how much of it is done, from 0 to 1. */
  bars?: number[];
  progress?: number;
}

/** Drawn on a canvas, because the values change far more often than React should render. */
export function Waveform({ levels, active, bars, progress = 0 }: WaveformProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;
    const style = getComputedStyle(document.documentElement);
    const accent = style.getPropertyValue("--color-accent").trim() || "#387d79";
    const quiet = style.getPropertyValue("--color-line-strong").trim() || "#c5d6d2";
    let frame = 0;

    const draw = () => {
      const { clientWidth: width, clientHeight: height } = canvas;
      const scale = window.devicePixelRatio || 1;
      if (canvas.width !== Math.round(width * scale)) canvas.width = Math.round(width * scale);
      if (canvas.height !== Math.round(height * scale)) canvas.height = Math.round(height * scale);
      context.setTransform(scale, 0, 0, scale, 0, 0);
      context.clearRect(0, 0, width, height);
      const step = width / BARS;
      // About 6 audio blocks of 128 samples per bar: the strip shows some 8 seconds.
      const live = levels.current;
      for (let i = 0; i < BARS; i++) {
        let value = 0;
        if (bars) value = bars[i] ?? 0;
        else {
          const end = Math.floor(live.length / 6) * 6 - (BARS - 1 - i) * 6;
          for (let j = Math.max(0, end - 6); j < end; j++) value = Math.max(value, live[j]!);
        }
        // Speech is much quieter than full scale, so the square root makes it visible.
        const size = Math.max(2, Math.sqrt(Math.min(1, value)) * height);
        context.fillStyle = (bars ? i / BARS < progress : active) ? accent : quiet;
        context.fillRect(i * step, (height - size) / 2, Math.max(1, step - 1.5), size);
      }
      if (active && !bars) frame = requestAnimationFrame(draw);
    };
    draw();
    return () => cancelAnimationFrame(frame);
  }, [levels, active, bars, progress]);

  return <canvas ref={canvasRef} role="img" aria-label={bars ? "Outline of the file" : "Microphone level"} className="h-10 w-full" />;
}
