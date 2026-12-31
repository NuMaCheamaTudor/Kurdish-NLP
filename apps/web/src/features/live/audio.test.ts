import { expect, test } from "vitest";

import { microphoneError, Resampler } from "./audio";
import { encodeAudio, toPcm16 } from "./protocol";

const tone = (hertz: number, rate: number, seconds = 0.5) =>
  Float32Array.from({ length: rate * seconds }, (_, i) => 0.5 * Math.sin((2 * Math.PI * hertz * i) / rate));

function resample(input: Float32Array, rate: number, block = 128): Float32Array {
  const resampler = new Resampler(rate);
  const parts: number[] = [];
  for (let i = 0; i < input.length; i += block) parts.push(...resampler.push(input.subarray(i, i + block)));
  return Float32Array.from(parts);
}

const loudness = (x: Float32Array) => Math.sqrt(x.slice(500, -500).reduce((sum, v) => sum + v * v, 0) / (x.length - 1000));

test.each([44100, 48000])("speech at %i Hz keeps its length and level", (rate) => {
  const output = resample(tone(440, rate), rate);
  expect(Math.abs(output.length - 8000)).toBeLessThan(40);
  expect(loudness(output)).toBeCloseTo(0.5 / Math.SQRT2, 2);
});

test("sound above 8 kHz is removed instead of folding into speech", () => {
  expect(loudness(resample(tone(12000, 48000), 48000))).toBeLessThan(0.005);
});

test("block borders leave no trace", () => {
  const input = tone(300, 48000);
  expect(resample(input, 48000, 128)).toEqual(resample(input, 48000, input.length));
});

test("audio messages are little-endian and clipped", () => {
  const view = new DataView(encodeAudio(70000, toPcm16(Float32Array.of(0, 1.5, -1.5))));
  expect([view.getUint32(0, true), view.getInt16(4, true), view.getInt16(6, true), view.getInt16(8, true)]).toEqual([70000, 0, 32767, -32768]);
});

test.each([
  ["NotAllowedError", "denied"],
  ["NotFoundError", "missing"],
  ["NotReadableError", "busy"],
  ["TypeError", "unsupported"],
])("%s is explained as %s", (name, code) => {
  expect(microphoneError(new DOMException("x", name)).code).toBe(code);
});
