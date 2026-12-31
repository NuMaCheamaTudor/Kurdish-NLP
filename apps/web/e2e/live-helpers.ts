import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

import { expect, test, type Page } from "@playwright/test";

// The small headless shell has no microphone at all; the full Chromium behaves like a
// normal browser, also when it refuses the permission.
export const fullBrowser = process.env.PW_CHANNEL ?? "chromium";

/** One English sentence, a pause, one Romanian sentence. */
export const recording = fileURLToPath(new URL("../../../tests/fixtures/speech/live-en-ro.wav", import.meta.url));
export const fakeDevice = "--use-fake-device-for-media-stream";

export const finals = (page: Page) => page.getByTestId("final-segment");

/** What is said while the models load becomes final text at once. The tests also want
 * to see unfinished text, so an empty session loads the models first. */
async function loadModels(page: Page) {
  await page.evaluate(
    () =>
      new Promise<void>((resolve, reject) => {
        const socket = new WebSocket(`ws://${location.host}/api/v1/live/ws`);
        socket.onopen = () => socket.send(JSON.stringify({ type: "start" }));
        socket.onmessage = ({ data }) => {
          const { type, code, message } = JSON.parse(data as string) as Record<string, string>;
          if (type === "ready") socket.send(JSON.stringify({ type: "stop" }));
          // Busy: tests in other workers are loading the models already.
          if (type === "done" || code === "busy") resolve();
          else if (type === "error") reject(new Error(message));
        };
      }),
  );
}

export function openLivePage() {
  test.beforeEach(async ({ page, request }) => {
    const read = async () =>
      (await (await request.get("/api/v1/live")).json()) as { available: boolean; reason: string; loaded: boolean };
    const status = await read();
    test.skip(!status.available, status.reason);
    await page.goto("/live");
    if (!status.loaded) {
      test.setTimeout(150_000);
      await loadModels(page);
      await expect.poll(async () => (await read()).loaded, { timeout: 100_000 }).toBe(true);
    }
  });
}

export async function checkTranscript(page: Page) {
  await expect(finals(page)).toHaveCount(2, { timeout: 40_000 });
  await expect(finals(page).nth(0)).toContainText("July");
  await expect(finals(page).nth(1)).toContainText("satelit");
}

export async function save(page: Page, button: string): Promise<string> {
  const [download] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: button }).click()]);
  return readFile(await download.path(), "utf8");
}
