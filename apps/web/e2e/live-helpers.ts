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

export function openLivePage() {
  test.beforeEach(async ({ page, request }) => {
    const status = (await (await request.get("/api/v1/live")).json()) as { available: boolean; reason: string };
    test.skip(!status.available, status.reason);
    await page.goto("/live");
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
