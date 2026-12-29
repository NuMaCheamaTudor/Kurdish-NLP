import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

import { expect, test, type Page } from "@playwright/test";

// Real speech models behind the real API. Chromium plays a fixed recording as its
// microphone: one English sentence, a pause, one Romanian sentence.

// The small headless shell has no microphone at all; the full Chromium behaves like a
// normal browser, also when it refuses the permission.
const fullBrowser = process.env.PW_CHANNEL ?? "chromium";

const recording = fileURLToPath(new URL("../../../tests/fixtures/speech/live-en-ro.wav", import.meta.url));
const fakeDevice = "--use-fake-device-for-media-stream";
// Without the second switch Chromium asks macOS for the microphone, and nobody answers.
const speakingMicrophone = [fakeDevice, "--use-fake-ui-for-media-stream", `--use-file-for-fake-audio-capture=${recording}%noloop`];

const finals = (page: Page) => page.getByTestId("final-segment");

test.beforeEach(async ({ page, request }) => {
  const status = (await (await request.get("/api/v1/live")).json()) as { available: boolean; reason: string };
  test.skip(!status.available, status.reason);
  await page.goto("/live");
});

async function checkTranscript(page: Page) {
  await expect(finals(page)).toHaveCount(2, { timeout: 40_000 });
  await expect(finals(page).nth(0)).toContainText("July");
  await expect(finals(page).nth(1)).toContainText("satelit");
}

async function save(page: Page, button: string): Promise<string> {
  const [download] = await Promise.all([page.waitForEvent("download"), page.getByRole("button", { name: button }).click()]);
  return readFile(await download.path(), "utf8");
}

test.describe("Live microphone", () => {
  test.use({ channel: fullBrowser, launchOptions: { args: speakingMicrophone }, permissions: ["microphone"] });
  test.setTimeout(90_000);

  test("subtitles two languages, marks unfinished text and exports", async ({ page }) => {
    await page.getByRole("combobox", { name: "Subtitles" }).selectOption("both");
    await page.getByRole("button", { name: "Start microphone" }).click();
    await expect(page.getByTestId("partial-segment").first()).toBeVisible({ timeout: 40_000 });
    await checkTranscript(page);

    const sorani = finals(page).nth(0).locator("dd[lang=ckb]");
    await expect(sorani).toHaveAttribute("dir", "rtl");
    await expect(sorani).toHaveAttribute("data-final", "true");
    await expect(sorani).toHaveText(/[\u0600-\u06ff]{3}/);
    const kurmanji = finals(page).nth(1).locator("dd[lang=kmr]");
    await expect(kurmanji).toHaveAttribute("dir", "ltr");
    await expect(kurmanji).toHaveAttribute("data-final", "true");
    await expect(kurmanji).not.toHaveText(/[\u0600-\u06ff]/);

    await page.getByRole("button", { name: "Stop" }).click();
    await expect(page.getByText("Finished. Microphone off")).toBeVisible();
    await expect(finals(page)).toHaveCount(2);
    await expect(page.getByTestId("partial-segment")).toHaveCount(0);

    const srt = await save(page, "Export SRT");
    expect(srt).toMatch(/^1\n00:00:0\d,\d{3} --> 00:00:0\d,\d{3}\n/);
    expect(srt.match(/ --> /g)).toHaveLength(2);
    expect(await save(page, "Export WebVTT")).toMatch(/^WEBVTT\n\n/);
    expect(await save(page, "Export TXT")).toMatch(/English: .*July/);
  });

  test("a dropped connection neither loses nor repeats a sentence", async ({ page }) => {
    let connections = 0;
    await page.routeWebSocket(/\/live\/ws$/, (socket) => {
      connections += 1;
      const server = socket.connectToServer();
      if (connections > 1) return;
      let audio = 0;
      socket.onMessage((message) => {
        // After five seconds of audio the line goes dead in the middle of a sentence.
        if (typeof message !== "string" && ++audio === 50) {
          void server.close();
          void socket.close();
        } else if (audio < 50) server.send(message);
      });
    });
    await page.goto("/live");
    await page.getByRole("button", { name: "Start microphone" }).click();
    await checkTranscript(page);
    expect(connections).toBe(2);
    await page.getByRole("button", { name: "Stop" }).click();
    await expect(page.getByText("Finished. Microphone off")).toBeVisible();
    await expect(finals(page)).toHaveCount(2);
  });

  test("pause ends the sentence and keeps the session", async ({ page }) => {
    await page.getByRole("button", { name: "Start microphone" }).click();
    await expect(page.getByTestId("partial-segment").first()).toBeVisible({ timeout: 40_000 });
    await page.getByRole("button", { name: "Pause" }).click();
    await expect(page.getByText("Paused. Microphone muted")).toBeVisible();
    await expect(finals(page)).toHaveCount(1);
    await page.getByRole("button", { name: "Resume" }).click();
    await expect(page.getByRole("button", { name: "Pause" })).toBeVisible();
  });

  test("shows the subtitles in fullscreen", async ({ page }) => {
    await page.getByRole("button", { name: "Start microphone" }).click();
    await page.getByRole("button", { name: "Fullscreen subtitles" }).click();
    const stage = page.getByTestId("stage");
    await expect(stage).toHaveCSS("position", "fixed");
    await expect(stage.locator("p[lang=ckb]").first()).toBeVisible({ timeout: 40_000 });
    await page.getByRole("button", { name: "Leave fullscreen" }).click();
    await expect(stage).not.toHaveCSS("position", "fixed");
  });
});

test.describe("Without a permitted microphone", () => {
  test.use({ channel: fullBrowser, launchOptions: { args: [fakeDevice] } });

  test("explains a denied permission and still translates a file", async ({ page }) => {
    test.setTimeout(90_000);
    await page.getByRole("button", { name: "Start microphone" }).click();
    await expect(page.getByRole("alert")).toContainText("may not use the microphone");
    await page.getByLabel("Audio file").setInputFiles(recording);
    await checkTranscript(page);
    await expect(page.getByText("Finished. Microphone off")).toBeVisible({ timeout: 20_000 });
    await expect(page.getByRole("alert")).toHaveCount(0);
  });

  test("a file without sound data is refused with a reason", async ({ page }) => {
    await page.getByLabel("Audio file").setInputFiles({ name: "notes.mp3", mimeType: "audio/mpeg", buffer: Buffer.from("no audio") });
    await expect(page.getByRole("alert")).toContainText("cannot read this file");
  });

  test("fits a phone @mobile", async ({ page }) => {
    await expect(page.getByRole("button", { name: "Start microphone" })).toBeEnabled();
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(overflow).toBeLessThanOrEqual(0);
  });
});
