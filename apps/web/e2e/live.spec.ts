import { expect, test } from "@playwright/test";

import { checkTranscript, fakeDevice, finals, fullBrowser, openLivePage, recording, save } from "./live-helpers";

// Real speech models behind the real API. Chromium plays a fixed recording as its microphone.
// Without the second switch Chromium asks macOS for the microphone, and nobody answers.
const speakingMicrophone = [fakeDevice, "--use-fake-ui-for-media-stream", `--use-file-for-fake-audio-capture=${recording}%noloop`];

// Browser switches need a new worker, so they apply to a whole file.
test.use({ channel: fullBrowser, launchOptions: { args: speakingMicrophone }, permissions: ["microphone"] });
test.setTimeout(90_000);
openLivePage();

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
