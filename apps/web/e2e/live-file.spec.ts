import { expect, test } from "@playwright/test";

import { checkTranscript, fakeDevice, fullBrowser, openLivePage, recording } from "./live-helpers";

// The microphone exists, but nobody permits it.
test.use({ channel: fullBrowser, launchOptions: { args: [fakeDevice] } });
openLivePage();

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
