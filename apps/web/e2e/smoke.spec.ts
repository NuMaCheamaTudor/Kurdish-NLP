import { expect, test, type Page } from "@playwright/test";

// Runs against the real API with the baseline-v1 models. Inputs are the
// built-in examples (Dataset V1 train split) plus hand-typed text; no held-out
// test, dev or UD benchmark sentences.

const results = (page: Page) => page.getByRole("region", { name: "Results" });
const editor = (page: Page) => page.getByLabel("Text to analyze");

async function runExample(page: Page, label: string) {
  await page.goto("/");
  await page.getByRole("button", { name: label, exact: true }).click();
  await expect(results(page).getByText("Detected language")).toBeVisible();
}

test.describe("Studio", () => {
  test("detects Sorani", async ({ page }) => {
    await runExample(page, "Sorani");
    await expect(results(page).getByRole("heading", { name: "Sorani" })).toBeVisible();
    await expect(results(page).getByText("Central Kurdish")).toBeVisible();
  });

  test("detects Kurmanji", async ({ page }) => {
    await runExample(page, "Kurmanji");
    await expect(results(page).getByRole("heading", { name: "Kurmanji" })).toBeVisible();
  });

  test("detects Southern Kurdish", async ({ page }) => {
    await runExample(page, "Southern Kurdish");
    await expect(results(page).getByRole("heading", { name: "Southern Kurdish" })).toBeVisible();
  });

  test("switches between TF-IDF and fastText", async ({ page }) => {
    await runExample(page, "Sorani");
    await expect(page.getByTestId("result-model")).toHaveText("TF-IDF + LR");
    await page.getByRole("combobox", { name: "Model" }).selectOption("fasttext");
    await expect(page.getByTestId("result-model")).toHaveText("fastText");
    await expect(results(page).getByRole("heading", { name: "Sorani" })).toBeVisible();
    await page.getByRole("combobox", { name: "Model" }).selectOption("tfidf_lr");
    await expect(page.getByTestId("result-model")).toHaveText("TF-IDF + LR");
  });

  test("does not submit empty input", async ({ page, request }) => {
    await page.goto("/");
    const analyze = page.getByRole("button", { name: /Analyze/ });
    await expect(analyze).toBeDisabled();
    await editor(page).fill("   \n  ");
    await expect(analyze).toBeDisabled();
    const response = await request.post("/api/v1/detect", { data: { text: "  " } });
    expect(response.status()).toBe(422);
    expect((await response.json()).error.code).toBe("empty_text");
  });

  test("reports NER as not installed", async ({ page, request }) => {
    const capabilities = await (await request.get("/api/v1/models")).json();
    test.skip(capabilities.tasks.find((task: { id: string; available: boolean }) => task.id === "entities")?.available, "NER is installed on this server; missing-model flow is covered by unit tests.");
    await page.goto("/");
    await editor(page).fill("Ez diçim malê");
    await page.getByRole("radio", { name: "Entities" }).click();
    await expect(results(page).getByText("NER model is not installed.")).toBeVisible();
    await expect(page.getByRole("button", { name: /Analyze/ })).toBeDisabled();
    const response = await request.post("/api/v1/analyze", { data: { text: "Ez diçim malê", task: "entities" } });
    expect(response.status()).toBe(503);
  });

  test("highlights real Sorani v2 entities", async ({ page, request }) => {
    const capabilities = await (await request.get("/api/v1/models")).json();
    const v2 = capabilities.models.find((model: { id: string }) => model.id === "sorani-ner-v2");
    test.skip(!v2 || v2.status === "unavailable", "Install the verified v2 model and use the Python 3.12 inference environment.");
    await page.goto("/");
    // v3 is the default now; v2 stays selectable.
    await page.evaluate(() => localStorage.setItem("knlp.taskModel", JSON.stringify("sorani-ner-v2")));
    await page.reload();
    await editor(page).fill("ئەمڕۆ لە هەولێر و عێراق کۆبوونەوەیەک بەڕێوەچوو.");
    await page.getByRole("radio", { name: "Entities" }).click();
    await page.getByRole("combobox", { name: "Language" }).selectOption("ckb");
    await page.getByRole("button", { name: /Analyze/ }).click();
    // First use verifies and loads the 1.1 GB encoder before doing inference.
    await expect(results(page).getByRole("button", { name: "هەولێر, LOC" })).toBeVisible({ timeout: 25_000 });
    await expect(results(page).getByRole("button", { name: "عێراق, COUNTRY" })).toBeVisible();
    await expect(results(page).getByText(/Sorani NER v2/)).toBeVisible();
  });

  test("keeps the draft and settings after a reload", async ({ page }) => {
    await runExample(page, "Kurmanji");
    await page.getByRole("combobox", { name: "Model" }).selectOption("fasttext");
    await expect(page.getByTestId("result-model")).toHaveText("fastText");
    await page.reload();
    await expect(editor(page)).toHaveValue(/Koma dîlanê/);
    await expect(page.getByRole("combobox", { name: "Model" })).toHaveValue("fasttext");
    await page.keyboard.press("ControlOrMeta+Enter");
    await expect(results(page).getByRole("heading", { name: "Kurmanji" })).toBeVisible();
  });

  test("handles right-to-left and mixed-direction text", async ({ page }) => {
    await page.goto("/");
    const text = "ئەمڕۆ Kurdish NLP تاقی دەکەمەوە (0.1)\nEz ê sibê werim.";
    await editor(page).fill(text);
    await expect(editor(page)).toHaveAttribute("dir", "auto");
    expect(await editor(page).evaluate((el) => getComputedStyle(el).direction)).toBe("rtl");
    expect(await editor(page).evaluate((el) => getComputedStyle(el).unicodeBidi)).toBe("plaintext");
    await page.keyboard.press("ControlOrMeta+Enter");
    await expect(results(page).getByText("Detected language")).toBeVisible();
    await expect(editor(page)).toHaveValue(text);
  });
});

test("fits a phone screen @mobile", async ({ page }) => {
  await runExample(page, "Sorani");
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
  for (const name of ["Models", "Benchmarks"]) {
    await page.getByRole("link", { name, exact: true }).click();
    await expect(page.getByRole("heading", { name, level: 1 })).toBeVisible();
    await page.waitForLoadState("networkidle");
    expect(await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth)).toBeLessThanOrEqual(0);
  }
});

test("benchmarks page compares published systems and exports them", async ({ page, request }) => {
  const reply = await request.get("/api/v1/benchmarks");
  await page.goto("/benchmarks");
  const warnings = page.getByRole("region", { name: "Data" }).getByText("Mostly automatic labels", { exact: true });
  // Every corpus that people did not label carries the warning.
  const { datasets } = await (await request.get("/api/v1/datasets")).json();
  const silver = datasets.filter((d: { label_quality: string }) => d.label_quality === "silver");
  expect(silver.length).toBeGreaterThan(0);
  await expect(warnings).toHaveCount(silver.length);
  test.skip(reply.status() === 404, "No tracked results yet.");
  const published = await reply.json();
  await page.getByLabel("Task").selectOption("kmr-ner");
  const systems = page.getByRole("list", { name: "Systems, best first" });
  const joint = systems.getByRole("button", { name: /^Joint, all tasks/ });
  await expect(joint).toContainText((100 * published.scores["kmr-ner"].joint.mean).toFixed(2));
  await joint.click();
  await expect(joint).toHaveAttribute("aria-pressed", "true");
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export CSV" }).click();
  expect((await download).suggestedFilename()).toBe(`multitask-v1-${published.split}-kmr-ner.csv`);
});

test("models page shows real metadata", async ({ page, request }) => {
  await page.goto("/models");
  await expect(page.getByRole("heading", { name: "TF-IDF + Logistic Regression" })).toBeVisible();
  await expect(page.getByText("99.65%")).toBeVisible();
  const capabilities = await (await request.get("/api/v1/models")).json();
  const missing = capabilities.models.filter((model: { task: string; status: string }) => model.task !== "language" && model.status === "unavailable");
  await expect(page.getByText("Not installed", { exact: true })).toHaveCount(missing.length);
});

// The Studio must show exactly what the API returns, for the default and for a chosen model.
for (const [language, name, id, chosen, text] of [
  ["kmr", "Kurmanji", "unified-kmr-pos", false, "Ehmed û Leyla li Amedê dijîn û li zanîngehê dixebitin."],
  ["kmr", "Kurmanji", "multitask-kmr-pos", true, "Ehmed û Leyla li Amedê dijîn û li zanîngehê dixebitin."],
  ["ckb", "Sorani", "multitask-ckb-pos", false, "ئەمڕۆ لە هەولێر کۆبوونەوەیەکی گەورە بەڕێوەچوو."],
] as const) {
  test(`${id} tags every ${name} word ${chosen ? "when chosen" : "by default"}`, async ({ page, request }) => {
    const capabilities = await (await request.get("/api/v1/models")).json();
    const model = capabilities.models.find((item: { id: string }) => item.id === id);
    test.skip(!model || model.status === "unavailable", `${id} is not installed on this server.`);
    test.setTimeout(90_000); // First use verifies and loads the 1.1 GB model.
    expect(model.default).toBe(!chosen);
    const reply = await request.post("/api/v1/analyze", {
      data: { text, task: "grammar", language, ...(chosen ? { task_model: id } : {}) },
      timeout: 60_000,
    });
    expect(reply.status()).toBe(200);
    const { model: used, tokens }: { model: { id: string }; tokens: { text: string; pos: string }[] } = (await reply.json()).grammar;
    expect(used.id).toBe(id);
    expect(tokens.map((token) => token.text).join("")).toBe(text.replace(/\s/g, ""));
    await page.goto("/");
    await editor(page).fill(text);
    await page.getByRole("radio", { name: "Grammar" }).click();
    await page.getByRole("combobox", { name: "Language" }).selectOption(language);
    if (chosen) await page.getByRole("combobox", { name: "Analyzer" }).selectOption(id);
    await page.getByRole("button", { name: /Analyze/ }).click();
    await expect(results(page).getByText(model.name).first()).toBeVisible();
    const tagged = results(page).getByRole("list", { name: "Tagged text" });
    await expect(tagged).toHaveAttribute("dir", language === "ckb" ? "rtl" : "ltr");
    for (const token of tokens) {
      await expect(tagged.getByLabel(`${token.text}, ${token.pos}`, { exact: true }).first()).toBeVisible();
    }
  });
}

test("distilled model answers beside the joint model", async ({ page, request }) => {
  const { models } = await (await request.get("/api/v1/models")).json();
  const student = models.find((m: { id: string }) => m.id === "distilled-ckb-ner");
  test.skip(!student || student.status === "unavailable", "The distilled bundle is not installed on this server.");
  test.setTimeout(120_000); // The first request loads and hashes 1.1 GB.
  // Human labels stand next to the automatic ones, so the high score cannot mislead.
  expect(student.evaluations.map((e: { labels: string }) => e.labels)).toEqual(["Lexicon-generated labels", "Manual labels"]);
  const text = "سەرۆکی هەرێمی کوردستان لە هەولێر پێشوازی کرد.";
  for (const id of ["multitask-ckb-ner", "distilled-ckb-ner"]) {
    const response = await request.post("/api/v1/analyze", {
      data: { text, task: "entities", language: "ckb", task_model: id }, timeout: 90_000,
    });
    expect(response.status()).toBe(200);
    const { model, entities } = (await response.json()).entities;
    expect(model.id).toBe(id);
    for (const e of entities) expect(Array.from(text).slice(e.start, e.end).join("")).toBe(e.text);
  }
  await page.goto("/models");
  await expect(page.getByText("Sorani NER (distilled)").first()).toBeVisible();
});

test("Sorani NER v3 answers by default and marks no ordinary word as a person", async ({ page, request }) => {
  const { models } = await (await request.get("/api/v1/models")).json();
  const v3 = models.find((m: { id: string }) => m.id === "sorani-ner-v3");
  test.skip(!v3 || v3.status === "unavailable", "Sorani NER v3 is not installed on this server.");
  test.setTimeout(120_000); // The first request loads and hashes 1.1 GB.
  const plain = "دایکم گوتی زیاتر بخۆ، چونکە زستان ساردە.";
  const reply = await request.post("/api/v1/analyze", { data: { text: plain, task: "entities", language: "ckb" }, timeout: 90_000 });
  expect((await reply.json()).entities).toMatchObject({ model: { id: "sorani-ner-v3" }, entities: [] });
  await page.goto("/");
  await editor(page).fill("نێچیرڤان بارزانی لە هەولێر چاوی بە وەزیری دەرەوەی ئەمریکا کەوت.");
  await page.getByRole("radio", { name: "Entities" }).click();
  await page.getByRole("combobox", { name: "Language" }).selectOption("ckb");
  await page.getByRole("button", { name: /Analyze/ }).click();
  await expect(results(page).getByRole("button", { name: "نێچیرڤان بارزانی, PER" })).toBeVisible();
  await expect(results(page).getByRole("button", { name: "هەولێر, GEO" })).toBeVisible();
  await expect(results(page).getByText(/Sorani NER v3/)).toBeVisible();
});

test("one unified bundle answers in both dialects", async ({ request }) => {
  const { models } = await (await request.get("/api/v1/models")).json();
  const unified = models.filter((m: { id: string }) => m.id.startsWith("unified-"));
  test.skip(!unified.length || unified[0].status === "unavailable", "The unified bundle is not installed on this server.");
  test.setTimeout(120_000);
  expect(unified).toHaveLength(4);
  for (const { id, task, languages } of unified) {
    const text = languages[0] === "ckb" ? "سەرۆکی هەرێمی کوردستان لە هەولێر پێشوازی کرد." : "Leyla Zana îro li Amedê axivî.";
    const response = await request.post("/api/v1/analyze", { data: { text, task, language: languages[0], task_model: id }, timeout: 90_000 });
    expect(response.status()).toBe(200);
    const result = (await response.json())[task];
    expect(result.model.id).toBe(id);
    const found = task === "entities" ? result.entities : result.tokens;
    expect(found.length).toBeGreaterThan(0);
    for (const e of found) expect(Array.from(text).slice(e.start, e.end).join("")).toBe(e.text);
  }
});

test("benchmarks page shows the distillation study", async ({ page, request }) => {
  const reply = await request.get("/api/v1/benchmarks/distillation");
  test.skip(!reply.ok(), "No distillation results are published on this server.");
  const study = await reply.json();
  await page.goto("/benchmarks");
  const scores = page.getByRole("region", { name: "Learning from teachers" });
  await expect(scores.getByRole("button", { name: /No teacher \(joint\)/ })).toBeVisible();
  const board = await scores.getByLabel("Data").inputValue();
  const mean = (100 * study.scores[board].joint.mean).toFixed(2);
  await expect(scores.getByRole("button", { name: /No teacher \(joint\)/ })).toContainText(mean);
  const damaged = page.getByRole("region", { name: "Training on labels damaged on purpose" });
  await expect(damaged.getByRole("row", { name: /^Undamaged labels/ })).toBeVisible();
});

test("the Sorani parser draws one tree per sentence", async ({ page, request }) => {
  const { models } = await (await request.get("/api/v1/models")).json();
  const parser = models.find((m: { id: string }) => m.id === "sorani-parser");
  test.skip(!parser || parser.status === "unavailable", "The Sorani parser is not installed on this server.");
  test.setTimeout(120_000); // The first request loads and hashes 1.1 GB.
  const text = "منداڵەکان لە باخچەکە یاری دەکەن. ئەمڕۆ هەوا خۆشە.";
  const response = await request.post("/api/v1/analyze", {
    data: { text, task: "grammar", language: "ckb", task_model: "sorani-parser" }, timeout: 90_000,
  });
  expect(response.status()).toBe(200);
  const { tokens, sentences } = (await response.json()).grammar;
  expect(sentences).toHaveLength(2);
  expect(tokens.filter((t: { index: number; head: number }) => t.index === t.head)).toHaveLength(2);
  await page.goto("/");
  await page.evaluate(() => localStorage.setItem("knlp.taskModel", JSON.stringify("sorani-parser")));
  await page.reload();
  await editor(page).fill(text);
  await page.getByRole("radio", { name: "Grammar" }).click();
  await page.getByRole("combobox", { name: "Language" }).selectOption("ckb");
  await page.getByRole("button", { name: /Analyze/ }).click();
  const trees = results(page).getByRole("list", { name: "Dependency tree" });
  await expect(trees).toHaveCount(2);
  await expect(trees.getByRole("button")).toHaveCount(tokens.length);
  const root = tokens.find((t: { index: number; head: number }) => t.index === t.head);
  await trees.first().getByRole("button", { name: `${root.text}, root`, exact: true }).click();
  await expect(results(page).getByText("Morphology")).toBeVisible();
});
