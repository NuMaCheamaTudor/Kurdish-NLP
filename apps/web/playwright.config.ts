import { defineConfig, devices } from "@playwright/test";

// End-to-end smoke tests against the real API and real models.
// Starts both servers unless they are already running.
//   KNLP_PYTHON  Python with the API installed (default: ../../.venv/bin/python)
//   PW_CHANNEL   Use an installed browser, e.g. "chrome", instead of Playwright's Chromium
//   PW_API_PORT, PW_WEB_PORT  Use other ports. Do this when development servers are
//                running: a reused server may still serve older code.

const python = process.env.KNLP_PYTHON ?? "../../.venv/bin/python";
const channel = process.env.PW_CHANNEL;
const apiPort = process.env.PW_API_PORT ?? "8000";
const webPort = process.env.PW_WEB_PORT ?? "5173";

export default defineConfig({
  testDir: "./e2e",
  timeout: 30_000,
  fullyParallel: false,
  reporter: [["list"]],
  use: {
    baseURL: `http://127.0.0.1:${webPort}`,
    trace: "retain-on-failure",
    ...(channel ? { channel } : {}),
  },
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 }, ...(channel ? { channel } : {}) }, grepInvert: /@mobile/ },
    { name: "mobile", use: { ...devices["Pixel 7"], viewport: { width: 390, height: 844 }, ...(channel ? { channel } : {}) }, grep: /@mobile/ },
  ],
  webServer: [
    {
      command: `${python} -m uvicorn app.main:app --app-dir ../api --host 127.0.0.1 --port ${apiPort}`,
      // The live WebSocket accepts only pages from these addresses.
      env: { KNLP_CORS_ORIGINS: `http://127.0.0.1:${webPort},http://localhost:${webPort}` },
      url: `http://127.0.0.1:${apiPort}/health`,
      reuseExistingServer: true,
      timeout: 60_000,
    },
    {
      command: `npx vite --host 127.0.0.1 --port ${webPort}`,
      env: { KNLP_API_URL: `http://127.0.0.1:${apiPort}` },
      url: `http://127.0.0.1:${webPort}`,
      reuseExistingServer: true,
      timeout: 60_000,
    },
  ],
});
