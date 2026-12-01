import { defineConfig } from "@playwright/test";

// Serves the built static terminal (npm run build plus lab.json and zoo.json from
// scripts/export_lab.py and scripts/export_zoo.py) and checks it at phone and desktop widths.
export default defineConfig({
  testDir: "tests/e2e",
  timeout: 30_000,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? "github" : "list",
  use: { baseURL: "http://127.0.0.1:5180" },
  webServer: {
    command: "python -m http.server 5180 --bind 127.0.0.1",
    url: "http://127.0.0.1:5180/index.html",
    reuseExistingServer: !process.env.CI,
    timeout: 30_000
  },
  projects: [
    { name: "desktop-1440", use: { viewport: { width: 1440, height: 900 } } },
    { name: "mobile-375", use: { viewport: { width: 375, height: 812 }, isMobile: true, hasTouch: true } }
  ]
});
