// Captures portfolio screenshots from the running local app (no mockups).
import path from "node:path";
import { createRequire } from "node:module";

const require = createRequire(path.resolve("apps/web/package.json"));
const { chromium } = require("@playwright/test");

const baseURL = process.env.E2E_BASE_URL || `http://localhost:${process.env.E2E_WEB_PORT || process.env.WEB_PORT || "3000"}`;
const email = process.env.E2E_EMAIL;
const password = process.env.E2E_PASSWORD;
if (!email || !password) throw new Error("Set E2E_EMAIL and E2E_PASSWORD");

const browser = await chromium.launch({ args: ["--use-fake-ui-for-media-stream"] });
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 }, deviceScaleFactor: 1 });
await page.goto(`${baseURL}/login`);
await page.getByLabel("Email").fill(email);
await page.getByLabel("Password").fill(password);
await page.getByRole("button", { name: "Sign in" }).click();
await page.waitForURL(/\/$/);
await page.getByRole("heading", { name: "Overview" }).waitFor();
await page.screenshot({ path: "docs/assets/overview.png", fullPage: true });

await page.goto(`${baseURL}/live`);
await page.getByRole("button", { name: "Simulated demo" }).click();
await page.getByRole("button", { name: "Start demo" }).click();
await page.getByText(/ACTIVE · WS JPEG/).waitFor({ timeout: 20000 });
await page.getByRole("button", { name: "Add demo center zone + vertical tripwire" }).click();
await page.getByText("line_cross").first().waitFor({ timeout: 30000 });
await page.screenshot({ path: "docs/assets/live-demo.png", fullPage: true });
await page.getByRole("button", { name: "Stop" }).click();
await browser.close();
console.log("screenshots written to docs/assets");
