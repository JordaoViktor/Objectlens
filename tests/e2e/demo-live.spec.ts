import { expect, test } from "@playwright/test";
import { login, startDemoSession } from "./helpers";

test.describe("Demo live detection, zones, analytics and export", () => {
  test("simulated demo streams through bounded WS, tracks objects, fires zone events and exports metadata", async ({
    page,
  }) => {
    await login(page);
    await startDemoSession(page);

    // Metrics are visibly populated and identified as simulated.
    await expect(page.getByText("SIMULATED · fake detector")).toBeVisible();
    await expect(page.getByText("Active / unique tracks")).toBeVisible();
    await expect(page.getByRole("cell", { name: "person" }).first()).toBeVisible();

    // Pause/resume updates state without claiming active streaming.
    await page.getByRole("button", { name: "Pause" }).click();
    await expect(page.getByText(/Paused — no frames/)).toBeVisible();
    await page.getByRole("button", { name: "Resume" }).click();
    await expect(page.getByText(/ACTIVE · WS JPEG/)).toBeVisible();

    // Zone editor: add a polygon zone via overlay clicks (normalized pointer mapping).
    await page.getByRole("button", { name: "Zone", exact: true }).click();
    const canvas = page.getByLabel("Detection, landmark and zone overlay");
    const box = await canvas.boundingBox();
    expect(box).not.toBeNull();
    if (!box) throw new Error("overlay canvas missing");
    await page.mouse.click(box.x + box.width * 0.2, box.y + box.height * 0.2);
    await page.mouse.click(box.x + box.width * 0.4, box.y + box.height * 0.2);
    await page.mouse.click(box.x + box.width * 0.3, box.y + box.height * 0.45);
    await page.getByRole("button", { name: "Save zone" }).click();
    await expect(page.getByText("Zone 1")).toBeVisible();

    // Add the demo tripwire + zone matching the synthetic path, then wait for real engine events.
    await page.getByRole("button", { name: "Add demo center zone + vertical tripwire" }).click();
    await expect(page.getByText("Vertical tripwire x=0.5")).toBeVisible();
    await expect(page.getByText("line_cross").first()).toBeVisible({ timeout: 30_000 });
    await expect(page.getByText("zone_enter").first()).toBeVisible({ timeout: 15_000 });

    // Open session history, verify persisted events, analytics section and CSV export download.
    await page.getByRole("link", { name: "Session history" }).click();
    await expect(page).toHaveURL(/\/sessions\/[0-9a-f-]+$/);
    await expect(page.getByRole("heading", { name: "Event history" })).toBeVisible();
    await expect(page.getByRole("cell", { name: "line_cross" }).first()).toBeVisible({ timeout: 15_000 });
    await expect(page.getByText("Timeline & latency")).toBeVisible();
    const downloadPromise = page.waitForEvent("download");
    await page.getByRole("button", { name: "CSV" }).click();
    const download = await downloadPromise;
    expect(download.suggestedFilename()).toMatch(/\.csv$/);

    // Stop the live session if it is still active and delete session metadata.
    page.on("dialog", (dialog) => void dialog.accept());
    await page.getByRole("button", { name: "Delete" }).click();
    await expect(page).toHaveURL(/\/sessions$/);
  });

  test("camera permission denial is explained and never shows a false active state", async ({ page }) => {
    await login(page);
    await page.addInitScript(() => {
      Object.defineProperty(navigator, "mediaDevices", {
        configurable: true,
        value: {
          getUserMedia: () => Promise.reject(new DOMException("Permission denied", "NotAllowedError")),
          enumerateDevices: () => Promise.resolve([]),
        },
      });
    });
    await page.goto("/live");
    await page.getByRole("button", { name: "Start camera" }).click();
    await expect(page.getByText(/Camera permission was denied/)).toBeVisible({ timeout: 10_000 });
    await expect(page.getByText(/ACTIVE ·/)).toHaveCount(0);
    await expect(page.getByText("Camera preview is off")).toBeVisible();
  });

  test("fake camera stream works with the explicit demo model without weights", async ({ page }) => {
    await login(page);
    await page.goto("/live");
    await page.getByLabel("Model").selectOption("demo-synthetic");
    await page.getByRole("button", { name: "Start camera" }).click();
    await expect(page.getByText(/ACTIVE · WS JPEG/)).toBeVisible({ timeout: 20_000 });
    await expect(page.getByText("Runtime").first()).toBeVisible();
    await page.getByRole("button", { name: "Stop" }).click();
    await expect(page.getByText("Camera preview is off")).toBeVisible({ timeout: 10_000 });
  });
});
