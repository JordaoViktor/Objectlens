import path from "node:path";
import { expect, test } from "@playwright/test";
import { login } from "./helpers";

const FIXTURE = path.resolve(__dirname, "../../datasets/fixtures/synthetic-demo.mp4");

test.describe("Offline video pipeline and benchmarks", () => {
  test("upload, queue, progress, artifacts, session report, cancel and delete", async ({ page, request }) => {
    await login(page);
    await page.goto("/videos");
    await expect(page.getByRole("heading", { name: "Offline video analysis" })).toBeVisible();

    // Upload the authorized synthetic fixture.
    const fileInput = page.locator("#video-file");
    await fileInput.setInputFiles(FIXTURE);
    await expect(page.getByText(/READY/).first()).toBeVisible({ timeout: 20_000 });

    // Choose demo model and queue analysis with zones.
    await page.locator("#job-model").selectOption("demo-synthetic");
    await page.getByRole("button", { name: "Queue analysis job" }).click();
    await expect(page.getByText(/SUCCEEDED/).first()).toBeVisible({ timeout: 45_000 });
    await expect(page.getByText(/attempt 1/).first()).toBeVisible();

    // Open artifacts for the latest job/video and download the JSON report.
    await page.getByRole("button", { name: "View artifacts for video" }).first().click();
    await expect(page.getByText("report_json")).toBeVisible({ timeout: 15_000 });
    await expect(page.getByText("report_csv")).toBeVisible();
    const reportRow = page
      .locator("div.flex.flex-wrap.items-center.justify-between.gap-2.text-xs")
      .filter({ hasText: "report_json" })
      .first();
    const reportLink = reportRow.getByRole("link", { name: /Download/ });
    const href = await reportLink.getAttribute("href");
    expect(href).toContain("/api/v1/artifacts/");
    const response = await page.request.get(href!);
    expect(response.status()).toBe(200);
    const report = await response.json();
    expect(report.sampling.frames_processed).toBeGreaterThan(5);
    expect(report.statistics.events_by_type.line_cross ?? 0).toBeGreaterThanOrEqual(1);

    // Queue a second job, immediately cancel it while queued/running.
    await page.getByRole("button", { name: "Queue analysis job" }).click();
    const cancelButton = page.getByRole("button", { name: "Cancel" }).first();
    if (await cancelButton.isVisible().catch(() => false)) {
      await cancelButton.click();
    }
    await expect(page.getByText(/CANCELED/).first()).toBeVisible({ timeout: 30_000 });

    // Delete the first video (and all dependent jobs/artifacts) via confirmation.
    page.on("dialog", (dialog) => void dialog.accept());
    const deleteButtons = page.getByRole("button", { name: "Delete video and dependent artifacts" });
    const countBefore = await deleteButtons.count();
    expect(countBefore).toBeGreaterThanOrEqual(1);
    await deleteButtons.first().click();
    await expect
      .poll(async () => deleteButtons.count(), { timeout: 15_000 })
      .toBeLessThan(countBefore);
  });

  test("benchmarks page displays actual measured run and parity", async ({ page, baseURL }) => {
    await login(page);
    const caps = await page.request.get("/api/v1/capabilities");
    const capabilityData = await caps.json();
    const model = capabilityData.models.find((entry: { id: string }) => entry.id === "yolo11n");
    const weightsVerified = model?.runtimes?.pytorch?.verified;
    test.skip(!weightsVerified, "yolo11n weights not available in this environment");

    const beforeResponse = await page.request.get("/api/v1/benchmarks?limit=100");
    const beforeCount = (await beforeResponse.json()).total as number;
    await page.goto("/benchmarks");
    await expect(page.getByRole("heading", { name: "Benchmarks" })).toBeVisible();
    await page.getByLabel("Timed iterations").fill("2");
    await page.getByLabel("Warmup iterations").fill("1");
    await page.getByRole("button", { name: "Run benchmark" }).click();
    await expect
      .poll(
        async () => {
          const response = await page.request.get("/api/v1/benchmarks?limit=100");
          const data = (await response.json()) as {
            total: number;
            items: Array<{ status: string }>;
          };
          return data.total > beforeCount && data.items[0]?.status === "SUCCEEDED";
        },
        { timeout: 90_000, intervals: [1000] },
      )
      .toBe(true);
    await page.reload();
    await expect(page.getByText(/SUCCEEDED/).first()).toBeVisible({ timeout: 20_000 });
    await page.getByRole("button", { name: /yolo11n/ }).first().click();
    await expect(page.getByText("Measured run")).toBeVisible();
    await expect(page.getByText(/ms/).first()).toBeVisible();
    await expect(page.getByText("Runtime parity on fixture")).toBeVisible({ timeout: 15_000 });
    await expect(page.getByText(/within tolerance|outside tolerance/)).toBeVisible();
    void baseURL;
  });
});
