import { expect, test } from "@playwright/test";
import { login } from "./helpers";

test.describe("Mobile responsive layout", () => {
  test("live page renders usable controls on a phone-sized viewport", async ({ page }) => {
    await login(page);
    await page.goto("/live");
    await expect(page.getByRole("heading", { name: /Live camera/ })).toBeVisible();
    await expect(page.getByRole("button", { name: "Simulated demo" })).toBeVisible();
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);
    expect(overflow).toBeLessThanOrEqual(2);
    await page.goto("/settings");
    await expect(page.getByRole("heading", { name: "Settings & diagnostics" })).toBeVisible();
    const overflowSettings = await page.evaluate(
      () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
    );
    expect(overflowSettings).toBeLessThanOrEqual(2);
  });
});
