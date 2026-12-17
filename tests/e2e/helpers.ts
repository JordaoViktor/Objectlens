import { expect, type Page } from "@playwright/test";

export function credentials(): { email: string; password: string } {
  const email = process.env.E2E_EMAIL;
  const password = process.env.E2E_PASSWORD;
  if (!email || !password) {
    throw new Error("Set E2E_EMAIL and E2E_PASSWORD (run `make seed` with SEED_EMAIL/SEED_PASSWORD)");
  }
  return { email, password };
}

export async function login(page: Page): Promise<void> {
  const { email, password } = credentials();
  await page.goto("/login");
  await page.getByLabel("Email").fill(email);
  await page.getByLabel("Password").fill(password);
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page).toHaveURL(/\/$/);
  await expect(page.getByRole("heading", { name: "Overview" })).toBeVisible();
}

export async function startDemoSession(page: Page): Promise<void> {
  await page.goto("/live");
  await page.getByRole("button", { name: "Simulated demo" }).click();
  await expect(page.getByText("SIMULATED · fake detector")).toBeVisible({ timeout: 5_000 });
  await page.getByRole("button", { name: "Start demo" }).click();
  await expect(page.getByText(/ACTIVE · WS JPEG/)).toBeVisible({ timeout: 20_000 });
  await expect(page.getByRole("cell", { name: "person" }).first()).toBeVisible({ timeout: 20_000 });
}
