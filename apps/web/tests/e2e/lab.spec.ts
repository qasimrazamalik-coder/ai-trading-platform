import { expect, test, type Page } from "@playwright/test";

function watchConsole(page: Page): string[] {
  const problems: string[] = [];
  page.on("console", (message) => {
    if (message.type() === "error") problems.push(message.text());
  });
  page.on("pageerror", (error) => problems.push(error.message));
  return problems;
}

async function noHorizontalScroll(page: Page): Promise<void> {
  const widths = await page.evaluate(() => ({
    doc: document.documentElement.scrollWidth,
    view: window.innerWidth
  }));
  expect(widths.doc).toBeLessThanOrEqual(widths.view);
}

test("strategy lab compares allocators and reacts to every control", async ({ page }) => {
  const problems = watchConsole(page);
  await page.goto("/");
  await page.getByRole("button", { name: "Strategies" }).click();
  const heading = page.locator(".lab-main h2");
  await expect(heading).toHaveText("Trending market, 10 bps, monthly rebalancing");
  await expect(page.locator(".lab-line")).toHaveCount(5);
  await expect(page.locator(".lab-table tr")).toHaveCount(6);

  await page.getByRole("radiogroup", { name: "Market" }).getByRole("radio", { name: "Crash" }).click();
  await page.getByRole("radiogroup", { name: "Trading costs" }).getByRole("radio", { name: "30 bps" }).click();
  await page.getByRole("radiogroup", { name: "Rebalance" }).getByRole("radio", { name: "Weekly" }).click();
  await expect(heading).toHaveText("Crash market, 30 bps, weekly rebalancing");
  await expect(
    page.getByRole("radiogroup", { name: "Market" }).getByRole("radio", { name: "Crash" })
  ).toHaveAttribute("aria-checked", "true");
  await expect(page.locator(".lab-risk p").first()).toContainText("Reshuffling");

  await noHorizontalScroll(page);
  expect(problems).toEqual([]);
});

test("model zoo lists techniques and filters by status", async ({ page }) => {
  const problems = watchConsole(page);
  await page.goto("/");
  await page.getByRole("button", { name: "Model zoo" }).click();
  const rows = page.locator(".zoo-table tr");
  await expect(rows.first()).toBeVisible();
  const total = await rows.count();
  expect(total).toBeGreaterThan(40);
  await page.getByLabel("Filter by status").selectOption("planned");
  await expect.poll(async () => rows.count()).toBeLessThan(total);
  await noHorizontalScroll(page);
  expect(problems).toEqual([]);
});

test("keyboard users can reach and use the lab controls", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("button", { name: "Strategies" }).click();
  const choppy = page.getByRole("radiogroup", { name: "Market" }).getByRole("radio", { name: "Choppy" });
  await choppy.focus();
  await page.keyboard.press("Enter");
  await expect(page.locator(".lab-main h2")).toContainText("Choppy market");
});
