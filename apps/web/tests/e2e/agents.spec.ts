import { expect, test } from "@playwright/test";

test("agents view shows the chain of command and steps through a cycle", async ({ page }) => {
  const problems: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") problems.push(m.text());
  });
  page.on("pageerror", (e) => problems.push(e.message));

  await page.goto("/");
  await page.getByRole("button", { name: "Agents" }).click();
  // 3D canvas when WebGL is available, the SVG constellation otherwise.
  await expect(page.locator(".agents-canvas canvas, .agents-svg").first()).toBeVisible();
  await expect(page.locator(".agents-step")).not.toHaveCount(0);
  await expect(page.locator(".agents-decision h3")).toHaveText("Strategy switched");
  await expect(page.locator(".agents-step.is-current")).toHaveCount(1);

  const live = page.getByRole("radiogroup", { name: "Cycle" }).getByRole("radio", { name: "Live?" });
  await live.click();
  await expect(live).toHaveAttribute("aria-checked", "true");
  await expect(page.locator(".agents-decision h3")).toHaveText("Live run refused");
  await expect(page.locator(".agents-step.kind-refuse")).toHaveCount(1);

  const widths = await page.evaluate(() => ({ doc: document.documentElement.scrollWidth, view: innerWidth }));
  expect(widths.doc).toBeLessThanOrEqual(widths.view);
  expect(problems).toEqual([]);
});

test("reduced motion shows the whole cycle without animation", async ({ browser }) => {
  const context = await browser.newContext({ reducedMotion: "reduce" });
  const page = await context.newPage();
  await page.goto("/");
  await page.getByRole("button", { name: "Agents" }).click();
  await expect(page.locator(".agents-step").last()).toHaveClass(/is-current/, { timeout: 5000 });
  await context.close();
});
