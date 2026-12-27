import { chromium } from "playwright-core";
import assert from "node:assert/strict";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const browser = await chromium.launch(
  process.env.CHROME
    ? { executablePath: process.env.CHROME }
    : { channel: "chrome" },
);
try {
  const page = await browser.newPage({ offline: true });
  const errors = [];
  page.on("pageerror", (err) => errors.push(err.message));
  await page.goto(pathToFileURL(resolve("artifacts/sycamore.html")).href);
  const value = () => page.locator("#probability").innerText();
  assert.equal(await value(), "81.97%");
  for (const width of [1280, 720, 390, 320]) {
    await page.setViewportSize({ width, height: 850 });
    assert.equal(
      await page.evaluate(() => document.body.scrollWidth <= innerWidth),
      true,
    );
    if (process.env.SCREENSHOTS)
      await page.screenshot({
        path: "artifacts/shot-" + width + ".png",
        fullPage: true,
      });
  }
  await page.locator("#patch button").nth(1).click();
  assert.notEqual(await value(), "81.97%");
  assert.equal(await page.locator("#state").innerText(), "Edited");
  await page.locator("#reset").click();
  assert.equal(await value(), "81.97%");
  await page
    .getByRole("button", { name: "Final", exact: true })
    .first()
    .click();
  assert.equal(await page.locator("#patch button:disabled").count(), 4);
  await page.locator("#history .bit").first().click();
  assert.equal(await page.locator("#round").innerText(), "Round 1");
  await page.locator("#next").click();
  assert.equal(await page.locator("#shot").inputValue(), "15");
  assert.equal(await page.locator("#observed").innerText(), "No flip");
  await page.locator("#prev").click();
  await page.locator("#shot").fill("49999");
  await page.locator("#shot").press("Enter");
  assert.ok(await page.locator("#next").isDisabled());
  assert.deepEqual(errors, []);
  console.log(
    "Offline inference, shot navigation, editing and reset passed in Chrome",
  );
} finally {
  await browser.close();
}
