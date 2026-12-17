// cl-1338. Two different frame rates, aspect ratios, durations and tones. No model or render.
const { readFileSync } = require('fs');
const { test, expect, focus, png } = require('./fixtures');
const { ffmpeg, fit, leave } = require('./hands');

function clip(size, fps, duration, hz) {
  const path = test.info().outputPath(`${size}.mp4`);
  ffmpeg('ffmpeg')('-v', 'error', '-y', '-f', 'lavfi', '-i', `testsrc2=size=${size}:rate=${fps}:duration=${duration}`,
    '-f', 'lavfi', '-i', `sine=frequency=${hz}:sample_rate=48000:duration=${duration}`,
    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', path);
  return readFileSync(path);
}

test('compare-takes', async ({ page, project, api, cli }) => {
  await project.import(png(80), { name: 'guide', at: { x: 0, y: 0 } });
  await project.import(clip('160x90', 24, 8, 440), { name: 'shot', at: { x: 400, y: 0 } });
  await api.post(project.at('/assets/shot/versions'), { source: await project.upload(clip('90x160', 30, 2, 880)) });
  await expect.poll(async () => (await project.asset('shot')).prefixes.map((take) => take.main?.fps)).toEqual([24, 30]);
  const nodes = () => cli.json('get', 'guide', 'shot', '--takes');
  const runs = async () => (await cli.json('run', 'ls', '--limit', '0')).runs;
  const before = await nodes();
  const beforeRuns = await runs();
  const [first, second] = before.nodes.shot.takes;
  const review = page.getByRole('dialog', { name: 'Compare takes' });
  const button = (name) => review.getByRole('button', { name, exact: true });
  const time = review.getByLabel('Time');
  const unobstructed = (control) => control.evaluate((element) => {
    const box = element.getBoundingClientRect();
    return element.contains(document.elementFromPoint(box.left + box.width / 2, box.top + box.height / 2));
  });
  const videoTimes = () => review.locator('video').evaluateAll((elements) =>
    elements.map((video) => video.seeking || video.readyState < 2 ? null : Math.round(video.currentTime * 1000)));

  await page.reload();
  await fit(page);
  // Single-take imported image hides Compare cleanly.
  const guideRegion = await focus(page, 'guide');
  await expect(guideRegion.getByRole('button', { name: 'Compare', exact: true })).toHaveCount(0);
  await leave(page);

  // Two-take shot opens Compare with both takes; adding guide.1 brings all 3 together.
  const region = await focus(page, 'shot');
  await region.getByRole('button', { name: 'Compare', exact: true }).click();
  // The canvas normally handles image paste by joining a new version to the focused picture.
  // Review must leave that handler disconnected, even when a clipboard event reaches window.
  expect(await review.evaluate((el, bytes) => {
    const transfer = new DataTransfer();
    transfer.items.add(new File([Uint8Array.from(bytes)], 'alternative.png', { type: 'image/png' }));
    return el.dispatchEvent(new ClipboardEvent('paste', { bubbles: true, cancelable: true, clipboardData: transfer }));
  }, [...png(100)])).toBe(true);
  const add = review.getByLabel('Add take');
  await add.selectOption({ label: 'guide.1' });
  await expect(review.locator('figure')).toHaveCount(3);
  await expect(review.locator('img')).toBeVisible();
  await button('Next frame').click();
  await expect.poll(videoTimes).toEqual([42, 42]);
  await button('Show shot.2 alone').click();
  await expect(review.locator('figure:visible')).toHaveCount(1);
  await review.getByLabel('Linked zoom').selectOption('2');
  await button('Show shot.1 alone').click();
  await expect.poll(videoTimes).toEqual([42, 42]);
  await button('Split').click();
  await review.getByLabel('Audio').selectOption(second.id);
  await expect.poll(() => review.locator('video').evaluateAll((els) => els.map((video) => video.muted))).toEqual([true, false]);
  await expect.poll(() => unobstructed(button('Play')), { message: 'Play clears the notification bell' }).toBe(true);
  await button('Play').click();
  await expect.poll(() => review.locator('video').evaluateAll((els) => els.every((v) => !v.paused && v.currentTime > 0.1))).toBe(true);
  await button('Pause').click();
  await expect.poll(async () => {
    const [a, b] = await videoTimes();
    return a !== null && a === b;
  }).toBe(true);
  const saved = await time.innerText();
  await page.evaluate(() => {
    window.__copiedCompareLink = null;
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText: async (text) => { window.__copiedCompareLink = text; } },
    });
  });
  await button('Copy link').click();
  await expect.poll(() => page.evaluate(() => window.__copiedCompareLink)).toBeTruthy();
  const shared = new URL(await page.evaluate(() => window.__copiedCompareLink));
  expect(shared.searchParams.getAll('compare')).toEqual([second.id, first.id, before.nodes.guide.takes[0].id]);
  expect(Number(shared.searchParams.get('cursor')).toFixed(2) + ' s').toBe(saved);
  await page.keyboard.press('Escape');
  await expect(review).toHaveCount(0);
  await leave(page);
  await (await focus(page, 'shot')).getByRole('button', { name: 'Compare', exact: true }).click();
  await expect(time).toHaveText(saved);
  await expect(review.locator('figure')).toHaveCount(3);
  await button('Close comparison').click();
  await leave(page);

  // Two different versions of the same node are independent, with its current take as the guide.
  const shot = await focus(page, 'shot');
  await shot.getByRole('button', { name: 'Compare', exact: true }).click();
  await expect(review.locator('[data-take="shot.1"]')).toHaveCount(1);
  await expect(review.locator('[data-take="shot.2"]')).toHaveCount(1);
  await button('Close comparison').click();
  await leave(page);

  const result = await cli.json('compare', 'guide.1', 'shot.1', 'shot.2', '--at', '1,7.92');
  expect(result.takes[1].id).toBe(first.id);
  expect(result.samples[1].positions[1].nominal_frame).toBe(190);
  await page.goto(result.url);
  await expect.poll(videoTimes).toEqual([1000, 1000]);
  await button('7.92 s').click();
  await expect(review.locator('[data-take="shot.1"]')).toContainText('Nominal frame 190');
  await expect(review.locator('[data-take="shot.2"]')).toContainText('Gap');
  await expect.poll(async () => (await videoTimes())[0]).toBe(7920);
  await button('Show shot.2 alone').click();
  await expect(time).toHaveText('7.920 s');
  await expect.poll(() => unobstructed(button('1 s')), { message: 'The first time mark remains clickable' }).toBe(true);
  await button('1 s').click();
  await expect.poll(videoTimes).toEqual([1000, 1000]);
  await button('Close comparison').click();
  const changed = new URL(result.url);
  changed.searchParams.set('sha256', 'changed');
  await page.goto(changed.toString());
  await expect(review.getByRole('alert')).toContainText('original local takes');
  await expect(review.locator('video')).toHaveCount(0);
  expect(await nodes()).toEqual(before);
  expect(await runs()).toEqual(beforeRuns);
});
