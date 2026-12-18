// next-take-self (se-151; cl-1390). Looking at a take never changes the draft (cl-1390, Paul 2026-12-17: "when I click on v46, and then
// click up on 'new' it overwrites v46 reference … The last looked at take overwrites the prior take in the box. This is a very confusing UI
// behavior.", superseding 11-06). Viewing a take, approving it, or clicking New leaves every `<self.M>` / `<edit:self.M>` and media slot
// byte-identical. Starting from a past take is explicit: Edit on an image take retargets only the edit base (`<edit:self.M>`, else the
// first `<self.M>`, else the tool's required media slot — leaving other `<self.K>` references untouched, and Upscale's prompt the person's
// own per Paul 11-18). Each is what Calcifer's binder sends for the box (`?call=true`), never only what the page holds. The two next takes
// are kept at 1440×900 and 1920×1080, on paper and dark.
const { mkdirSync } = require('fs');
const { join } = require('path');
const { test, expect, themed, canvasIdle, canvasVisible, focus, png, DARK_OPEN, MP4 } = require('./fixtures');
const { fit, leave } = require('./hands');

const QWEN = 'qwen-image-2/image';
const UPSCALE = 'qwen-image-2/upscale';
const H3_UPSCALE = 'minimax-h3/upscale';

const hex = (sha) => String(sha ?? '').replace(/^sha256:/, '');
const tile = (region, noun, number) => region.getByRole('button', { name: `${noun} ${number}`, exact: true });

test('next-take-self', async ({ page, project, api }) => {
  // Two takes each, then its tool's fields as putting it on a box of its kind writes them: `<self.1>` where the tool reads it.
  const boxes = [['qwen', QWEN, 'image', [png(40), png(200)], { instructions: '<self.1>' }], ['up', UPSCALE, 'image', [png(80), png(160)], { image: '<self.1>' }],
    ['clip', H3_UPSCALE, 'video', [MP4, DARK_OPEN], { video: '<self.1>' }]];
  for (const [i, [name, tool, kind, files, fields]] of boxes.entries()) {
    await project.add({ name, tool, kind, at: { x: 400 * i, y: 0 } });
    for (const file of files) await api.post(project.at(`/assets/${name}/versions`), { source: await project.upload(file) });
    await api.patch(project.at(`/assets/${name}`), { fields });
  }
  const shaOf = async (name, number) => hex((await project.asset(name))?.prefixes?.find((version) => version.number === number)?.main?.sha256);
  await expect.poll(async () => Promise.all(['qwen', 'up', 'clip'].map(async (name) => (await project.asset(name))?.versions ?? 0))).toEqual([2, 2, 2]);
  const tools = (await api.get(`/v1/tools?project=${encodeURIComponent(project.id)}`)).tools.map((tool) => tool.id);
  expect(tools, 'the Hub lists the three tools').toEqual(expect.arrayContaining([QWEN, UPSCALE, H3_UPSCALE]));
  await page.reload();
  await expect(page.locator('.stage')).toBeVisible();
  for (const name of ['qwen', 'up', 'clip']) await expect.poll(() => canvasVisible(page, name)).toBe(true);
  await fit(page);

  const shots = join(process.env.OUT, 'web', 'next-take-self');
  mkdirSync(shots, { recursive: true });
  /** The page at 1440×900 and 1920×1080, on paper and dark, each a reload as the page's own switch keeps it, `again` putting back what's
   *  looked at (Paul, 11-12: look at your own UI). Then as it was. */
  const look = async (what, again) => {
    const [was, size] = [(await project.state()).appearance?.theme ?? null, page.viewportSize()];
    for (const [width, height] of [[1440, 900], [1920, 1080]]) for (const one of ['paper', 'dark']) {
      await project.look(one);
      await page.setViewportSize({ width, height });
      await page.reload();
      await expect(page.locator('.stage')).toBeVisible();
      await themed(page, one);
      await fit(page);
      await again();
      await canvasIdle(page);
      await page.screenshot({ path: join(shots, `${what}-${width}x${height}-${one}.png`) });
      // Out of Focus before the next reload, which would open on it.
      if (await page.getByRole('region', { name: 'Focused asset' }).count()) await leave(page);
    }
    await project.look(was);
    await page.setViewportSize(size);
    await page.reload();
    await expect(page.locator('.stage')).toBeVisible();
    await fit(page);
  };
  /** What Calcifer's binder sends for the box now, as Render sends it. */
  const call = async (name) => {
    const read = await api.get(`${project.at(`/assets/${name}`)}?call=true`);
    expect(read.call, `${name}'s call: ${JSON.stringify(read.call_warnings ?? null)}`).toBeTruthy();
    return read.call;
  };
  /** Open a new draft after looking at version `number`: viewing and + New Take leave the draft byte-identical when the version has no recorded fields. */
  const nextFrom = async (name, number) => {
    const region = await focus(page, name);
    await tile(region, 'version', number).click();
    await region.getByRole('button', { name: 'New Take', exact: true }).click();
    await expect(region.getByLabel('Take', { exact: true })).toHaveText(/^Draft \d+$/);
    return region;
  };
  /** Explicit Edit from image version `number`: view the version, then click Edit image. */
  const editFrom = async (name, number) => {
    const region = await focus(page, name);
    await tile(region, 'version', number).click();
    await region.getByRole('button', { name: 'Edit image', exact: true }).click();
    await expect(region.getByLabel('Take', { exact: true })).toHaveText(/^Draft \d+$/);
    return region;
  };

  await test.step("Qwen Image: viewing v2 and clicking New leave <self.1> intact; explicit Edit retargets only the edit base", async () => {
    await nextFrom('qwen', 2);
    // Wait past TYPING_PAUSE_MS (300 ms) so any old rewrite would flush to Calcifer.
    await page.waitForTimeout(500);
    expect.soft((await project.asset('qwen'))?.fields?.instructions, 'New leaves instructions byte-identical').toBe('<self.1>');
    await leave(page);
    let sent = await call('qwen');
    // Calcifer spells a box's own take as the box: `<self.1>` goes as `<qwen.1>`.
    expect.soft((sent.instructions?.references ?? []).map((one) => [one.key, hex(one.file)]), `sent version 1 intact: ${JSON.stringify(sent.instructions)}`)
      .toEqual([['qwen.1', await shaOf('qwen', 1)]]);
    await look('qwen-next-take', async () => { await nextFrom('qwen', 2); });

    // Explicit Edit on v2 upgrades `<self.1>` to `<edit:self.2>`.
    await editFrom('qwen', 2);
    await expect.poll(async () => (await project.asset('qwen'))?.fields?.instructions?.trim(), { message: 'Edit on v2 sets <edit:self.2>' }).toBe('<edit:self.2>');
    await leave(page);
    sent = await call('qwen');
    expect.soft((sent.instructions?.references ?? []).map((one) => [one.key, hex(one.file)]), `sent version 2 after Edit: ${JSON.stringify(sent.instructions)}`)
      .toEqual([['qwen.2', await shaOf('qwen', 2)]]);

    // Explicit Edit retargets only `<edit:self.M>`, leaving other `<self.K>` style references untouched.
    await api.patch(project.at('/assets/qwen'), { fields: { instructions: '<edit:self.1> make it night, like <self.1>' } });
    const region = await focus(page, 'qwen');
    await tile(region, 'version', 2).click();
    await region.getByRole('button', { name: 'Edit image', exact: true }).click();
    await expect(region.getByLabel('Take', { exact: true })).toHaveText(/^Draft \d+$/);
    await expect(region.locator('[data-take-draft="true"].on')).toContainText('make it night');
    await expect.poll(async () => (await project.asset('qwen'))?.fields?.instructions, { message: 'Edit retargets only the edit base' })
      .toBe('<edit:self.2> make it night, like <self.1>');
    await leave(page);
  });

  await test.step("Upscale: approving v2 and clicking New leave image intact; explicit Edit updates only the image slot", async () => {
    // Version 2 approved, then New: image stays `<self.1>`, prompt stays empty.
    let region = await focus(page, 'up');
    await tile(region, 'version', 2).dblclick();
    await expect.poll(async () => (await project.asset('up'))?.approved ?? null, { message: 'version 2 approved' }).toBe(2);
    await region.getByRole('button', { name: 'New Take', exact: true }).click();
    await expect(region.getByLabel('Take', { exact: true })).toHaveText(/^Draft \d+$/);
    await page.waitForTimeout(500);
    expect.soft((await project.asset('up'))?.fields?.image, 'approve + New leaves image byte-identical').toBe('<self.1>');
    expect.soft((await project.asset('up')).fields?.prompt ?? '', "and its prompt holds nothing it wasn't given").toBe('');
    await expect.soft(region.locator('.mention-text[data-field="prompt"]').first(), 'its words in Focus: empty').toHaveText('');
    await leave(page);
    let sent = await call('up');
    expect.soft(hex(sent.image), 'Calcifer still sends version 1').toBe(await shaOf('up', 1));
    expect.soft({ text: sent.prompt?.text ?? '', references: sent.prompt?.references ?? [] }, 'and no prompt').toEqual({ text: '', references: [] });

    // Explicit Edit on v2 updates `image` to `<self.2>` and leaves prompt empty.
    await editFrom('up', 2);
    await expect.poll(async () => (await project.asset('up'))?.fields?.image, { message: 'Edit on v2 puts <self.2> in image' }).toBe('<self.2>');
    expect.soft((await project.asset('up')).fields?.prompt ?? '', 'its prompt still empty').toBe('');
    await leave(page);
    sent = await call('up');
    expect.soft(hex(sent.image), 'Calcifer sends version 2 after Edit').toBe(await shaOf('up', 2));

    // Version 1 looked at, then New: draft stays `<self.2>` byte-identical.
    region = await nextFrom('up', 1);
    await page.waitForTimeout(500);
    expect.soft((await project.asset('up'))?.fields?.image, 'viewing v1 + New leaves <self.2> intact').toBe('<self.2>');
    expect.soft((await project.asset('up')).fields?.prompt ?? '', 'its prompt still empty').toBe('');
    await leave(page);
    sent = await call('up');
    expect.soft(hex(sent.image), 'Calcifer still sends version 2').toBe(await shaOf('up', 2));
    await look('upscale-next-take', async () => { await nextFrom('up', 1); });
  });

  await test.step("MiniMax H3's Upscale: picking take 2 and clicking New leave video on <self.1>", async () => {
    const region = await focus(page, 'clip');
    await tile(region, 'take', 2).click();
    await page.waitForTimeout(500);
    expect.soft((await project.asset('clip'))?.fields?.video, 'picking take 2 leaves video on <self.1>').toBe('<self.1>');
    await region.getByRole('button', { name: 'New Take', exact: true }).click();
    await expect(region.getByLabel('Take', { exact: true })).toHaveText(/^Draft \d+$/);
    await page.waitForTimeout(500);
    expect.soft((await project.asset('clip'))?.fields?.video, 'New leaves video on <self.1>').toBe('<self.1>');
    expect.soft((await project.asset('clip')).fields?.prompt ?? '', 'its prompt untouched').toBe('');
    await leave(page);
    const sent = await call('clip');
    expect.soft(hex(sent.video?.file), `Calcifer still sends take 1: ${JSON.stringify(sent.video)}`).toBe(await shaOf('clip', 1));
  });
});
